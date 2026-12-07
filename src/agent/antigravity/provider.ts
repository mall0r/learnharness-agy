import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { isDeepStrictEqual } from "node:util";

import {
	createAssistantMessageEventStream,
	createProvider,
	type Api,
	type AssistantMessage,
	type AssistantMessageEventStream,
	type Message,
	type Model,
	type Provider,
	type SimpleStreamOptions,
	type StopReason,
	type StreamFunction,
	type ToolCall,
	type ToolResultMessage,
	type TranscriptContext,
	type Usage,
} from "@earendil-works/pi-ai";

import { externalCliEnv } from "../../core/auth-env.ts";
import { ANTIGRAVITY_API, ANTIGRAVITY_LABEL, ANTIGRAVITY_PROVIDER } from "../../core/contracts/antigravity.ts";
import type { LhMessage } from "../../core/native-messages.ts";
import { configurationForReuse, conversationForReuse } from "../claude-code/reuse-context.ts";
import { offerWorkerContinuation } from "../worker-request-admission.ts";
import { AcpClient, AcpRpcError, type AcpPromptResult } from "./acp-client.ts";
import { getAntigravityBinary } from "./binary.ts";
import { addLiveSession, getLiveSession, removeLiveSession, type LiveAntigravitySession } from "./live-sessions.ts";
import {
	antigravityToolNameFromMcp,
	createAntigravityToolBridge,
	type AntigravityPendingToolCall,
	type AntigravityToolBridge,
} from "./mcp-bridge.ts";
import {
	buildMissingQuestionRecoveryPrompt,
	buildSystemPromptAppend,
	isInteractiveQuestionTool,
	toAntigravityInput,
} from "./transcript.ts";

export { getAntigravityBinary } from "./binary.ts";
export { ANTIGRAVITY_API } from "../../core/contracts/antigravity.ts";

const AUTH_ERROR_RE = /authentication required|not logged in|login required|unauthenticated/i;
const MAX_ERROR_DETAIL = 300;

const ABORT_MESSAGE = "Request was aborted";
const AUTH_GUIDANCE = "Sign in to your Google account in Antigravity CLI (agy), then try again.";
const CLI_NOT_FOUND_MESSAGE = "Antigravity CLI (agy) was not found. Install it and sign in with your Google account.";
const START_FAILED_MESSAGE = "Antigravity CLI failed to start.";
const REFUSAL_MESSAGE = "The model refused to complete the request.";

const SHARED_MODEL_FIELDS = {
	api: ANTIGRAVITY_API,
	provider: ANTIGRAVITY_PROVIDER,
	baseUrl: "",
	input: ["text", "image"] as ("text" | "image")[],
	reasoning: true,
	// Pi-required placeholders; server catalog exposes null contextWindow/maxTokens/cost.
	// Runtime context window is reported dynamically per session via cliContextWindow.
	contextWindow: 1_000_000,
	maxTokens: 64_000,
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
} satisfies Omit<Model<Api>, "id" | "name" | "thinkingLevelMap">;

export const ANTIGRAVITY_MODELS: readonly Model<Api>[] = [
	{
		...SHARED_MODEL_FIELDS,
		id: "gemini-4-hydrogen",
		name: "Gemini 4 Hydrogen",
		thinkingLevelMap: { off: null, minimal: null, low: "low", medium: "medium", high: "high", xhigh: "xhigh", max: null },
	},
	{
		...SHARED_MODEL_FIELDS,
		id: "gemini-4-carbon",
		name: "Gemini 4 Carbon",
		thinkingLevelMap: { off: null, minimal: null, low: "low", medium: "medium", high: "high", xhigh: null, max: null },
	},
	{
		...SHARED_MODEL_FIELDS,
		id: "gemini-4-neon",
		name: "Gemini 4 Neon",
		thinkingLevelMap: { off: null, minimal: null, low: "low", medium: "medium", high: "high", xhigh: "xhigh", max: null },
	},
	{
		...SHARED_MODEL_FIELDS,
		id: "claude-opus-5-5",
		name: "Claude Opus 5.5",
		thinkingLevelMap: { off: null, minimal: null, low: "low", medium: "medium", high: "high", xhigh: null, max: null },
	},
	{
		...SHARED_MODEL_FIELDS,
		id: "claude-sonnet-5-5",
		name: "Claude Sonnet 5.5",
		thinkingLevelMap: { off: null, minimal: null, low: "low", medium: "medium", high: "high", xhigh: null, max: null },
	},
];

type AntigravityEffort = "low" | "medium" | "high" | "xhigh";

export function toAntigravityCliModel(
	model: Pick<Model<Api>, "id" | "thinkingLevelMap">,
	reasoning?: SimpleStreamOptions["reasoning"],
): string {
	if (/-(?:low|medium|high|xhigh)$/.test(model.id)) return model.id;
	const supportsXhigh = Boolean(model.thinkingLevelMap?.xhigh);
	let effort: AntigravityEffort;
	switch (reasoning) {
		case "minimal":
		case "low":
			effort = "low";
			break;
		case "high":
			effort = "high";
			break;
		case "xhigh":
			effort = supportsXhigh ? "xhigh" : "high";
			break;
		case "medium":
		default:
			effort = "medium";
			break;
	}
	return `${model.id}-${effort}`;
}

export function accountEnvironment(): NodeJS.ProcessEnv {
	const env = externalCliEnv();
	for (const name of [
		"GEMINI_API_KEY",
		"GOOGLE_API_KEY",
		"GOOGLE_GENAI_USE_VERTEXAI",
		"GOOGLE_GENAI_USE_ENTERPRISE",
		"GOOGLE_APPLICATION_CREDENTIALS",
		"GOOGLE_CLOUD_PROJECT",
		"GOOGLE_CLOUD_LOCATION",
		"GCLOUD_PROJECT",
	]) {
		delete env[name];
	}
	return env;
}

export type SpawnAntigravityOptions = {
	cwd: string;
	env: NodeJS.ProcessEnv;
};

export type SpawnAntigravity = (
	binary: string,
	args: string[],
	options: SpawnAntigravityOptions,
) => ChildProcessWithoutNullStreams;

const defaultSpawnAntigravity: SpawnAntigravity = (binary, args, options) => spawn(binary, args, {
	cwd: options.cwd,
	env: options.env,
	stdio: ["pipe", "pipe", "pipe"],
	windowsHide: true,
});

export function toAntigravityAcpArgs(): string[] {
	return ["acp", "--stdio", "--process-per-session"];
}

function sanitizeDetail(raw: string): string {
	const collapsed = raw.replace(/\s+/g, " ").trim();
	if (!collapsed) return "";
	return collapsed.length > MAX_ERROR_DETAIL ? `${collapsed.slice(0, MAX_ERROR_DETAIL - 1)}…` : collapsed;
}

function tokenCount(value: unknown): number {
	return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : 0;
}

function extractAcpUsage(usage: AcpPromptResult["usage"]): Usage {
	// Verified live on agy acp 1.5.25:
	// - inputTokens already excludes cachedReadTokens
	// - outputTokens already includes thoughtTokens
	// - totalTokens = inputTokens + cachedReadTokens + cachedWriteTokens + outputTokens
	const input = tokenCount(usage?.inputTokens);
	const cacheRead = tokenCount(usage?.cachedReadTokens);
	const cacheWrite = tokenCount(usage?.cachedWriteTokens);
	const output = tokenCount(usage?.outputTokens);
	const reasoning = tokenCount(usage?.thoughtTokens);
	return {
		input,
		output,
		...(reasoning > 0 ? { reasoning } : {}),
		cacheRead,
		cacheWrite,
		totalTokens: input + cacheRead + cacheWrite + output,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
}

function addUsages(a: Usage, b: Usage): Usage {
	const input = a.input + b.input;
	const output = a.output + b.output;
	const cacheRead = a.cacheRead + b.cacheRead;
	const cacheWrite = a.cacheWrite + b.cacheWrite;
	const reasoning = (a.reasoning ?? 0) + (b.reasoning ?? 0);
	return {
		input,
		output,
		...(reasoning > 0 ? { reasoning } : {}),
		cacheRead,
		cacheWrite,
		totalTokens: input + cacheRead + cacheWrite + output,
		cost: {
			input: a.cost.input + b.cost.input,
			output: a.cost.output + b.cost.output,
			cacheRead: a.cost.cacheRead + b.cost.cacheRead,
			cacheWrite: a.cost.cacheWrite + b.cost.cacheWrite,
			total: a.cost.total + b.cost.total,
		},
	};
}

function trailingResolvedToolNames(messages: readonly Message[]): Set<string> {
	const assistantIndex = messages.findLastIndex((message) => message.role === "assistant");
	if (assistantIndex < 0) return new Set();
	const trailing = messages.slice(assistantIndex + 1);
	if (trailing.length === 0 || !trailing.every((message) => message.role === "toolResult")) return new Set();
	return new Set(trailing.map((message) => message.toolName));
}

function formatAntigravityError(error: unknown, stderr = ""): string {
	if (error instanceof AcpRpcError) {
		const detail = sanitizeDetail(error.message);
		if (error.code === -32000 || AUTH_ERROR_RE.test(detail) || AUTH_ERROR_RE.test(stderr)) {
			return AUTH_GUIDANCE;
		}
		return detail ? `Antigravity CLI failed: ${detail}` : "Antigravity CLI failed. Check your sign-in, model access, and quota in agy.";
	}
	const message = error instanceof Error ? sanitizeDetail(error.message) : sanitizeDetail(String(error ?? ""));
	const stderrDetail = sanitizeDetail(stderr);
	if (AUTH_ERROR_RE.test(message) || AUTH_ERROR_RE.test(stderrDetail)) {
		return AUTH_GUIDANCE;
	}
	if (message) return message.startsWith("Antigravity CLI") ? message : `Antigravity CLI failed: ${message}`;
	if (stderrDetail) return `Antigravity CLI failed: ${stderrDetail}`;
	return "Antigravity CLI failed. Check your sign-in, model access, and quota in agy.";
}

function createOutput(model: Model<Api>): AssistantMessage & Pick<LhMessage, "cliContextWindow"> {
	return {
		role: "assistant",
		content: [],
		api: model.api,
		provider: model.provider,
		model: model.id,
		usage: {
			input: 0,
			output: 0,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 0,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		stopReason: "stop",
		timestamp: Date.now(),
	};
}

class AntigravityTurn {
	private readonly output: AssistantMessage & Pick<LhMessage, "cliContextWindow">;
	private openBlock: { type: "thinking" | "text"; index: number } | null = null;
	started = false;
	finished = false;

	constructor(
		private readonly stream: AssistantMessageEventStream,
		model: Model<Api>,
	) {
		this.output = createOutput(model);
	}

	getMessage(): AssistantMessage {
		return this.output;
	}

	hasVisibleText(): boolean {
		return this.output.content.some((block) => block.type === "text" && block.text.trim().length > 0);
	}

	addUsage(extra: Usage): void {
		if (!this.finished) {
			this.output.usage = addUsages(this.output.usage, extra);
		}
	}

	setContextWindow(tokens: number | undefined): void {
		if (!this.finished && tokens !== undefined) this.output.cliContextWindow = tokens;
	}

	pushThinking(delta: string): void {
		if (this.finished || !delta) return;
		this.ensureStarted();
		if (this.openBlock?.type !== "thinking") {
			this.closeOpenBlock();
			const index = this.output.content.length;
			this.output.content.push({ type: "thinking", thinking: "" });
			this.openBlock = { type: "thinking", index };
			this.stream.push({ type: "thinking_start", contentIndex: index, partial: this.output });
		}
		const block = this.output.content[this.openBlock.index];
		if (block?.type !== "thinking") return;
		block.thinking += delta;
		this.stream.push({ type: "thinking_delta", contentIndex: this.openBlock.index, delta, partial: this.output });
	}

	pushText(delta: string): void {
		if (this.finished || !delta) return;
		this.ensureStarted();
		if (this.openBlock?.type !== "text") {
			this.closeOpenBlock();
			const index = this.output.content.length;
			this.output.content.push({ type: "text", text: "" });
			this.openBlock = { type: "text", index };
			this.stream.push({ type: "text_start", contentIndex: index, partial: this.output });
		}
		const block = this.output.content[this.openBlock.index];
		if (block?.type !== "text") return;
		block.text += delta;
		this.stream.push({ type: "text_delta", contentIndex: this.openBlock.index, delta, partial: this.output });
	}

	admitToolCalls(calls: AntigravityPendingToolCall[]): void {
		if (this.finished || calls.length === 0) return;
		this.ensureStarted();
		this.closeOpenBlock();
		for (const call of calls) {
			const contentIndex = this.output.content.length;
			const toolCall: ToolCall = {
				type: "toolCall",
				id: call.id,
				name: call.name,
				arguments: call.arguments,
			};
			this.output.content.push(toolCall);
			this.stream.push({ type: "toolcall_start", contentIndex, partial: this.output });
			this.stream.push({ type: "toolcall_delta", contentIndex, delta: JSON.stringify(call.arguments), partial: this.output });
			this.stream.push({ type: "toolcall_end", contentIndex, toolCall, partial: this.output });
		}
		this.output.stopReason = "toolUse";
		this.finished = true;
		this.stream.push({ type: "done", reason: "toolUse", message: this.output });
		this.stream.end();
	}

	finishPrompt(result: AcpPromptResult): void {
		if (this.finished) return;
		this.ensureStarted();
		this.closeOpenBlock();

		const rawStop = typeof result.stopReason === "string" ? result.stopReason : "end_turn";
		if (rawStop === "cancelled") {
			this.fail(ABORT_MESSAGE, "aborted");
			return;
		}
		if (rawStop === "refusal") {
			this.fail(REFUSAL_MESSAGE, "error");
			return;
		}

		this.output.usage = addUsages(this.output.usage, extractAcpUsage(result.usage));

		const stopReason: Extract<StopReason, "stop" | "length"> = rawStop === "max_tokens" ? "length" : "stop";
		this.output.stopReason = stopReason;
		this.finished = true;
		this.stream.push({ type: "done", reason: stopReason, message: this.output });
		this.stream.end();
	}

	fail(message: string, reason: "error" | "aborted"): void {
		if (this.finished) return;
		this.closeOpenBlock();
		this.output.stopReason = reason;
		this.output.errorMessage = message;
		this.finished = true;
		this.stream.push({ type: "error", reason, error: this.output });
		this.stream.end();
	}

	private ensureStarted(): void {
		if (this.started) return;
		this.started = true;
		this.stream.push({ type: "start", partial: this.output });
	}

	closeOpenBlock(): void {
		if (!this.openBlock) return;
		const { type, index } = this.openBlock;
		const block = this.output.content[index];
		this.openBlock = null;
		if (type === "thinking" && block?.type === "thinking") {
			this.stream.push({ type: "thinking_end", contentIndex: index, content: block.thinking, partial: this.output });
		} else if (type === "text" && block?.type === "text") {
			this.stream.push({ type: "text_end", contentIndex: index, content: block.text, partial: this.output });
		}
	}
}

class AntigravityProcess implements LiveAntigravitySession {
	toolCallIds: string[] = [];
	private client: AcpClient | undefined;
	private acpSessionId: string | undefined;
	private contextWindow: number | undefined;
	private admitted: AntigravityPendingToolCall[] = [];
	private signal: AbortSignal | undefined;
	private workerOwner: AbortSignal | undefined;
	private stopping = false;
	private cleanedUp = false;
	private recoveringQuestion = false;
	private questionRecoveryAttempted = false;
	private lastResolvedToolNames: Set<string>;
	private pendingRecoveryBaseUsage: Usage | undefined;
	private pendingPreRecoveryResult: AcpPromptResult | undefined;

	constructor(
		private readonly bridge: AntigravityToolBridge | undefined,
		private readonly cwd: string,
		private readonly declaredTools: ReadonlySet<string>,
		private turn: AntigravityTurn,
		readonly owner: symbol,
		readonly sessionId: string | undefined,
		private readonly configuration: unknown,
		private conversation: unknown[],
		initialResolvedToolNames: Set<string>,
	) {
		this.lastResolvedToolNames = initialResolvedToolNames;
	}

	async start(
		child: ChildProcessWithoutNullStreams,
		modelId: string,
		systemPromptAppend: string,
		promptBlocks: ReturnType<typeof toAntigravityInput>["promptBlocks"],
		signal: AbortSignal | undefined,
	): Promise<void> {
		this.client = new AcpClient(child, {
			allowToolPermission: (toolName) => {
				const harnessName = antigravityToolNameFromMcp(toolName);
				return harnessName !== null && this.declaredTools.has(harnessName);
			},
			onThoughtChunk: (text) => {
				if (!this.stopping && !this.recoveringQuestion) this.turn.pushThinking(text);
			},
			onMessageChunk: (text) => {
				if (!this.stopping && !this.recoveringQuestion) this.turn.pushText(text);
			},
			onUsageUpdate: ({ size }) => {
				if (size !== undefined) {
					this.contextWindow = size;
					this.turn.setContextWindow(size);
				}
			},
			onProtocolError: (message) => this.fail(message),
			onProcessError: (error) => {
				console.error("Antigravity CLI process failed:", error);
				this.fail(START_FAILED_MESSAGE);
			},
			onClose: (code, stderr) => {
				if (stderr.trim()) console.error("Antigravity CLI stderr:", stderr.trim());
				if (!this.turn.finished && !this.stopping) {
					if (this.pendingPreRecoveryResult) {
						const fallback = this.pendingPreRecoveryResult;
						this.pendingPreRecoveryResult = undefined;
						this.pendingRecoveryBaseUsage = undefined;
						this.recoveringQuestion = false;
						this.turn.finishPrompt(fallback);
					} else {
						this.turn.fail(formatAntigravityError(new Error(`Antigravity CLI exited with code ${code}`), stderr), "error");
					}
				}
				removeLiveSession(this);
				this.setSignal(undefined);
				this.cleanup();
			},
		});

		this.setSignal(signal);
		if (this.stopping) return;

		try {
			await this.client.initialize();
			if (this.stopping) return;

			this.acpSessionId = await this.client.createSession({
				cwd: this.cwd,
				mcpServers: this.bridge ? [this.bridge.mcpServer] : [],
				systemPromptAppend,
			});
			if (this.stopping) return;

			await this.client.setModel(this.acpSessionId, modelId);
			if (this.stopping) return;

			let currentResult = await this.client.prompt(this.acpSessionId, promptBlocks);
			while (!this.stopping && !this.turn.finished && this.shouldRecoverMissingQuestion(currentResult)) {
				const preRecoveryResult = currentResult;
				const firstUsage = extractAcpUsage(preRecoveryResult.usage);
				this.questionRecoveryAttempted = true;
				this.recoveringQuestion = true;
				this.pendingRecoveryBaseUsage = firstUsage;
				this.pendingPreRecoveryResult = preRecoveryResult;
				this.turn.closeOpenBlock();

				let recoveryResult: AcpPromptResult;
				try {
					recoveryResult = await this.client.prompt(this.acpSessionId, [
						{ type: "text", text: buildMissingQuestionRecoveryPrompt(this.declaredTools) },
					]);
				} catch (recoveryError) {
					this.recoveringQuestion = false;
					if (this.stopping) return;
					if (!this.turn.finished && this.pendingRecoveryBaseUsage) {
						// Prompt #1 already streamed valid prose; preserve it if the optional check errors.
						this.pendingRecoveryBaseUsage = undefined;
						this.pendingPreRecoveryResult = undefined;
						currentResult = preRecoveryResult;
						break;
					}
					throw recoveryError;
				}

				this.recoveringQuestion = false;
				if (this.stopping) return;

				if (!this.turn.finished && this.pendingRecoveryBaseUsage) {
					const recoveryStop = typeof recoveryResult.stopReason === "string" ? recoveryResult.stopReason : "end_turn";
					this.pendingRecoveryBaseUsage = undefined;
					this.pendingPreRecoveryResult = undefined;
					if (recoveryStop === "cancelled" || recoveryStop === "refusal") {
						currentResult = preRecoveryResult;
						break;
					}
					this.turn.addUsage(firstUsage);
				}
				currentResult = recoveryResult;
			}

			if (this.stopping) return;

			if (!this.turn.finished) {
				this.turn.finishPrompt(currentResult);
			}
			this.kill();
		} catch (error) {
			if (this.stopping) return;
			const stderr = this.client.getStderr();
			if (this.turn.finished && this.admitted.length > 0) {
				// Parked process errored while waiting for Pi/learner; retire silently so
				// the next turn replays cleanly in a fresh ACP session.
				this.kill();
				return;
			}
			this.turn.fail(formatAntigravityError(error, stderr), "error");
			this.kill();
		}
	}

	onBridgeCall(): void {
		if (this.stopping || this.turn.finished) return;
		this.admitPendingCalls();
	}

	onBridgeError(error: Error): void {
		this.fail(error.message);
	}

	onBridgeCancel(call: AntigravityPendingToolCall): void {
		if (this.stopping) return;
		if (this.admitted.some((entry) => entry.id === call.id)) {
			// agy cancelled the held MCP call (e.g. context deadline exceeded while
			// waiting for a learner answer). Retire this session quietly so the answer
			// triggers a clean replay in a fresh ACP session.
			this.kill();
		}
	}

	canContinue(owner: symbol, sessionId: string | undefined, configuration: unknown, messages: Message[], results: ToolResultMessage[]): boolean {
		const conversation = conversationForReuse(messages);
		return !this.stopping
			&& owner === this.owner
			&& !!sessionId
			&& sessionId === this.sessionId
			&& isDeepStrictEqual(configuration, this.configuration)
			&& isDeepStrictEqual(conversation.slice(0, this.conversation.length), this.conversation)
			&& conversation.length === this.conversation.length + this.admitted.length
			&& results.length === this.admitted.length
			&& new Set(results.map((result) => result.toolCallId)).size === results.length
			&& this.admitted.every((call) => results.some((result) => result.toolCallId === call.id && result.toolName === call.name));
	}

	continueTurn(turn: AntigravityTurn, messages: Message[], results: ToolResultMessage[], signal: AbortSignal | undefined): void {
		removeLiveSession(this);
		const admitted = this.admitted;
		this.admitted = [];
		this.toolCallIds = [];
		this.lastResolvedToolNames = new Set(admitted.map((call) => call.name));
		this.questionRecoveryAttempted = false;
		this.recoveringQuestion = false;
		this.pendingRecoveryBaseUsage = undefined;
		this.pendingPreRecoveryResult = undefined;
		this.conversation = structuredClone(conversationForReuse(messages));
		this.turn = turn;
		this.turn.setContextWindow(this.contextWindow);
		this.workerOwner = undefined;
		this.setSignal(signal);
		if (this.stopping) return;
		for (const call of admitted) {
			const result = results.find((candidate) => candidate.toolCallId === call.id)!;
			this.bridge?.resolveToolCall(call, result);
		}
		this.admitPendingCalls();
	}

	fail(message: string): void {
		if (this.stopping) return;
		if (!this.turn.finished) {
			this.turn.fail(message, "error");
		}
		this.kill();
	}

	kill(): void {
		if (this.stopping) return;
		this.stopping = true;
		this.workerOwner = undefined;
		removeLiveSession(this);
		this.setSignal(undefined);
		this.client?.close();
		this.cleanup();
	}

	private shouldRecoverMissingQuestion(result: AcpPromptResult): boolean {
		const rawStop = typeof result.stopReason === "string" ? result.stopReason : "end_turn";
		return rawStop === "end_turn"
			&& !this.questionRecoveryAttempted
			&& this.bridge !== undefined
			&& [...this.declaredTools].some(isInteractiveQuestionTool)
			&& this.turn.hasVisibleText()
			&& !this.lastResolvedToolNames.has("plan_init");
	}

	private admitPendingCalls(): void {
		if (this.stopping || this.turn.finished || !this.bridge) return;
		const calls = this.bridge.takeUnclaimedCalls();
		if (calls.length === 0) return;
		this.recoveringQuestion = false;
		if (this.pendingRecoveryBaseUsage) {
			this.turn.addUsage(this.pendingRecoveryBaseUsage);
			this.pendingRecoveryBaseUsage = undefined;
		}
		this.pendingPreRecoveryResult = undefined;
		this.admitted = calls;
		this.toolCallIds = calls.map((call) => call.id);
		this.turn.admitToolCalls(calls);
		this.conversation.push(...structuredClone(conversationForReuse([this.turn.getMessage()])));
		if (this.sessionId) {
			addLiveSession(this);
			const parkedTurn = this.turn;
			const request = this.signal;
			offerWorkerContinuation(request, {
				message: parkedTurn.getMessage(),
				handoff: (owner) => {
					if (this.turn !== parkedTurn || this.signal !== request || this.stopping) return;
					this.workerOwner = owner;
					this.setSignal(owner);
					return () => {
						if (this.turn === parkedTurn && this.workerOwner === owner) this.kill();
					};
				},
			});
		} else {
			// No reusable session scope: return the admitted calls, then tear down so
			// the next step runs cleanly with transcript replay.
			this.kill();
		}
	}

	private readonly abort = () => {
		if (this.acpSessionId && !this.stopping) {
			this.client?.cancel(this.acpSessionId);
		}
		if (!this.turn.finished) {
			this.turn.fail(ABORT_MESSAGE, "aborted");
		}
		this.kill();
	};

	private setSignal(signal: AbortSignal | undefined): void {
		this.signal?.removeEventListener("abort", this.abort);
		this.signal = signal;
		signal?.addEventListener("abort", this.abort, { once: true });
		if (signal?.aborted) this.abort();
	}

	private cleanup(): void {
		if (this.cleanedUp) return;
		this.cleanedUp = true;
		Promise.allSettled([
			this.bridge?.close(),
			rm(this.cwd, { recursive: true, force: true }),
		]).catch((error: unknown) => {
			console.error("Antigravity CLI cleanup failed:", error);
		});
	}
}

function continueLiveSession(
	turn: AntigravityTurn,
	owner: symbol,
	sessionId: string | undefined,
	configuration: unknown,
	messages: Message[],
	signal: AbortSignal | undefined,
): boolean {
	const assistantIndex = messages.findLastIndex((message) => message.role === "assistant");
	const assistant = messages[assistantIndex];
	if (assistant?.role !== "assistant") return false;
	const ids = assistant.content.flatMap((block) => (block.type === "toolCall" ? [block.id] : []));
	const session = getLiveSession(ids, owner, sessionId);
	if (!(session instanceof AntigravityProcess)) return false;
	const trailing = messages.slice(assistantIndex + 1);
	const results = trailing.filter((message) => message.role === "toolResult");
	if (trailing.length !== results.length || !session.canContinue(owner, sessionId, configuration, messages, results)) {
		session.kill();
		return false;
	}
	session.continueTurn(turn, messages, results, signal);
	return true;
}

async function startAntigravitySession(
	findBinary: () => string | null,
	spawnCli: SpawnAntigravity,
	turn: AntigravityTurn,
	model: Model<Api>,
	context: TranscriptContext,
	options: SimpleStreamOptions | undefined,
	owner: symbol,
	configuration: unknown,
	env: NodeJS.ProcessEnv,
	cliModel: string,
): Promise<void> {
	if (options?.signal?.aborted) {
		turn.fail(ABORT_MESSAGE, "aborted");
		return;
	}

	const binary = findBinary();
	if (!binary) {
		turn.fail(CLI_NOT_FOUND_MESSAGE, "error");
		return;
	}

	const input = toAntigravityInput(context.messages);
	const declaredTools = new Set(input.tools.map((tool) => tool.name));
	const systemPromptAppend = buildSystemPromptAppend(input.systemPrompt, input.tools);

	let processRef: AntigravityProcess | undefined;
	const bridge = input.tools.length > 0
		? await createAntigravityToolBridge(input.tools, {
			onCall: () => processRef?.onBridgeCall(),
			onError: (error) => processRef?.onBridgeError(error),
			onCancel: (call) => processRef?.onBridgeCancel(call),
		})
		: undefined;

	let cwd: string;
	try {
		cwd = await mkdtemp(join(tmpdir(), "antigravity-cwd-"));
	} catch (error) {
		await bridge?.close();
		throw error;
	}

	if (options?.signal?.aborted) {
		turn.fail(ABORT_MESSAGE, "aborted");
		await Promise.allSettled([bridge?.close(), rm(cwd, { recursive: true, force: true })]);
		return;
	}

	let child: ChildProcessWithoutNullStreams;
	try {
		child = spawnCli(binary, toAntigravityAcpArgs(), { cwd, env });
	} catch (error) {
		await Promise.allSettled([bridge?.close(), rm(cwd, { recursive: true, force: true })]);
		throw error;
	}

	processRef = new AntigravityProcess(
		bridge,
		cwd,
		declaredTools,
		turn,
		owner,
		options?.sessionId,
		configuration,
		structuredClone(conversationForReuse(context.messages)),
		trailingResolvedToolNames(context.messages),
	);
	await processRef.start(child, cliModel, systemPromptAppend, input.promptBlocks, options?.signal);
}

export function createAntigravityStream(
	findBinary: () => string | null = getAntigravityBinary,
	spawnCli: SpawnAntigravity = defaultSpawnAntigravity,
): StreamFunction<Api, SimpleStreamOptions> {
	const owner = Symbol("antigravity stream owner");

	return (model, context, options) => {
		const stream = createAssistantMessageEventStream();
		const turn = new AntigravityTurn(stream, model);
		const cliModel = toAntigravityCliModel(model, options?.reasoning);
		const env = accountEnvironment();
		const configuration = { request: configurationForReuse(model, context, cliModel), env };

		if (continueLiveSession(turn, owner, options?.sessionId, configuration, context.messages, options?.signal)) {
			return stream;
		}

		startAntigravitySession(findBinary, spawnCli, turn, model, context, options, owner, configuration, env, cliModel).catch((error: unknown) => {
			if (turn.finished) return;
			console.error("Antigravity CLI turn failed:", error);
			const aborted = options?.signal?.aborted === true;
			turn.fail(aborted ? ABORT_MESSAGE : formatAntigravityError(error), aborted ? "aborted" : "error");
		});

		return stream;
	};
}

export function createAntigravityProvider(
	streamSimple: StreamFunction<Api, SimpleStreamOptions> = createAntigravityStream(),
): Provider {
	return createProvider({
		id: ANTIGRAVITY_PROVIDER,
		name: ANTIGRAVITY_LABEL,
		auth: { apiKey: { name: "Google Antigravity CLI", resolve: async () => ({ auth: {}, source: "agy CLI" }) } },
		models: ANTIGRAVITY_MODELS,
		api: { stream: streamSimple, streamSimple },
	});
}
