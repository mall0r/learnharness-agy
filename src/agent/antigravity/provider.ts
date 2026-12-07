import { execFile, type ExecFileOptions } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { randomUUID } from "node:crypto";
import {
	createAssistantMessageEventStream,
	createProvider,
	type Api,
	type AssistantMessage,
	type Model,
	type Provider,
	type SimpleStreamOptions,
	type StreamFunction,
	type ToolCall,
} from "@earendil-works/pi-ai";
import { toToolDeclaration } from "@earendil-works/pi-ai/utils/transcript";
import { externalCliEnv } from "../../core/auth-env.ts";
import { ANTIGRAVITY_LABEL, ANTIGRAVITY_PROVIDER } from "../../core/contracts/antigravity.ts";
import { toClaudeInput } from "../claude-code/transcript.ts";
import { getAntigravityBinary } from "./binary.ts";

export { getAntigravityBinary } from "./binary.ts";

export const ANTIGRAVITY_API = "antigravity-cli";

const AUTH_ERROR_RE = /authentication required|not logged in|login required/i;
const CLI_TIMEOUT_MS = 300_000;
const MAX_ERROR_DETAIL = 300;

const SHARED_MODEL_FIELDS = {
	api: ANTIGRAVITY_API,
	provider: ANTIGRAVITY_PROVIDER,
	baseUrl: "",
	input: ["text"],
	reasoning: true,
	// Pi-required placeholders; server catalog exposes null contextWindow/maxTokens/cost.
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

const CLI_SETTINGS = JSON.stringify({
	modelProvider: "",
	agentMode: "",
	toolPermission: "strict",
	allowNonWorkspaceAccess: false,
	permissions: {
		deny: [
			"command(*)",
			"read_file(*)",
			"write_file(*)",
			"read_url(*)",
			"execute_url(*)",
			"download_url(*)",
			"mcp(*)",
		],
	},
});

const OUTPUT_SCHEMA = JSON.stringify({
	type: "object",
	properties: {
		text: { type: "string" },
		tool_calls: {
			type: "array",
			items: {
				type: "object",
				properties: {
					name: { type: "string" },
					arguments: { type: "string" },
				},
				required: ["name", "arguments"],
			},
		},
	},
	required: ["text", "tool_calls"],
});

function accountEnvironment(): NodeJS.ProcessEnv {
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

function sanitizeDetail(raw: string): string {
	const collapsed = raw.replace(/\s+/g, " ").trim();
	if (!collapsed) return "";
	return collapsed.length > MAX_ERROR_DETAIL ? `${collapsed.slice(0, MAX_ERROR_DETAIL - 1)}…` : collapsed;
}

type RawResultEvent = {
	event?: unknown;
	result?: {
		status?: unknown;
		error?: unknown;
		structured_output?: unknown;
		usage?: {
			input_tokens?: unknown;
			output_tokens?: unknown;
			cache_read_tokens?: unknown;
			thinking_tokens?: unknown;
		};
	};
};

function parseResultEvents(stdout: string): NonNullable<RawResultEvent["result"]>[] {
	const results: NonNullable<RawResultEvent["result"]>[] = [];
	for (const rawLine of stdout.split(/\r?\n/)) {
		const line = rawLine.trim();
		if (!line) continue;
		let parsed: RawResultEvent;
		try {
			parsed = JSON.parse(line) as RawResultEvent;
		} catch {
			continue;
		}
		if (parsed && typeof parsed === "object" && parsed.event === "result" && parsed.result && typeof parsed.result === "object") {
			results.push(parsed.result);
		}
	}
	return results;
}

function extractCliErrorDetail(stdout: string, stderr: string): string {
	for (const result of parseResultEvents(stdout)) {
		if (typeof result.error === "string" && result.error.trim()) {
			return sanitizeDetail(result.error);
		}
	}
	return sanitizeDetail(stderr);
}

export type RunCli = (file: string, args: string[], options: ExecFileOptions, input: string) => Promise<string>;

const runCli: RunCli = (file, args, options, input) => new Promise((resolve, reject) => {
	const child = execFile(file, args, { ...options, encoding: "utf8" }, (error, stdout, stderr) => {
		if (!error) {
			resolve(stdout);
			return;
		}
		const detail = extractCliErrorDetail(stdout ?? "", stderr ?? "");
		if (AUTH_ERROR_RE.test(detail) || AUTH_ERROR_RE.test(stderr ?? "")) {
			reject(new Error("Sign in to your Google account in Antigravity CLI (agy), then try again."));
			return;
		}
		if (detail) {
			reject(new Error(`Antigravity CLI failed: ${detail}`));
			return;
		}
		reject(new Error("Antigravity CLI failed. Check your sign-in, model access, and quota in agy."));
	});
	child.stdin?.on("error", () => { /* Process failure is handled by the callback. */ });
	child.stdin?.end(input);
});

type ParsedStructuredOutput = {
	text: string;
	tool_calls: Array<{ name: string; arguments: string }>;
};

function isValidStructuredOutput(value: unknown): value is ParsedStructuredOutput {
	if (!value || typeof value !== "object" || Array.isArray(value)) return false;
	const candidate = value as Record<string, unknown>;
	if (typeof candidate.text !== "string" || !Array.isArray(candidate.tool_calls)) return false;
	return candidate.tool_calls.every((entry) =>
		entry !== null
		&& typeof entry === "object"
		&& !Array.isArray(entry)
		&& typeof (entry as Record<string, unknown>).name === "string"
		&& typeof (entry as Record<string, unknown>).arguments === "string",
	);
}

function parseResult(stdout: string) {
	const results = parseResultEvents(stdout);
	if (results.length !== 1) {
		throw new Error("Antigravity CLI did not return a complete structured response.");
	}
	const result = results[0]!;
	if (result.status !== "SUCCESS") {
		const detail = typeof result.error === "string" ? sanitizeDetail(result.error) : "";
		if (AUTH_ERROR_RE.test(detail)) {
			throw new Error("Sign in to your Google account in Antigravity CLI (agy), then try again.");
		}
		throw new Error(detail ? `Antigravity CLI error: ${detail}` : "Antigravity CLI did not return a complete structured response.");
	}
	const output = result.structured_output;
	if (!isValidStructuredOutput(output)) {
		throw new Error("Antigravity CLI did not return a complete structured response.");
	}
	return { output, usage: result.usage };
}

function tokenCount(value: unknown): number {
	return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : 0;
}

export function createAntigravityStream(
	findBinary: () => string | null = getAntigravityBinary,
	run: RunCli = runCli,
): StreamFunction<Api, SimpleStreamOptions> {
	return (model, context, options) => {
		const stream = createAssistantMessageEventStream();
		const message: AssistantMessage = {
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
			stopReason: "pending",
			timestamp: Date.now(),
		};
		void (async () => {
			let cwd: string | undefined;
			try {
				options?.signal?.throwIfAborted();
				const binary = findBinary();
				if (!binary) throw new Error("Install Antigravity CLI (agy) and sign in with your Google account.");
				const replay = context.messages.filter((entry) =>
					entry.role !== "assistant" || (entry.stopReason !== "error" && entry.stopReason !== "aborted"));
				const { systemPrompt, tools, userContent } = toClaudeInput(replay);
				if (userContent.some((block) => block.type === "image")) {
					throw new Error("Antigravity CLI supports text input in LearnHarness.");
				}
				const prompt = [
					systemPrompt,
					"Follow the LearnHarness transcript below. Use only the LearnHarness tools listed here. Never use Antigravity's own tools.",
					"Return a JSON object matching the schema: put any learner-facing message in text, and any requested LearnHarness tool calls in tool_calls (each with its exact name and a JSON object encoded as a string in arguments). If you do not need any tools, return an empty tool_calls array [].",
					JSON.stringify(tools.map(toToolDeclaration)),
					"<learnharness-transcript>",
					...userContent.flatMap((block) => block.type === "text" ? [block.text] : []),
					"</learnharness-transcript>",
				].join("\n\n");
				cwd = await mkdtemp(join(tmpdir(), "learnharness-agy-"));
				const cliModel = toAntigravityCliModel(model, options?.reasoning);
				const args = [
					"--input-format", "stream-json",
					"--output-format", "stream-json",
					"--disable-slash-commands",
					"--model", cliModel,
					"--settings", CLI_SETTINGS,
					"--json-schema", OUTPUT_SCHEMA,
				];
				stream.push({ type: "start", partial: message });
				const stdout = await run(
					binary,
					args,
					{
						cwd,
						env: accountEnvironment(),
						windowsHide: true,
						signal: options?.signal,
						timeout: CLI_TIMEOUT_MS,
						maxBuffer: 8 * 1024 * 1024,
						killSignal: "SIGKILL",
					},
					`${JSON.stringify({ event: "user", message: { content: prompt } })}\n`,
				);
				options?.signal?.throwIfAborted();
				const { output, usage } = parseResult(stdout);
				const cacheRead = tokenCount(usage?.cache_read_tokens);
				const rawInput = tokenCount(usage?.input_tokens);
				// `agy` includes cache_read_tokens in input_tokens on initial turns,
				// while follow-up steps may report uncached input directly.
				const input = rawInput >= cacheRead ? rawInput - cacheRead : rawInput;
				// `agy`'s output_tokens already includes thinking_tokens (`input_tokens + output_tokens = total_tokens`).
				const outputTokens = tokenCount(usage?.output_tokens);
				const hasReasoning = typeof usage?.thinking_tokens === "number"
					&& Number.isSafeInteger(usage.thinking_tokens)
					&& usage.thinking_tokens >= 0;
				Object.assign(message.usage, {
					input,
					output: outputTokens,
					cacheRead,
					totalTokens: input + cacheRead + outputTokens,
					...(hasReasoning ? { reasoning: usage.thinking_tokens as number } : {}),
				});
				const toolCalls: ToolCall[] = [];
				for (const requested of output.tool_calls) {
					if (!requested.name || !tools.some((tool) => tool.name === requested.name)) {
						throw new Error("Antigravity requested an unavailable LearnHarness tool.");
					}
					const parsedArgs: unknown = JSON.parse(requested.arguments);
					if (!parsedArgs || typeof parsedArgs !== "object" || Array.isArray(parsedArgs)) {
						throw new Error("Antigravity returned invalid tool arguments.");
					}
					toolCalls.push({
						type: "toolCall",
						id: randomUUID(),
						name: requested.name,
						arguments: parsedArgs as ToolCall["arguments"],
					});
				}
				if (toolCalls.length === 0 && !output.text.trim()) {
					throw new Error("Antigravity returned an empty response.");
				}
				if (output.text.trim()) {
					message.content.push({ type: "text", text: "" });
					stream.push({ type: "text_start", contentIndex: 0, partial: message });
					message.content[0] = { type: "text", text: output.text };
					stream.push({ type: "text_delta", contentIndex: 0, delta: output.text, partial: message });
					stream.push({ type: "text_end", contentIndex: 0, content: output.text, partial: message });
				}
				for (const toolCall of toolCalls) {
					const contentIndex = message.content.push(toolCall) - 1;
					stream.push({ type: "toolcall_start", contentIndex, partial: message });
					stream.push({ type: "toolcall_end", contentIndex, toolCall, partial: message });
				}
				message.stopReason = toolCalls.length > 0 ? "toolUse" : "stop";
				stream.push({ type: "done", reason: message.stopReason, message });
			} catch (error) {
				message.stopReason = options?.signal?.aborted ? "aborted" : "error";
				message.errorMessage = message.stopReason === "aborted"
					? "Request was aborted"
					: error instanceof SyntaxError
						? "Antigravity returned an invalid response."
						: error instanceof Error
							? error.message
							: "Antigravity request failed.";
				stream.push({ type: "error", reason: message.stopReason, error: message });
			} finally {
				stream.end();
				if (cwd) await rm(cwd, { recursive: true, force: true }).catch(() => {});
			}
		})();
		return stream;
	};
}

export function createAntigravityProvider(): Provider {
	const stream = createAntigravityStream();
	return createProvider({
		id: ANTIGRAVITY_PROVIDER,
		name: ANTIGRAVITY_LABEL,
		auth: { apiKey: { name: ANTIGRAVITY_LABEL, resolve: async () => ({ auth: {}, source: "agy CLI" }) } },
		models: ANTIGRAVITY_MODELS,
		api: { stream, streamSimple: stream },
	});
}
