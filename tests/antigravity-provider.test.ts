import assert from "node:assert/strict";
import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { EventEmitter } from "node:events";
import { existsSync } from "node:fs";
import { createInterface } from "node:readline";
import { PassThrough } from "node:stream";
import { test } from "node:test";

import type { AssistantMessage, AssistantMessageEvent, Message } from "@earendil-works/pi-ai";
import { normalizeContext } from "@earendil-works/pi-ai/utils/transcript";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";

import { antigravityLiveIdleTimeoutMs, ANTIGRAVITY_LIVE_IDLE_TIMEOUT_MS } from "../src/agent/antigravity/live-sessions.ts";
import {
	ANTIGRAVITY_MODELS,
	createAntigravityProvider,
	createAntigravityStream,
	toAntigravityAcpArgs,
	toAntigravityCliModel,
	type SpawnAntigravity,
	type SpawnAntigravityOptions,
} from "../src/agent/antigravity/provider.ts";
import {
	buildMissingQuestionRecoveryPrompt,
	buildSystemPromptAppend,
	toAntigravityInput,
} from "../src/agent/antigravity/transcript.ts";
import { needsSendToUser } from "../src/agent/tools/send-to-user.ts";
import { subscriptionLabel } from "../src/core/prices.ts";
import { isProviderKeyRefusal, providerKeyMissing, sanitizeUserSettings } from "../src/core/settings.ts";
import { toModelDto } from "../src/server/model-catalog.ts";
import { SETTINGS_SECTIONS } from "../src/server/settings-body.ts";

const provider = createAntigravityProvider();
const hydrogen = provider.getModels().find((m) => m.id === "gemini-4-hydrogen")!;
const carbon = provider.getModels().find((m) => m.id === "gemini-4-carbon")!;
const neon = provider.getModels().find((m) => m.id === "gemini-4-neon")!;
const opus = provider.getModels().find((m) => m.id === "claude-opus-5-5")!;
const sonnet = provider.getModels().find((m) => m.id === "claude-sonnet-5-5")!;

const TINY_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

const tools = [
	{ name: "lookup", description: "Look up a fact", parameters: { type: "object", properties: { query: { type: "string" } }, required: ["query"] } },
	{ name: "quiz", description: "Ask a question", parameters: { type: "object", properties: { prompt: { type: "string" } }, required: ["prompt"] } },
];

type FakeMcpServer = {
	name: string;
	type: string;
	url: string;
	headers: Array<{ name: string; value: string }>;
};

type FakeAcpContext = {
	send(payload: Record<string, unknown>): void;
	sendRaw(line: string): void;
	requestPermission(toolName: string): Promise<string | null>;
	connectMcp(): Promise<{ client: Client; close(): Promise<void> }>;
	readonly sessionNewParams: Record<string, unknown>;
	readonly mcpServers: FakeMcpServer[];
	readonly modelId: string;
	readonly cancelled: boolean;
	readonly onCancel: Promise<void>;
	readonly killSignal: AbortSignal;
	readonly promptIndex: number;
};

type FakeAcpBehavior = {
	onInitialize?: (ctx: { send: (p: Record<string, unknown>) => void; id: number | string }) => boolean;
	onPrompt: (params: { sessionId: string; prompt: unknown[] }, ctx: FakeAcpContext) => Promise<Record<string, unknown> | void>;
};

function createFakeAcpChild(behavior: FakeAcpBehavior): ChildProcessWithoutNullStreams {
	const emitter = new EventEmitter();
	const stdin = new PassThrough();
	const stdout = new PassThrough();
	const stderr = new PassThrough();
	let closed = false;
	const killController = new AbortController();
	let nextServerId = 10_000;
	const serverPending = new Map<number | string, (msg: Record<string, unknown>) => void>();

	const send = (payload: Record<string, unknown>) => {
		if (!closed) stdout.write(`${JSON.stringify(payload)}\n`);
	};
	const sendRaw = (line: string) => {
		if (!closed) stdout.write(`${line}\n`);
	};

	const close = (code = 0) => {
		if (closed) return;
		closed = true;
		killController.abort();
		rl.close();
		stdout.end();
		stderr.end();
		emitter.emit("close", code, null);
	};

	let sessionNewParams: Record<string, unknown> = {};
	let mcpServers: FakeMcpServer[] = [];
	let modelId = "";
	let cancelled = false;
	let promptCount = 0;
	let resolveCancel!: () => void;
	const onCancel = new Promise<void>((resolve) => { resolveCancel = resolve; });

	const rl = createInterface({ input: stdin });
	rl.on("line", (line) => {
		if (!line.trim() || closed) return;
		const msg = JSON.parse(line) as Record<string, unknown>;
		if (msg.id !== undefined && msg.method === undefined) {
			const resolver = serverPending.get(msg.id as number | string);
			if (resolver) {
				serverPending.delete(msg.id as number | string);
				resolver(msg);
			}
			return;
		}

		const id = msg.id as number | string | undefined;
		const method = msg.method as string | undefined;
		const params = (msg.params ?? {}) as Record<string, unknown>;

		if (method === "initialize" && id !== undefined) {
			if (behavior.onInitialize?.({ send, id })) return;
			send({ jsonrpc: "2.0", id, result: { protocolVersion: 1 } });
			return;
		}
		if (method === "session/new" && id !== undefined) {
			sessionNewParams = params;
			mcpServers = Array.isArray(params.mcpServers) ? params.mcpServers as FakeMcpServer[] : [];
			send({ jsonrpc: "2.0", id, result: { sessionId: "acp_sess_1" } });
			return;
		}
		if (method === "session/set_model" && id !== undefined) {
			modelId = String(params.modelId ?? "");
			send({ jsonrpc: "2.0", id, result: {} });
			return;
		}
		if (method === "session/cancel") {
			cancelled = true;
			resolveCancel();
			return;
		}
		if (method === "session/prompt" && id !== undefined) {
			const promptIndex = ++promptCount;
			const ctx: FakeAcpContext = {
				send,
				sendRaw,
				requestPermission: (toolName: string) => new Promise((resolve) => {
					const reqId = nextServerId++;
					serverPending.set(reqId, (reply) => {
						const result = reply.result as { outcome?: { outcome?: string; optionId?: string } } | undefined;
						resolve(result?.outcome?.optionId ?? null);
					});
					send({
						jsonrpc: "2.0",
						id: reqId,
						method: "session/request_permission",
						params: {
							sessionId: "acp_sess_1",
							toolCall: { toolCallId: `tc_${reqId}`, name: toolName },
							options: [
								{ optionId: "allow", kind: "allow_once", name: "Allow" },
								{ optionId: "deny", kind: "reject_once", name: "Deny" },
							],
						},
					});
				}),
				connectMcp: async () => {
					const server = mcpServers[0];
					assert.ok(server, "expected an MCP server config in session/new");
					const headers = Object.fromEntries(server.headers.map((h) => [h.name, h.value]));
					const transport = new StreamableHTTPClientTransport(new URL(server.url), {
						requestInit: { headers },
					});
					const client = new Client({ name: "fake-agy", version: "1.5.25" });
					await client.connect(transport);
					return {
						client,
						close: async () => {
							await Promise.allSettled([client.close(), transport.close()]);
						},
					};
				},
				get sessionNewParams() { return sessionNewParams; },
				get mcpServers() { return mcpServers; },
				get modelId() { return modelId; },
				get cancelled() { return cancelled; },
				onCancel,
				killSignal: killController.signal,
				promptIndex,
			};

			void behavior.onPrompt(
				{ sessionId: String(params.sessionId ?? ""), prompt: Array.isArray(params.prompt) ? params.prompt : [] },
				ctx,
			).then((result) => {
				if (result !== undefined) send({ jsonrpc: "2.0", id, result });
			}).catch((error: unknown) => {
				send({
					jsonrpc: "2.0",
					id,
					error: { code: -32603, message: error instanceof Error ? error.message : String(error) },
				});
			});
		}
	});

	const child = Object.assign(emitter, {
		stdin,
		stdout,
		stderr,
		kill: () => {
			queueMicrotask(() => close(0));
			return true;
		},
	});

	return child as unknown as ChildProcessWithoutNullStreams;
}

test("toAntigravityCliModel maps Gemini 4 and Claude 5.5 models and reasoning efforts accurately", () => {
	assert.equal(toAntigravityCliModel(hydrogen), "gemini-4-hydrogen-medium");
	assert.equal(toAntigravityCliModel(hydrogen, "low"), "gemini-4-hydrogen-low");
	assert.equal(toAntigravityCliModel(hydrogen, "xhigh"), "gemini-4-hydrogen-xhigh");
	assert.equal(toAntigravityCliModel(carbon, "high"), "gemini-4-carbon-high");
	assert.equal(toAntigravityCliModel(carbon, "xhigh"), "gemini-4-carbon-high");
	assert.equal(toAntigravityCliModel(neon, "xhigh"), "gemini-4-neon-xhigh");
	assert.equal(toAntigravityCliModel(opus), "claude-opus-5-5-medium");
	assert.equal(toAntigravityCliModel(opus, "xhigh"), "claude-opus-5-5-high");
	assert.equal(toAntigravityCliModel(sonnet, "low"), "claude-sonnet-5-5-low");
	assert.equal(toAntigravityCliModel({ id: "gemini-4-neon-low" }, "high"), "gemini-4-neon-low");
});

test("ACP streams thinking + text deltas incrementally, strips API/cloud env, reports cliContextWindow, and computes ACP usage without double-counting", async (t) => {
	const forbidden = [
		"GEMINI_API_KEY",
		"GOOGLE_API_KEY",
		"GOOGLE_GENAI_USE_VERTEXAI",
		"GOOGLE_GENAI_USE_ENTERPRISE",
		"GOOGLE_APPLICATION_CREDENTIALS",
		"GOOGLE_CLOUD_PROJECT",
		"GOOGLE_CLOUD_LOCATION",
		"GCLOUD_PROJECT",
		"LH_DESKTOP_API_SECRET",
	];
	for (const key of forbidden) {
		const old = process.env[key];
		process.env[key] = "must-not-pass";
		t.after(() => {
			if (old === undefined) delete process.env[key];
			else process.env[key] = old;
		});
	}

	let capturedCwd = "";
	let capturedArgs: string[] = [];
	let capturedModel = "";
	let capturedSystemAppend = "";

	const spawnFake: SpawnAntigravity = (binary, args, options: SpawnAntigravityOptions) => {
		assert.equal(binary, "/fake/agy");
		capturedArgs = args;
		capturedCwd = options.cwd;
		assert.ok(existsSync(options.cwd));
		for (const key of forbidden) {
			assert.equal(options.env[key], undefined, `${key} must not reach agy`);
		}
		return createFakeAcpChild({
			async onPrompt(_params, ctx) {
				capturedModel = ctx.modelId;
				const meta = ctx.sessionNewParams._meta as { antigravity?: { systemPrompt?: { append?: string } } };
				capturedSystemAppend = meta?.antigravity?.systemPrompt?.append ?? "";
				assert.equal(ctx.mcpServers.length, 0, "text-only turn should not start an HTTP MCP server");

				ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "usage_update", used: 4200, size: 1_048_576 } } });
				ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "Step 1. " } } } });
				ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "Step 2." } } } });
				ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Hello " } } } });
				ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "world!" } } } });

				return {
					stopReason: "end_turn",
					usage: {
						inputTokens: 12_562,
						cachedReadTokens: 8_341,
						cachedWriteTokens: 0,
						outputTokens: 127,
						thoughtTokens: 72,
						totalTokens: 21_030,
					},
				};
			},
		});
	};

	const context = normalizeContext({
		systemPrompt: "Be a great tutor.",
		tools: [],
		messages: [{ role: "user", content: "Explain recursion.", timestamp: 1 }],
	});

	const stream = createAntigravityStream(() => "/fake/agy", spawnFake)(neon, context, { reasoning: "xhigh" });
	const events: AssistantMessageEvent[] = [];
	for await (const event of stream) events.push(event);

	assert.deepEqual(capturedArgs, toAntigravityAcpArgs());
	assert.equal(capturedModel, "gemini-4-neon-xhigh");
	assert.match(capturedSystemAppend, /Be a great tutor\./);
	assert.match(capturedSystemAppend, /No tools are available/);

	const types = events.map((e) => e.type);
	assert.deepEqual(types, [
		"start",
		"thinking_start",
		"thinking_delta",
		"thinking_delta",
		"thinking_end",
		"text_start",
		"text_delta",
		"text_delta",
		"text_end",
		"done",
	]);

	const done = events.at(-1);
	assert.equal(done?.type, "done");
	const msg = done.message as AssistantMessage & { cliContextWindow?: number };
	assert.equal(msg.stopReason, "stop");
	assert.equal(msg.cliContextWindow, 1_048_576);
	assert.deepEqual(msg.content, [
		{ type: "thinking", thinking: "Step 1. Step 2." },
		{ type: "text", text: "Hello world!" },
	]);
	// ACP inputTokens (12562) already excludes cachedReadTokens (8341),
	// and outputTokens (127) already includes thoughtTokens (72).
	assert.equal(msg.usage.input, 12_562);
	assert.equal(msg.usage.cacheRead, 8_341);
	assert.equal(msg.usage.cacheWrite, 0);
	assert.equal(msg.usage.output, 127);
	assert.equal((msg.usage as { reasoning?: number }).reasoning, 72);
	assert.equal(msg.usage.totalTokens, 21_030);
	assert.equal(subscriptionLabel(`${neon.provider}:${neon.id}`), "Google Antigravity");

	// Allow async rm cleanup to settle.
	await new Promise((r) => setTimeout(r, 20));
	assert.equal(existsSync(capturedCwd), false);
});

test("ACP forwards native image blocks in single-turn prompts and multi-turn replays", async () => {
	const receivedPrompts: unknown[][] = [];
	const spawnFake: SpawnAntigravity = () => createFakeAcpChild({
		async onPrompt(params) {
			receivedPrompts.push(params.prompt);
			return { stopReason: "end_turn", usage: { inputTokens: 100, outputTokens: 10, totalTokens: 110 } };
		},
	});

	const streamFn = createAntigravityStream(() => "/fake/agy", spawnFake);

	// 1. Single-turn prompt with text + image
	const singleCtx = normalizeContext({
		systemPrompt: "Inspect the image.",
		tools: [],
		messages: [{
			role: "user",
			content: [
				{ type: "text", text: "What color is this pixel?" },
				{ type: "image", data: TINY_PNG_B64, mimeType: "image/png" },
			],
			timestamp: 1,
		}],
	});
	const res1 = await streamFn(hydrogen, singleCtx).result();
	assert.equal(res1.stopReason, "stop");
	assert.deepEqual(receivedPrompts[0], [
		{ type: "text", text: "What color is this pixel?" },
		{ type: "image", data: TINY_PNG_B64, mimeType: "image/png" },
	]);

	// 2. Multi-turn replay preserving images in user + toolResult messages
	const replayMessages: Message[] = [
		{ role: "user", content: [{ type: "text", text: "See sketch" }, { type: "image", data: TINY_PNG_B64, mimeType: "image/png" }], timestamp: 1 },
		{
			role: "assistant",
			api: "antigravity-cli",
			provider: "antigravity",
			model: "gemini-4-hydrogen",
			content: [{ type: "toolCall", id: "call_1", name: "lookup", arguments: { query: "sketch" } }],
			usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
			stopReason: "toolUse",
			timestamp: 2,
		},
		{
			role: "toolResult",
			toolCallId: "call_1",
			toolName: "lookup",
			content: [{ type: "text", text: "Rendered image" }, { type: "image", data: TINY_PNG_B64, mimeType: "image/png" }],
			isError: false,
			timestamp: 3,
		},
	];
	const replayCtx = normalizeContext({ systemPrompt: "Inspect.", tools, messages: replayMessages });
	const res2 = await streamFn(hydrogen, replayCtx).result();
	assert.equal(res2.stopReason, "stop");
	assert.equal(receivedPrompts[1]?.filter((b) => (b as { type?: string }).type === "image").length, 2);
});

test("ACP + MCP bridges sequential tool calls on ONE live session, enforces Bearer auth & strict tool permissions, and forwards toolResult images", async () => {
	let spawns = 0;
	let unauthorizedStatus = 0;
	const permissionDecisions: Record<string, string | null> = {};
	let toolAResultContent: unknown[] = [];

	const spawnFake: SpawnAntigravity = () => {
		spawns++;
		return createFakeAcpChild({
			async onPrompt(_params, ctx) {
				if (ctx.promptIndex > 1) {
					ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "[NO_TOOL]" } } } });
					return { stopReason: "end_turn" };
				}
				ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "usage_update", used: 5000, size: 1_048_576 } } });

				// Verify unauthenticated HTTP request to the loopback MCP bridge gets 401.
				const badResp = await fetch(ctx.mcpServers[0]!.url, {
					method: "POST",
					headers: { "Content-Type": "application/json", Authorization: "Bearer wrong-token" },
					body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list" }),
				});
				unauthorizedStatus = badResp.status;

				// Verify strict permission policy: built-in & undeclared MCP tools are DENIED; declared MCP tools are ALLOWED.
				permissionDecisions.run_command = await ctx.requestPermission("run_command");
				permissionDecisions.read_file = await ctx.requestPermission("read_file");
				permissionDecisions.undeclared = await ctx.requestPermission("mcp_learnharness_secret_tool");
				permissionDecisions.lookup = await ctx.requestPermission("mcp_learnharness_lookup");

				const mcp = await ctx.connectMcp();
				try {
					const listed = await mcp.client.listTools();
					assert.deepEqual(listed.tools.map((t) => t.name), ["lookup", "quiz"]);

					// Tool call #1: lookup (held until Pi resolves via continueTurn)
					ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "Need lookup first." } } } });
					const result1 = await mcp.client.callTool({ name: "lookup", arguments: { query: "trees" } });
					toolAResultContent = result1.content as unknown[];

					// Tool call #2: quiz on the SAME live ACP session
					permissionDecisions.quiz = await ctx.requestPermission("mcp_learnharness_quiz");
					ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Now a quick check." } } } });
					const result2 = await mcp.client.callTool({ name: "quiz", arguments: { prompt: "What is depth?" } });
					assert.equal((result2.content as Array<{ text?: string }>)[0]?.text, "Learner answered: height");

					ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Correct!" } } } });
					return {
						stopReason: "end_turn",
						usage: { inputTokens: 900, cachedReadTokens: 8_100, cachedWriteTokens: 0, outputTokens: 150, thoughtTokens: 40, totalTokens: 9_150 },
					};
				} finally {
					await mcp.close();
				}
			},
		});
	};

	const streamFn = createAntigravityStream(() => "/fake/agy", spawnFake);
	const sessionId = "chat_live_reuse_1";
	const baseMessages: Message[] = [{ role: "user", content: "Teach me trees.", timestamp: 1 }];

	// Step 1: emits thinking + toolCall(lookup) and parks the live ACP session
	const step1 = await streamFn(neon, normalizeContext({ systemPrompt: "Teach.", tools, messages: baseMessages }), { sessionId, reasoning: "high" }).result();
	assert.equal(step1.stopReason, "toolUse");
	assert.equal((step1 as AssistantMessage & { cliContextWindow?: number }).cliContextWindow, 1_048_576);
	const call1 = step1.content.find((b) => b.type === "toolCall");
	assert.ok(call1?.type === "toolCall" && call1.name === "lookup");
	assert.deepEqual(call1.arguments, { query: "trees" });

	// Step 2: Pi returns toolResult (with text + image) -> resumes SAME live ACP session!
	const messages2: Message[] = [
		...baseMessages,
		step1,
		{
			role: "toolResult",
			toolCallId: call1.id,
			toolName: "lookup",
			content: [{ type: "text", text: "Found diagram" }, { type: "image", data: TINY_PNG_B64, mimeType: "image/png" }],
			isError: false,
			timestamp: 2,
		},
	];
	const step2 = await streamFn(neon, normalizeContext({ systemPrompt: "Teach.", tools, messages: messages2 }), { sessionId, reasoning: "high" }).result();
	assert.equal(step2.stopReason, "toolUse");
	assert.equal((step2 as AssistantMessage & { cliContextWindow?: number }).cliContextWindow, 1_048_576);
	const call2 = step2.content.find((b) => b.type === "toolCall");
	assert.ok(call2?.type === "toolCall" && call2.name === "quiz");

	// Step 3: Pi returns learner answer -> finishes SAME live ACP session with warm cache usage!
	const messages3: Message[] = [
		...messages2,
		step2,
		{
			role: "toolResult",
			toolCallId: call2.id,
			toolName: "quiz",
			content: [{ type: "text", text: "Learner answered: height" }],
			isError: false,
			timestamp: 3,
		},
	];
	const step3 = await streamFn(neon, normalizeContext({ systemPrompt: "Teach.", tools, messages: messages3 }), { sessionId, reasoning: "high" }).result();
	assert.equal(step3.stopReason, "stop");
	assert.deepEqual(step3.content, [{ type: "text", text: "Correct!" }]);
	assert.equal(step3.usage.cacheRead, 8_100);
	assert.equal(step3.usage.input, 900);
	assert.equal(step3.usage.output, 150);
	assert.equal(step3.usage.totalTokens, 9_150);

	assert.equal(spawns, 1, "all 3 Pi steps must reuse the single warm ACP session");
	assert.equal(unauthorizedStatus, 401);
	assert.deepEqual(permissionDecisions, {
		run_command: "deny",
		read_file: "deny",
		undeclared: "deny",
		lookup: "allow",
		quiz: "allow",
	});
	assert.deepEqual(toolAResultContent, [
		{ type: "text", text: "Found diagram" },
		{ type: "image", data: TINY_PNG_B64, mimeType: "image/png" },
	]);
});

test("Parked ACP session retires cleanly on idle timeout and falls back to fresh session replay", async (t) => {
	const previousTimeout = antigravityLiveIdleTimeoutMs.current;
	antigravityLiveIdleTimeoutMs.current = 40;
	t.after(() => { antigravityLiveIdleTimeoutMs.current = previousTimeout; });

	let spawns = 0;
	let replaySeen = "";
	const spawnFake: SpawnAntigravity = () => {
		const id = ++spawns;
		return createFakeAcpChild({
			async onPrompt(params, ctx) {
				if (id === 1) {
					const mcp = await ctx.connectMcp();
					try {
						await mcp.client.callTool({ name: "quiz", arguments: { prompt: "Wait for learner" } }, undefined, { signal: ctx.killSignal });
					} catch {
						/* Bridge/process closes when idle timeout kills parked session. */
					} finally {
						await mcp.close();
					}
					return;
				}
				if (ctx.promptIndex > 1) {
					ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "[NO_TOOL]" } } } });
					return { stopReason: "end_turn" };
				}
				replaySeen = params.prompt.map((b) => (b as { text?: string }).text ?? "").join("\n");
				ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Replayed cleanly!" } } } });
				return { stopReason: "end_turn", usage: { inputTokens: 500, outputTokens: 20, totalTokens: 520 } };
			},
		});
	};

	const streamFn = createAntigravityStream(() => "/fake/agy", spawnFake);
	const sessionId = "chat_idle_timeout";
	const initial: Message[] = [{ role: "user", content: "Quiz me.", timestamp: 1 }];
	const step1 = await streamFn(carbon, normalizeContext({ systemPrompt: "Teach.", tools, messages: initial }), { sessionId }).result();
	assert.equal(step1.stopReason, "toolUse");
	const call = step1.content[0];
	assert.ok(call?.type === "toolCall");

	// Wait past the 40ms idle timeout so parked session retires before learner replies.
	await new Promise((r) => setTimeout(r, 90));

	const step2 = await streamFn(
		carbon,
		normalizeContext({
			systemPrompt: "Teach.",
			tools,
			messages: [
				...initial,
				step1,
				{ role: "toolResult", toolCallId: call.id, toolName: "quiz", content: [{ type: "text", text: "My delayed answer" }], isError: false, timestamp: 2 },
			],
		}),
		{ sessionId },
	).result();

	assert.equal(spawns, 2);
	assert.equal(step2.stopReason, "stop");
	assert.deepEqual(step2.content, [{ type: "text", text: "Replayed cleanly!" }]);
	assert.match(replaySeen, /My delayed answer/);
	assert.equal(ANTIGRAVITY_LIVE_IDLE_TIMEOUT_MS, 120_000);
});

test("MCP cancellation (notifications/cancelled) while parked retires cleanly and replays on learner answer", async () => {
	let spawns = 0;
	const spawnFake: SpawnAntigravity = () => {
		const id = ++spawns;
		return createFakeAcpChild({
			async onPrompt(_params, ctx) {
				if (id === 1) {
					const mcp = await ctx.connectMcp();
					const ac = new AbortController();
					setTimeout(() => ac.abort(), 30);
					try {
						await mcp.client.callTool({ name: "quiz", arguments: { prompt: "Slow question" } }, undefined, { signal: ac.signal });
					} catch {
						/* Expected MCP cancellation */
					} finally {
						await mcp.close();
					}
					return { stopReason: "end_turn" };
				}
				if (ctx.promptIndex > 1) {
					ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "[NO_TOOL]" } } } });
					return { stopReason: "end_turn" };
				}
				ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Recovered after cancel" } } } });
				return { stopReason: "end_turn", usage: { inputTokens: 200, outputTokens: 15, totalTokens: 215 } };
			},
		});
	};

	const streamFn = createAntigravityStream(() => "/fake/agy", spawnFake);
	const sessionId = "chat_mcp_cancel";
	const initial: Message[] = [{ role: "user", content: "Start.", timestamp: 1 }];
	const step1 = await streamFn(carbon, normalizeContext({ systemPrompt: "Teach.", tools, messages: initial }), { sessionId }).result();
	assert.equal(step1.stopReason, "toolUse");
	const call = step1.content[0];
	assert.ok(call?.type === "toolCall");

	// Wait for fake agy to abort its MCP tools/call (simulating 180s context deadline exceeded).
	await new Promise((r) => setTimeout(r, 80));

	const step2 = await streamFn(
		carbon,
		normalizeContext({
			systemPrompt: "Teach.",
			tools,
			messages: [
				...initial,
				step1,
				{ role: "toolResult", toolCallId: call.id, toolName: "quiz", content: [{ type: "text", text: "Late answer" }], isError: false, timestamp: 2 },
			],
		}),
		{ sessionId },
	).result();

	assert.equal(spawns, 2);
	assert.equal(step2.stopReason, "stop");
	assert.deepEqual(step2.content, [{ type: "text", text: "Recovered after cancel" }]);
});

test("AbortSignal sends session/cancel and aborts cleanly; pre-aborted signal never spawns CLI", async () => {
	let spawns = 0;
	let sawCancel = false;
	const spawnFake: SpawnAntigravity = () => {
		spawns++;
		return createFakeAcpChild({
			async onPrompt(_params, ctx) {
				ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "Working..." } } } });
				await ctx.onCancel;
				sawCancel = ctx.cancelled;
			},
		});
	};

	const streamFn = createAntigravityStream(() => "/fake/agy", spawnFake);
	const ctx = normalizeContext({ systemPrompt: "Teach.", tools: [], messages: [{ role: "user", content: "Hi", timestamp: 1 }] });

	const preAborted = await streamFn(hydrogen, ctx, { signal: AbortSignal.abort() }).result();
	assert.equal(preAborted.stopReason, "aborted");
	assert.equal(spawns, 0);

	const controller = new AbortController();
	const live = streamFn(hydrogen, ctx, { signal: controller.signal });
	for await (const event of live) {
		if (event.type === "thinking_delta") controller.abort();
	}
	const final = await live.result();
	assert.equal(final.stopReason, "aborted");
	assert.equal(spawns, 1);
	assert.equal(sawCancel, true);
});

test("ACP maps -32000 auth errors, missing binary, and malformed stdout lines cleanly", async () => {
	const ctx = normalizeContext({ systemPrompt: "Teach.", tools: [], messages: [{ role: "user", content: "Hi", timestamp: 1 }] });

	const missingRes = await createAntigravityStream(() => null)(carbon, ctx).result();
	assert.equal(missingRes.stopReason, "error");
	assert.match(missingRes.errorMessage ?? "", /not found/i);

	const authRes = await createAntigravityStream(() => "/fake/agy", () => createFakeAcpChild({
		onInitialize: ({ send, id }) => {
			send({ jsonrpc: "2.0", id, error: { code: -32000, message: "Authentication required" } });
			return true;
		},
		async onPrompt() {},
	}))(carbon, ctx).result();
	assert.equal(authRes.stopReason, "error");
	assert.match(authRes.errorMessage ?? "", /Sign in to your Google account/i);

	const malformedRes = await createAntigravityStream(() => "/fake/agy", () => createFakeAcpChild({
		async onPrompt(_params, ctx) {
			ctx.sendRaw("not-valid-json");
		},
	}))(carbon, ctx).result();
	assert.equal(malformedRes.stopReason, "error");
	assert.match(malformedRes.errorMessage ?? "", /malformed ACP output/i);
});

test("Antigravity contracts, settings, refusal, model DTOs, and send_to_user routing match LearnHarness invariants", () => {
	assert.deepEqual(SETTINGS_SECTIONS.antigravity({ enabled: true }), { ok: true, settings: { enabled: true } });
	assert.equal(SETTINGS_SECTIONS.antigravity({ enabled: "yes" }).ok, false);
	assert.deepEqual(sanitizeUserSettings({ version: 1, antigravity: { enabled: true } })?.antigravity, { enabled: true });
	assert.deepEqual(sanitizeUserSettings({ version: 1, antigravity: { enabled: "yes" } })?.antigravity, {});
	const refusal = providerKeyMissing("antigravity", ["strong"]);
	assert.ok(isProviderKeyRefusal(refusal.error));
	assert.match(refusal.error, /Google Antigravity is unavailable/);
	assert.equal(ANTIGRAVITY_MODELS.length, 5);
	for (const model of ANTIGRAVITY_MODELS) {
		const dto = toModelDto(model);
		assert.equal(dto.cost, null);
		assert.equal(dto.contextWindow, null);
		assert.equal(dto.maxTokens, null);
		assert.equal(dto.reasoning, true);
		assert.deepEqual(dto.input, ["text", "image"]);
	}
	assert.equal(needsSendToUser(opus), true);
	assert.equal(needsSendToUser(sonnet), true);
	assert.equal(needsSendToUser(neon), false);
});

test("Antigravity transcript uses mcp_learnharness_* tool names on replay and reinforces question tool delivery", () => {
	const singleCtx = normalizeContext({
		systemPrompt: "Teach clearly.",
		tools: [],
		messages: [{ role: "user", content: "Hello", timestamp: 1 }],
	});
	const single = toAntigravityInput(singleCtx.messages);
	assert.deepEqual(single.promptBlocks, [{ type: "text", text: "Hello" }]);
	const noQuestionAppend = buildSystemPromptAppend("Teach clearly.", [tools[0]!]);
	assert.match(noQuestionAppend, /`lookup` -> `mcp_learnharness_lookup`/);
	assert.doesNotMatch(noQuestionAppend, /does NOT display a question card/);

	const questionAppend = buildSystemPromptAppend("Teach clearly.", tools);
	assert.match(questionAppend, /`quiz` -> `mcp_learnharness_quiz`/);
	assert.match(questionAppend, /does NOT display a question card/);

	const replayCtx = normalizeContext({
		systemPrompt: "Teach clearly.",
		tools,
		messages: [
			{ role: "user", content: "Start", timestamp: 1 },
			{
				role: "assistant",
				api: "antigravity-cli",
				provider: "antigravity",
				model: "gemini-4-neon",
				content: [
					{ type: "toolCall", id: "c1", name: "quiz", arguments: { prompt: "Q1" } },
					{ type: "toolCall", id: "c2", name: "retired_tool", arguments: {} },
				],
				usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				stopReason: "toolUse",
				timestamp: 2,
			},
			{ role: "toolResult", toolCallId: "c1", toolName: "quiz", content: [{ type: "text", text: "A1" }], isError: false, timestamp: 3 },
			{ role: "toolResult", toolCallId: "c2", toolName: "retired_tool", content: [{ type: "text", text: "OK" }], isError: false, timestamp: 4 },
		],
	});
	const replay = toAntigravityInput(replayCtx.messages);
	const replayText = replay.promptBlocks.map((b) => (b.type === "text" ? b.text : "")).join("\n");
	assert.match(replayText, /\[tool call mcp_learnharness_quiz\]/);
	assert.match(replayText, /\[tool result mcp_learnharness_quiz\]/);
	assert.match(replayText, /\[tool call retired_tool\]/);
	assert.match(replayText, /invoke any required mcp_learnharness_\* tool in this turn/);
	assert.match(buildMissingQuestionRecoveryPrompt(["lookup", "quiz"]), /mcp_learnharness_quiz/);
});

test("Warm ACP recovery catches dropped quiz calls on the same live session while preserving streamed prose", async () => {
	let spawns = 0;
	let seenRecoveryPrompt = "";

	const spawnFake: SpawnAntigravity = () => {
		spawns++;
		return createFakeAcpChild({
			async onPrompt(params, ctx) {
				if (ctx.promptIndex === 1) {
					ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "usage_update", used: 4000, size: 1_048_576 } } });
					ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "Planning quiz." } } } });
					ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Verifique essa regra no caso abaixo." } } } });
					return {
						stopReason: "end_turn",
						usage: { inputTokens: 1_000, cachedReadTokens: 200, cachedWriteTokens: 0, outputTokens: 100, thoughtTokens: 40, totalTokens: 1_300 },
					};
				}
				seenRecoveryPrompt = params.prompt.map((b) => (b as { text?: string }).text ?? "").join("\n");
				// Any extra thinking/text emitted during recovery prompt must not leak into step1!
				ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "Oops, sending quiz." } } } });
				ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Sending quiz now." } } } });
				assert.equal(await ctx.requestPermission("mcp_learnharness_quiz"), "allow");
				const mcp = await ctx.connectMcp();
				try {
					const answer = await mcp.client.callTool({ name: "quiz", arguments: { prompt: "What happens here?" } });
					assert.equal((answer.content as Array<{ text?: string }>)[0]?.text, "Infinite loop");
					ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Exatamente!" } } } });
					return {
						stopReason: "end_turn",
						usage: { inputTokens: 150, cachedReadTokens: 1_100, cachedWriteTokens: 0, outputTokens: 30, thoughtTokens: 10, totalTokens: 1_280 },
					};
				} finally {
					await mcp.close();
				}
			},
		});
	};

	const streamFn = createAntigravityStream(() => "/fake/agy", spawnFake);
	const sessionId = "chat_recover_quiz";
	const baseMessages: Message[] = [{ role: "user", content: "Continue.", timestamp: 1 }];

	const step1 = await streamFn(neon, normalizeContext({ systemPrompt: "Teach.", tools, messages: baseMessages }), { sessionId, reasoning: "high" }).result();
	assert.equal(step1.stopReason, "toolUse");
	assert.deepEqual(step1.content.map((b) => b.type), ["thinking", "text", "toolCall"]);
	assert.deepEqual(step1.content[1], { type: "text", text: "Verifique essa regra no caso abaixo." });
	const call = step1.content[2];
	assert.ok(call?.type === "toolCall" && call.name === "quiz");
	assert.equal(step1.usage.input, 1_000);
	assert.equal(step1.usage.cacheRead, 200);
	assert.equal(step1.usage.output, 100);
	assert.equal((step1.usage as { reasoning?: number }).reasoning, 40);
	assert.match(seenRecoveryPrompt, /mcp_learnharness_quiz/);

	const step2 = await streamFn(
		neon,
		normalizeContext({
			systemPrompt: "Teach.",
			tools,
			messages: [
				...baseMessages,
				step1,
				{ role: "toolResult", toolCallId: call.id, toolName: "quiz", content: [{ type: "text", text: "Infinite loop" }], isError: false, timestamp: 2 },
			],
		}),
		{ sessionId, reasoning: "high" },
	).result();

	assert.equal(spawns, 1, "must recover and continue on the SAME live ACP session");
	assert.equal(step2.stopReason, "stop");
	assert.deepEqual(step2.content, [{ type: "text", text: "Exatamente!" }]);
	assert.equal(step2.usage.cacheRead, 1_100);
});

test("Warm ACP recovery keeps legitimate prose-only [NO_TOOL] turns clean and sums usage", async () => {
	let promptsSeen = 0;
	const spawnFake: SpawnAntigravity = () => createFakeAcpChild({
		async onPrompt(_params, ctx) {
			promptsSeen++;
			if (ctx.promptIndex === 1) {
				ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Aqui está a explicação." } } } });
				return {
					stopReason: "end_turn",
					usage: { inputTokens: 1_000, cachedReadTokens: 0, cachedWriteTokens: 0, outputTokens: 80, thoughtTokens: 20, totalTokens: 1_080 },
				};
			}
			ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "[NO_TOOL]" } } } });
			return {
				stopReason: "end_turn",
				usage: { inputTokens: 100, cachedReadTokens: 900, cachedWriteTokens: 0, outputTokens: 10, thoughtTokens: 5, totalTokens: 1_010 },
			};
		},
	});

	const res = await createAntigravityStream(() => "/fake/agy", spawnFake)(
		neon,
		normalizeContext({ systemPrompt: "Teach.", tools, messages: [{ role: "user", content: "Explain.", timestamp: 1 }] }),
		{ sessionId: "chat_no_tool" },
	).result();

	assert.equal(promptsSeen, 2);
	assert.equal(res.stopReason, "stop");
	assert.deepEqual(res.content, [{ type: "text", text: "Aqui está a explicação." }]);
	assert.equal(res.usage.input, 1_100);
	assert.equal(res.usage.cacheRead, 900);
	assert.equal(res.usage.output, 90);
	assert.equal((res.usage as { reasoning?: number }).reasoning, 25);
	assert.equal(res.usage.totalTokens, 2_090);
});

test("Warm ACP recovery skips when only non-question tools exist or right after plan_init", async () => {
	// 1. Non-question tool only (lookup)
	let promptsNonQuestion = 0;
	const resNonQuestion = await createAntigravityStream(() => "/fake/agy", () => createFakeAcpChild({
		async onPrompt(_params, ctx) {
			promptsNonQuestion++;
			ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Done lookup." } } } });
			return { stopReason: "end_turn", usage: { inputTokens: 50, outputTokens: 10, totalTokens: 60 } };
		},
	}))(
		neon,
		normalizeContext({ systemPrompt: "Teach.", tools: [tools[0]!], messages: [{ role: "user", content: "Look up.", timestamp: 1 }] }),
	).result();
	assert.equal(resNonQuestion.stopReason, "stop");
	assert.equal(promptsNonQuestion, 1);

	// 2. Right after plan_init (live continuation + replay tail)
	const planTool = { name: "plan_init", description: "Init plan", parameters: { type: "object", properties: {} } };
	const toolsWithPlan = [...tools, planTool];
	let promptsLivePlan = 0;
	const streamLivePlan = createAntigravityStream(() => "/fake/agy", () => createFakeAcpChild({
		async onPrompt(_params, ctx) {
			promptsLivePlan++;
			assert.equal(await ctx.requestPermission("mcp_learnharness_plan_init"), "allow");
			const mcp = await ctx.connectMcp();
			try {
				await mcp.client.callTool({ name: "plan_init", arguments: {} });
				ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Confirma este plano?" } } } });
				return { stopReason: "end_turn", usage: { inputTokens: 100, outputTokens: 20, totalTokens: 120 } };
			} finally {
				await mcp.close();
			}
		},
	}));
	const sessionId = "chat_plan_init";
	const m0: Message[] = [{ role: "user", content: "Plan my lesson.", timestamp: 1 }];
	const p1 = await streamLivePlan(neon, normalizeContext({ systemPrompt: "Teach.", tools: toolsWithPlan, messages: m0 }), { sessionId }).result();
	const planCall = p1.content[0];
	assert.ok(planCall?.type === "toolCall" && planCall.name === "plan_init");
	const p2 = await streamLivePlan(
		neon,
		normalizeContext({
			systemPrompt: "Teach.",
			tools: toolsWithPlan,
			messages: [...m0, p1, { role: "toolResult", toolCallId: planCall.id, toolName: "plan_init", content: [{ type: "text", text: "Plan saved" }], isError: false, timestamp: 2 }],
		}),
		{ sessionId },
	).result();
	assert.equal(p2.stopReason, "stop");
	assert.equal(promptsLivePlan, 1);

	let promptsReplayPlan = 0;
	const pReplay = await createAntigravityStream(() => "/fake/agy", () => createFakeAcpChild({
		async onPrompt(_params, ctx) {
			promptsReplayPlan++;
			ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Confirma este plano?" } } } });
			return { stopReason: "end_turn", usage: { inputTokens: 100, outputTokens: 20, totalTokens: 120 } };
		},
	}))(
		neon,
		normalizeContext({
			systemPrompt: "Teach.",
			tools: toolsWithPlan,
			messages: [...m0, p1, { role: "toolResult", toolCallId: planCall.id, toolName: "plan_init", content: [{ type: "text", text: "Plan saved" }], isError: false, timestamp: 2 }],
		}),
	).result();
	assert.equal(pReplay.stopReason, "stop");
	assert.equal(promptsReplayPlan, 1);
});

test("Warm ACP recovery preserves Prompt 1 prose cleanly if Prompt 2 errors or exits unexpectedly", async () => {
	const rpcErrRes = await createAntigravityStream(() => "/fake/agy", () => createFakeAcpChild({
		async onPrompt(_params, ctx) {
			if (ctx.promptIndex === 1) {
				ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Explicação preservada (erro)." } } } });
				return { stopReason: "end_turn", usage: { inputTokens: 250, outputTokens: 30, totalTokens: 280 } };
			}
			throw new Error("transient failure during check");
		},
	}))(
		neon,
		normalizeContext({ systemPrompt: "Teach.", tools, messages: [{ role: "user", content: "Hi", timestamp: 1 }] }),
	).result();
	assert.equal(rpcErrRes.stopReason, "stop");
	assert.deepEqual(rpcErrRes.content, [{ type: "text", text: "Explicação preservada (erro)." }]);
	assert.equal(rpcErrRes.usage.totalTokens, 280);

	const crashRes = await createAntigravityStream(() => "/fake/agy", () => {
		let ref: ChildProcessWithoutNullStreams;
		ref = createFakeAcpChild({
			async onPrompt(_params, ctx) {
				if (ctx.promptIndex === 1) {
					ctx.send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "acp_sess_1", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Explicação preservada (crash)." } } } });
					return { stopReason: "end_turn", usage: { inputTokens: 300, outputTokens: 25, totalTokens: 325 } };
				}
				ref.kill();
			},
		});
		return ref;
	})(
		neon,
		normalizeContext({ systemPrompt: "Teach.", tools, messages: [{ role: "user", content: "Hi", timestamp: 1 }] }),
	).result();
	assert.equal(crashRes.stopReason, "stop");
	assert.deepEqual(crashRes.content, [{ type: "text", text: "Explicação preservada (crash)." }]);
	assert.equal(crashRes.usage.totalTokens, 325);
});
