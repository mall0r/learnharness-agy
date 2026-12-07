import assert from "node:assert/strict";
import { test } from "node:test";
import { normalizeContext } from "@earendil-works/pi-ai/utils/transcript";

import {
	ANTIGRAVITY_MODELS,
	createAntigravityProvider,
	createAntigravityStream,
	toAntigravityCliModel,
} from "../src/agent/antigravity/provider.ts";
import { subscriptionLabel } from "../src/core/prices.ts";
import { isProviderKeyRefusal, providerKeyMissing, sanitizeUserSettings } from "../src/core/settings.ts";
import { toModelDto } from "../src/server/model-catalog.ts";
import { SETTINGS_SECTIONS } from "../src/server/settings-body.ts";

const provider = createAntigravityProvider();
const hydrogen = provider.getModels().find((m) => m.id === "gemini-4-hydrogen")!;
const carbon = provider.getModels().find((m) => m.id === "gemini-4-carbon")!;
const neon = provider.getModels().find((m) => m.id === "gemini-4-neon")!;
const tools = [
	{ name: "lookup", description: "Look up a fact", parameters: { type: "object", properties: { query: { type: "string" } } } },
	{ name: "quiz", description: "Ask a question", parameters: { type: "object", properties: { prompt: { type: "string" } } } },
];
const context = normalizeContext({
	systemPrompt: "Teach using the lookup tool.",
	tools,
	messages: [{ role: "user", content: "Look up a fact", timestamp: 1 }],
});

function response(
	text: string,
	toolCalls: Array<{ name: string; arguments: string }> = [],
	usage: Record<string, number> = { input_tokens: 10_415, output_tokens: 657, cache_read_tokens: 8_113, thinking_tokens: 616 },
) {
	return [
		JSON.stringify({ event: "init", init: { cwd: "/tmp/test" } }),
		JSON.stringify({
			event: "result",
			result: {
				status: "SUCCESS",
				structured_output: { text, tool_calls: toolCalls },
				usage,
			},
		}),
	].join("\r\n");
}

test("toAntigravityCliModel maps base Gemini 4 models and reasoning efforts accurately", () => {
	assert.equal(toAntigravityCliModel(hydrogen), "gemini-4-hydrogen-medium");
	assert.equal(toAntigravityCliModel(hydrogen, "low"), "gemini-4-hydrogen-low");
	assert.equal(toAntigravityCliModel(hydrogen, "xhigh"), "gemini-4-hydrogen-xhigh");
	assert.equal(toAntigravityCliModel(carbon, "high"), "gemini-4-carbon-high");
	assert.equal(toAntigravityCliModel(carbon, "xhigh"), "gemini-4-carbon-high");
	assert.equal(toAntigravityCliModel(neon, "xhigh"), "gemini-4-neon-xhigh");
	assert.equal(toAntigravityCliModel({ id: "gemini-4-neon-low" }, "high"), "gemini-4-neon-low");
});

test("Antigravity uses stdin, strips API/cloud auth env, maps effort slug, avoids double-counting thinking tokens, and supports multiple tool calls", async (t) => {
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
	const run = createAntigravityStream(() => "/fake/agy", async (file, args, options, input) => {
		assert.equal(file, "/fake/agy");
		assert.equal(args[args.indexOf("--model") + 1], "gemini-4-neon-xhigh");
		assert.ok(!args.join(" ").includes("Look up a fact"));
		assert.ok(JSON.parse(input).message.content.includes("Look up a fact"));
		const settings = JSON.parse(args[args.indexOf("--settings") + 1]!);
		assert.equal(settings.modelProvider, "");
		assert.ok(settings.permissions.deny.includes("download_url(*)"));
		assert.ok(args.includes("--disable-slash-commands"));
		for (const key of forbidden) {
			assert.equal(options.env?.[key], undefined, `${key} must not reach agy`);
		}
		return response("Checking two things.", [
			{ name: "lookup", arguments: '{"query":"tree"}' },
			{ name: "quiz", arguments: '{"prompt":"What is a tree?"}' },
		]);
	});
	const result = await (await run(neon, context, { reasoning: "xhigh" })).result();
	assert.equal(result.stopReason, "toolUse");
	assert.equal(result.content.length, 3);
	assert.deepEqual(result.content[0], { type: "text", text: "Checking two things." });
	const firstCall = result.content[1];
	const secondCall = result.content[2];
	assert.ok(firstCall?.type === "toolCall" && secondCall?.type === "toolCall");
	assert.equal(firstCall.name, "lookup");
	assert.deepEqual(firstCall.arguments, { query: "tree" });
	assert.equal(secondCall.name, "quiz");
	assert.deepEqual(secondCall.arguments, { prompt: "What is a tree?" });
	assert.notEqual(firstCall.id, secondCall.id);
	// input_tokens (10415) includes cache_read_tokens (8113) -> uncached input = 2302;
	// output_tokens (657) already includes thinking_tokens (616) -> total = 10415 + 657 = 11072 (not 11688).
	assert.equal(result.usage.input, 2_302);
	assert.equal(result.usage.cacheRead, 8_113);
	assert.equal(result.usage.output, 657);
	assert.equal(result.usage.totalTokens, 11_072);
	assert.equal((result.usage as { reasoning?: number }).reasoning, 616);
	assert.equal(result.usage.cost.total, 0);
	assert.equal(subscriptionLabel(`${neon.provider}:${neon.id}`), "Google Antigravity");
});

test("Antigravity handles uncached input smaller than cache_read_tokens without underflowing to zero", async () => {
	const run = createAntigravityStream(() => "/fake/agy", async () =>
		response("Done", [], { input_tokens: 278, output_tokens: 4, cache_read_tokens: 30_214, thinking_tokens: 0 }));
	const result = await (await run(hydrogen, context)).result();
	assert.equal(result.stopReason, "stop");
	assert.equal(result.usage.input, 278);
	assert.equal(result.usage.cacheRead, 30_214);
	assert.equal(result.usage.output, 4);
	assert.equal(result.usage.totalTokens, 30_496);
});

test("Antigravity rejects undeclared tools, invalid arguments, empty responses, image blocks, and incomplete results", async () => {
	for (const stdout of [
		response("", [{ name: "run_command", arguments: "{}" }]),
		response("", [{ name: "lookup", arguments: "[]" }]),
		response("   ", []),
		'{"event":"init"}',
		"",
	]) {
		const run = createAntigravityStream(() => "/fake/agy", async () => stdout);
		const result = await (await run(hydrogen, context)).result();
		assert.equal(result.stopReason, "error");
		assert.deepEqual(result.content, []);
	}

	const imageContext = normalizeContext({
		systemPrompt: "Teach.",
		tools,
		messages: [{ role: "user", content: [{ type: "image", mimeType: "image/png", data: "AA==" }], timestamp: 1 }],
	});
	const runImage = createAntigravityStream(() => "/fake/agy", async () => {
		assert.fail("must reject image before spawning CLI");
	});
	const imageResult = await (await runImage(hydrogen, imageContext)).result();
	assert.equal(imageResult.stopReason, "error");
	assert.match(imageResult.errorMessage ?? "", /text input/i);
});

test("Antigravity surfaces CLI result.error details and auth errors cleanly", async () => {
	const quotaRun = createAntigravityStream(() => "/fake/agy", async () =>
		JSON.stringify({ event: "result", result: { status: "ERROR", error: "model unavailable for your plan" } }));
	const quota = await (await quotaRun(carbon, context)).result();
	assert.equal(quota.stopReason, "error");
	assert.match(quota.errorMessage ?? "", /model unavailable for your plan/);

	const authRun = createAntigravityStream(() => "/fake/agy", async () =>
		JSON.stringify({ event: "result", result: { status: "ERROR", error: "Authentication required" } }));
	const auth = await (await authRun(carbon, context)).result();
	assert.equal(auth.stopReason, "error");
	assert.match(auth.errorMessage ?? "", /Sign in to your Google account/i);
});

test("Antigravity returns text, and a cancelled request does not launch the CLI", async () => {
	let launches = 0;
	const run = createAntigravityStream(() => "/fake/agy", async () => {
		launches++;
		return response("Answer");
	});
	const cancelled = await (await run(hydrogen, context, { signal: AbortSignal.abort() })).result();
	assert.equal(cancelled.stopReason, "aborted");
	assert.equal(launches, 0);
	const result = await (await run(hydrogen, context)).result();
	assert.equal(result.stopReason, "stop");
	assert.deepEqual(result.content, [{ type: "text", text: "Answer" }]);
});

test("Antigravity settings, refusals, and model DTO contracts match LearnHarness invariants", () => {
	assert.deepEqual(SETTINGS_SECTIONS.antigravity({ enabled: true }), { ok: true, settings: { enabled: true } });
	assert.equal(SETTINGS_SECTIONS.antigravity({ enabled: "yes" }).ok, false);
	assert.deepEqual(sanitizeUserSettings({ version: 1, antigravity: { enabled: true } })?.antigravity, { enabled: true });
	assert.deepEqual(sanitizeUserSettings({ version: 1, antigravity: { enabled: "yes" } })?.antigravity, {});
	const refusal = providerKeyMissing("antigravity", ["strong"]);
	assert.ok(isProviderKeyRefusal(refusal.error));
	assert.match(refusal.error, /Google Antigravity is unavailable/);
	for (const model of ANTIGRAVITY_MODELS) {
		const dto = toModelDto(model);
		assert.equal(dto.cost, null);
		assert.equal(dto.contextWindow, null);
		assert.equal(dto.maxTokens, null);
		assert.equal(dto.reasoning, true);
	}
});
