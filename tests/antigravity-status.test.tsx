import React, { act } from "react";
(globalThis as Record<string, unknown>).React = React;
import assert from "node:assert/strict";
import { afterEach, test } from "node:test";
import { createRoot, type Root } from "react-dom/client";
import { parseHTML } from "linkedom";
import { inspectAntigravityInstallation } from "../src/agent/antigravity/installation.ts";
import { antigravityInstallationResponse } from "../src/server/antigravity.ts";
import { AntigravitySettings, antigravityStatusLabel } from "../components/settings/antigravity-settings.tsx";
import { ANTIGRAVITY_MINIMUM_VERSION, type AntigravityStatus } from "../src/core/contracts/antigravity.ts";

const dom = parseHTML("<!doctype html><html><body></body></html>");
Object.assign(globalThis, {
	window: dom.window,
	document: dom.document,
	Element: dom.window.Element,
	HTMLElement: dom.window.HTMLElement,
	HTMLButtonElement: dom.window.HTMLButtonElement,
	CustomEvent: dom.window.CustomEvent,
	IS_REACT_ACT_ENVIRONMENT: true,
});

const originalFetch = globalThis.fetch;
let host: HTMLDivElement | undefined;
let root: Root | undefined;

afterEach(async () => {
	await act(async () => root?.unmount());
	host?.remove();
	host = undefined;
	root = undefined;
	globalThis.fetch = originalFetch;
});

test("inspectAntigravityInstallation validates minimum version 1.5.16 and hides missing or unparseable output", async () => {
	assert.deepEqual(await inspectAntigravityInstallation(() => null, async () => assert.fail("must not run")), {
		state: "not-found",
		version: null,
		minimumVersion: ANTIGRAVITY_MINIMUM_VERSION,
	});
	for (const output of ["1.5.25\n", "v1.5.25", "agy 1.5.25", "Antigravity CLI v1.5.25 (abc123)\n", "1.5.25.9"]) {
		assert.deepEqual(await inspectAntigravityInstallation(() => "/usr/local/bin/agy", async () => output), {
			state: "meets-minimum",
			version: "1.5.25",
			minimumVersion: ANTIGRAVITY_MINIMUM_VERSION,
		}, output);
	}
	assert.deepEqual(await inspectAntigravityInstallation(() => "/usr/local/bin/agy", async () => "1.5.16"), {
		state: "meets-minimum",
		version: "1.5.16",
		minimumVersion: ANTIGRAVITY_MINIMUM_VERSION,
	});
	assert.deepEqual(await inspectAntigravityInstallation(() => "/usr/local/bin/agy", async () => "1.5.15"), {
		state: "update-required",
		version: "1.5.15",
		minimumVersion: ANTIGRAVITY_MINIMUM_VERSION,
	});
	assert.deepEqual(await inspectAntigravityInstallation(() => "/usr/local/bin/agy", async () => "unexpected multiline\noutput"), {
		state: "version-unchecked",
		version: null,
		minimumVersion: ANTIGRAVITY_MINIMUM_VERSION,
	});
	assert.deepEqual(await inspectAntigravityInstallation(() => "/usr/local/bin/agy", async () => { throw new Error("boom"); }), {
		state: "version-unchecked",
		version: null,
		minimumVersion: ANTIGRAVITY_MINIMUM_VERSION,
	});
});

test("antigravityInstallationResponse enforces same-origin, custom header, and opt-in before probing", async () => {
	let probes = 0;
	const status: AntigravityStatus = { state: "meets-minimum", version: "1.5.25", minimumVersion: ANTIGRAVITY_MINIMUM_VERSION };
	const inspect = async () => { probes++; return status; };

	const missingHeader = await antigravityInstallationResponse(new Request("http://localhost:3000/api/antigravity"), inspect, () => true);
	assert.equal(missingHeader.status, 403);

	const crossSite = await antigravityInstallationResponse(
		new Request("http://localhost:3000/api/antigravity", {
			headers: { "x-learnharness-antigravity": "1", "sec-fetch-site": "cross-site" },
		}),
		inspect,
		() => true,
	);
	assert.equal(crossSite.status, 403);

	const disabled = await antigravityInstallationResponse(
		new Request("http://localhost:3000/api/antigravity", { headers: { "x-learnharness-antigravity": "1" } }),
		inspect,
		() => false,
	);
	assert.equal(disabled.status, 403);
	assert.equal(probes, 0);

	const ok = await antigravityInstallationResponse(
		new Request("http://localhost:3000/api/antigravity", { headers: { "x-learnharness-antigravity": "1" } }),
		inspect,
		() => true,
	);
	assert.equal(ok.status, 200);
	assert.deepEqual(await ok.json(), status);
	assert.equal(probes, 1);
});

test("AntigravitySettings never calls /api/models or /api/antigravity while disabled, then probes on opt-in and Check again", async () => {
	let enabled = false;
	const calls: string[] = [];
	globalThis.fetch = async (input, init) => {
		const url = String(input);
		const method = init?.method ?? "GET";
		calls.push(`${method} ${url}`);
		if (url === "/api/settings") return Response.json({ settings: { version: 1, antigravity: { enabled } } });
		if (url === "/api/settings/antigravity") {
			assert.equal(method, "PUT");
			const body = JSON.parse(String(init?.body)) as { enabled: boolean };
			enabled = body.enabled;
			return Response.json({ settings: { version: 1, antigravity: { enabled } } });
		}
		if (url === "/api/antigravity") {
			assert.equal(new Headers(init?.headers).get("x-learnharness-antigravity"), "1");
			return Response.json({ state: "meets-minimum", version: "1.5.25", minimumVersion: ANTIGRAVITY_MINIMUM_VERSION });
		}
		assert.fail(`unexpected fetch: ${method} ${url}`);
	};

	host = document.createElement("div");
	document.body.append(host);
	root = createRoot(host);
	await act(async () => root!.render(<AntigravitySettings />));

	assert.ok(!calls.some((call) => call.includes("/api/models")));
	assert.ok(!calls.some((call) => call.includes("/api/antigravity")));

	const toggle = host.querySelector<HTMLButtonElement>('[role="switch"]')!;
	assert.equal(toggle.getAttribute("aria-checked"), "false");

	await act(async () => toggle.click());
	assert.equal(toggle.getAttribute("aria-checked"), "true");
	assert.ok(calls.indexOf("PUT /api/settings/antigravity") < calls.indexOf("GET /api/antigravity"));
	assert.equal(host.querySelector('[role="status"]')?.textContent, "Version 1.5.25 · meets minimum");
	assert.match(host.textContent ?? "", new RegExp(`Requires v${ANTIGRAVITY_MINIMUM_VERSION.replaceAll(".", "\\.")}\\+`));

	const checkAgain = host.querySelector<HTMLButtonElement>('[data-testid="antigravity-check-again"]')!;
	await act(async () => checkAgain.click());
	assert.equal(calls.filter((call) => call === "GET /api/antigravity").length, 2);
});

for (const [value, text] of [
	[{ state: "not-found", version: null, minimumVersion: ANTIGRAVITY_MINIMUM_VERSION }, "Not found"],
	[{ state: "meets-minimum", version: "1.5.25", minimumVersion: ANTIGRAVITY_MINIMUM_VERSION }, "Version 1.5.25 · meets minimum"],
	[{ state: "update-required", version: "1.5.15", minimumVersion: ANTIGRAVITY_MINIMUM_VERSION }, "Version 1.5.15 · update required"],
	[{ state: "version-unchecked", version: null, minimumVersion: ANTIGRAVITY_MINIMUM_VERSION }, "CLI found · version could not be checked"],
	[null, "Could not check installation"],
] as const) {
	test(`antigravityStatusLabel: ${text}`, () => {
		assert.equal(antigravityStatusLabel(value), text);
	});
}
