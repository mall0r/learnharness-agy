import assert from "node:assert/strict";
import { test } from "node:test";
import { resolveAntigravityBinary } from "../src/agent/antigravity/binary.ts";

test("POSIX binary discovery checks PATH first, then ~/.local/bin, ~/.gemini/antigravity/bin, Homebrew, and Nix paths", () => {
	const found = resolveAntigravityBinary({
		env: { PATH: "/custom/bin", USER: "alice" },
		platform: "darwin",
		homeDir: "/Users/alice",
		cwd: "/work",
		isExecutable: (candidate) => candidate === "/custom/bin/agy",
	});
	assert.equal(found, "/custom/bin/agy");

	const checked: string[] = [];
	const fallback = resolveAntigravityBinary({
		env: { PATH: "/usr/bin:/bin", USER: "alice" },
		platform: "darwin",
		homeDir: "/Users/alice",
		cwd: "/work",
		isExecutable: (candidate) => {
			checked.push(candidate);
			return candidate === "/opt/homebrew/bin/agy";
		},
	});
	assert.equal(fallback, "/opt/homebrew/bin/agy");
	assert.deepEqual(checked, [
		"/usr/bin/agy",
		"/bin/agy",
		"/Users/alice/.local/bin/agy",
		"/Users/alice/.gemini/antigravity/bin/agy",
		"/opt/homebrew/bin/agy",
	]);

	const nix = resolveAntigravityBinary({
		env: { PATH: "", USER: "alice" },
		platform: "linux",
		homeDir: "/home/alice",
		cwd: "/work",
		isExecutable: (candidate) => candidate === "/etc/profiles/per-user/alice/bin/agy",
	});
	assert.equal(nix, "/etc/profiles/per-user/alice/bin/agy");
});

test("Windows binary discovery checks official LOCALAPPDATA\\agy\\bin and rejects missing executables", () => {
	const expected = "C:\\Users\\alice\\AppData\\Local\\agy\\bin\\agy.exe";
	const found = resolveAntigravityBinary({
		env: { PATH: "C:\\Windows\\System32", LOCALAPPDATA: "C:\\Users\\alice\\AppData\\Local" },
		platform: "win32",
		homeDir: "C:\\Users\\alice",
		cwd: "C:\\work",
		isExecutable: (candidate) => candidate === expected,
	});
	assert.equal(found, expected);

	const missing = resolveAntigravityBinary({
		env: { PATH: "" },
		platform: "win32",
		homeDir: "C:\\Users\\alice",
		cwd: "C:\\work",
		isExecutable: () => false,
	});
	assert.equal(missing, null);
});
