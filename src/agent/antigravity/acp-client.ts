import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { createInterface, type Interface } from "node:readline";

import type { AntigravityMcpServerConfig } from "./mcp-bridge.ts";
import type { AntigravityPromptBlock } from "./transcript.ts";

export type AcpUsage = {
	inputTokens?: unknown;
	outputTokens?: unknown;
	cachedReadTokens?: unknown;
	cachedWriteTokens?: unknown;
	thoughtTokens?: unknown;
	totalTokens?: unknown;
};

export type AcpPromptResult = {
	stopReason?: unknown;
	usage?: AcpUsage;
};

export type AcpSessionNewResult = {
	sessionId?: unknown;
};

export class AcpRpcError extends Error {
	readonly code: number | undefined;
	readonly data: unknown;

	constructor(method: string, message: string, code?: number, data?: unknown) {
		super(message || `ACP ${method} failed`);
		this.name = "AcpRpcError";
		this.code = code;
		this.data = data;
	}
}

export type AcpClientHandlers = {
	allowToolPermission(toolName: string): boolean;
	onThoughtChunk(text: string): void;
	onMessageChunk(text: string): void;
	onUsageUpdate(update: { used?: number; size?: number }): void;
	onProtocolError(message: string): void;
	onClose(code: number | null, stderr: string): void;
	onProcessError(error: Error): void;
};

type PendingRpc = {
	method: string;
	resolve: (result: unknown) => void;
	reject: (error: Error) => void;
};

type JsonRpcMessage = {
	jsonrpc?: unknown;
	id?: number | string;
	method?: unknown;
	params?: Record<string, unknown>;
	result?: unknown;
	error?: { code?: unknown; message?: unknown; data?: unknown };
};

type PermissionOption = {
	optionId?: unknown;
	kind?: unknown;
};

const MAX_STDERR_BYTES = 65_536;

function positiveSafeInt(value: unknown): number | undefined {
	return typeof value === "number" && Number.isSafeInteger(value) && value > 0 ? value : undefined;
}

export class AcpClient {
	private nextId = 1;
	private readonly pending = new Map<number | string, PendingRpc>();
	private readonly rl: Interface;
	private stderr = "";
	private closed = false;
	private stopping = false;
	private killTimer: NodeJS.Timeout | undefined;

	constructor(
		private readonly child: ChildProcessWithoutNullStreams,
		private readonly handlers: AcpClientHandlers,
	) {
		this.child.stderr.setEncoding("utf8");
		this.child.stderr.on("data", (chunk: string) => {
			this.stderr = (this.stderr + chunk).slice(-MAX_STDERR_BYTES);
		});
		this.child.stdin.on("error", () => {
			/* Process close/error handlers surface transport failures cleanly. */
		});
		this.child.once("error", (error) => {
			this.rejectAllPending(error);
			this.handlers.onProcessError(error);
		});
		this.child.once("close", (code: number | null) => {
			if (this.closed) return;
			this.closed = true;
			clearTimeout(this.killTimer);
			this.rl.close();
			this.rejectAllPending(new Error(`Antigravity CLI exited with code ${code}`));
			this.handlers.onClose(code, this.stderr);
		});

		this.rl = createInterface({ input: this.child.stdout });
		this.rl.on("line", (line) => {
			if (this.stopping || this.closed || !line.trim()) return;
			let message: JsonRpcMessage;
			try {
				message = JSON.parse(line) as JsonRpcMessage;
			} catch {
				this.handlers.onProtocolError("Antigravity CLI emitted malformed ACP output");
				return;
			}
			if (!message || typeof message !== "object") {
				this.handlers.onProtocolError("Antigravity CLI emitted an invalid ACP frame");
				return;
			}
			this.handleMessage(message);
		});
	}

	async initialize(): Promise<void> {
		await this.call("initialize", {
			protocolVersion: 1,
			clientCapabilities: { fs: { readTextFile: false, writeTextFile: false }, terminal: false },
			clientInfo: { name: "learnharness", version: "1.0.0" },
		});
	}

	async createSession(input: {
		cwd: string;
		mcpServers: AntigravityMcpServerConfig[];
		systemPromptAppend: string;
	}): Promise<string> {
		const result = await this.call("session/new", {
			cwd: input.cwd,
			mcpServers: input.mcpServers,
			_meta: {
				antigravity: {
					systemPrompt: { append: input.systemPromptAppend },
				},
			},
		}) as AcpSessionNewResult | null;

		if (!result || typeof result.sessionId !== "string" || !result.sessionId.trim()) {
			throw new Error("Antigravity CLI did not return a valid ACP session ID.");
		}
		return result.sessionId;
	}

	async setModel(sessionId: string, modelId: string): Promise<void> {
		await this.call("session/set_model", { sessionId, modelId });
	}

	async prompt(sessionId: string, prompt: AntigravityPromptBlock[]): Promise<AcpPromptResult> {
		const result = await this.call("session/prompt", { sessionId, prompt });
		return (result && typeof result === "object" ? result : {}) as AcpPromptResult;
	}

	cancel(sessionId: string): void {
		if (this.stopping || this.closed) return;
		this.send({ jsonrpc: "2.0", method: "session/cancel", params: { sessionId } });
	}

	getStderr(): string {
		return this.stderr;
	}

	close(): void {
		if (this.stopping || this.closed) return;
		this.stopping = true;
		this.rl.close();
		this.rejectAllPending(new Error("Antigravity ACP client closed"));
		try { this.child.stdin.end(); } catch { /* ignore */ }
		this.child.kill();
		this.killTimer = setTimeout(() => {
			if (!this.closed) this.child.kill("SIGKILL");
		}, 1_000);
		this.killTimer.unref();
	}

	private call(method: string, params: Record<string, unknown>): Promise<unknown> {
		if (this.stopping || this.closed) {
			return Promise.reject(new Error(`Antigravity ACP client is closed before ${method}`));
		}
		const id = this.nextId++;
		return new Promise((resolve, reject) => {
			this.pending.set(id, { method, resolve, reject });
			this.send({ jsonrpc: "2.0", id, method, params });
		});
	}

	private send(payload: Record<string, unknown>): void {
		if (this.closed) return;
		try {
			this.child.stdin.write(`${JSON.stringify(payload)}\n`);
		} catch {
			/* Close handler covers broken pipes. */
		}
	}

	private rejectAllPending(error: Error): void {
		for (const entry of this.pending.values()) entry.reject(error);
		this.pending.clear();
	}

	private handleMessage(message: JsonRpcMessage): void {
		// Response to a client RPC request
		if (message.id !== undefined && message.method === undefined) {
			const entry = this.pending.get(message.id);
			if (!entry) return;
			this.pending.delete(message.id);
			if (message.error && typeof message.error === "object") {
				const code = typeof message.error.code === "number" ? message.error.code : undefined;
				const text = typeof message.error.message === "string" ? message.error.message : "";
				entry.reject(new AcpRpcError(entry.method, text, code, message.error.data));
			} else {
				entry.resolve(message.result);
			}
			return;
		}

		// Server-initiated request requiring a response
		if (message.id !== undefined && typeof message.method === "string") {
			if (message.method === "session/request_permission") {
				this.handlePermissionRequest(message.id, message.params ?? {});
				return;
			}
			this.send({
				jsonrpc: "2.0",
				id: message.id,
				error: { code: -32601, message: `Unsupported client method: ${message.method}` },
			});
			return;
		}

		// Server notification
		if (message.method === "session/update") {
			this.handleSessionUpdate(message.params ?? {});
		}
	}

	private handlePermissionRequest(id: number | string, params: Record<string, unknown>): void {
		const toolCall = params.toolCall && typeof params.toolCall === "object"
			? params.toolCall as Record<string, unknown>
			: undefined;
		const toolName = typeof toolCall?.name === "string" ? toolCall.name : "";
		const allow = this.handlers.allowToolPermission(toolName);
		const options = Array.isArray(params.options) ? params.options as PermissionOption[] : [];

		const preferredKind = allow ? "allow_once" : "reject_once";
		const fallbackPrefix = allow ? "allow" : "reject";
		const chosen = options.find((opt) => opt?.kind === preferredKind && typeof opt.optionId === "string")
			?? options.find((opt) => typeof opt?.kind === "string" && opt.kind.startsWith(fallbackPrefix) && typeof opt.optionId === "string");

		this.send({
			jsonrpc: "2.0",
			id,
			result: {
				outcome: chosen && typeof chosen.optionId === "string"
					? { outcome: "selected", optionId: chosen.optionId }
					: { outcome: "cancelled" },
			},
		});
	}

	private handleSessionUpdate(params: Record<string, unknown>): void {
		const update = params.update && typeof params.update === "object"
			? params.update as Record<string, unknown>
			: undefined;
		if (!update) return;

		switch (update.sessionUpdate) {
			case "agent_thought_chunk": {
				const content = update.content && typeof update.content === "object"
					? update.content as Record<string, unknown>
					: undefined;
				if (typeof content?.text === "string" && content.text.length > 0) {
					this.handlers.onThoughtChunk(content.text);
				}
				return;
			}

			case "agent_message_chunk": {
				const content = update.content && typeof update.content === "object"
					? update.content as Record<string, unknown>
					: undefined;
				if (typeof content?.text === "string" && content.text.length > 0) {
					this.handlers.onMessageChunk(content.text);
				}
				return;
			}

			case "usage_update": {
				const size = positiveSafeInt(update.size);
				const used = positiveSafeInt(update.used);
				if (size !== undefined || used !== undefined) {
					this.handlers.onUsageUpdate({ used, size });
				}
				return;
			}
		}
	}
}
