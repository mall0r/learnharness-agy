import { randomBytes, randomUUID, timingSafeEqual } from "node:crypto";
import * as http from "node:http";
import type { AddressInfo } from "node:net";

import type { ImageContent, JsonObject, TextContent, Tool, ToolResultMessage } from "@earendil-works/pi-ai";
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import {
	CallToolRequestSchema,
	ErrorCode,
	ListToolsRequestSchema,
	McpError,
	type CallToolResult,
	type Tool as McpTool,
} from "@modelcontextprotocol/sdk/types.js";

export const ANTIGRAVITY_BRIDGE_SERVER_NAME = "learnharness";
export const ANTIGRAVITY_MCP_TOOL_PREFIX = `mcp_${ANTIGRAVITY_BRIDGE_SERVER_NAME}_`;

const LOOPBACK_HOST = "127.0.0.1";
const TOKEN_BYTES = 32;

export type AntigravityPendingToolCall = {
	id: string;
	name: string;
	arguments: JsonObject;
};

export type AntigravityMcpServerConfig = {
	name: string;
	type: "http";
	url: string;
	headers: Array<{ name: string; value: string }>;
};

type BridgeCallbacks = {
	onCall?(call: AntigravityPendingToolCall): void;
	onError?(error: Error): void;
	onCancel?(call: AntigravityPendingToolCall): void;
};

export type AntigravityToolBridge = {
	readonly mcpServer: AntigravityMcpServerConfig;
	takeUnclaimedCalls(): AntigravityPendingToolCall[];
	resolveToolCall(call: AntigravityPendingToolCall, result: ToolResultMessage): void;
	close(): Promise<void>;
};

export function antigravityToolNameFromMcp(name: string): string | null {
	return name.startsWith(ANTIGRAVITY_MCP_TOOL_PREFIX) ? name.slice(ANTIGRAVITY_MCP_TOOL_PREFIX.length) : null;
}

function toMcpContent(block: TextContent | ImageContent): CallToolResult["content"][number] {
	switch (block.type) {
		case "text":
			return { type: "text", text: block.text };

		case "image":
			return { type: "image", data: block.data, mimeType: block.mimeType };
	}
}

function toCallToolResult(result: ToolResultMessage): CallToolResult {
	return { content: result.content.map(toMcpContent), isError: result.isError };
}

function toMcpTool(tool: Tool): McpTool {
	return { name: tool.name, description: tool.description, inputSchema: tool.parameters as McpTool["inputSchema"] };
}

function parseArguments(raw: unknown): JsonObject | null {
	if (raw === undefined) return {};
	if (raw !== null && typeof raw === "object" && !Array.isArray(raw)) return raw as JsonObject;
	return null;
}

class ToolCallQueue {
	private readonly results = new Map<AntigravityPendingToolCall, (result: CallToolResult) => void>();
	private readonly unclaimed: AntigravityPendingToolCall[] = [];

	add(call: AntigravityPendingToolCall, signal: AbortSignal, onCancel?: (call: AntigravityPendingToolCall) => void): Promise<CallToolResult> {
		this.unclaimed.push(call);
		return new Promise<CallToolResult>((resolve) => {
			const cancel = () => {
				const settle = this.results.get(call);
				if (!settle) return;
				this.dropUnclaimed(call);
				settle({ content: [{ type: "text", text: "MCP request cancelled" }], isError: true });
				onCancel?.(call);
			};
			this.results.set(call, (result) => {
				this.results.delete(call);
				this.dropUnclaimed(call);
				signal.removeEventListener("abort", cancel);
				resolve(result);
			});
			signal.addEventListener("abort", cancel, { once: true });
			if (signal.aborted) cancel();
		});
	}

	takeUnclaimed(): AntigravityPendingToolCall[] {
		if (this.unclaimed.length === 0) return [];
		return this.unclaimed.splice(0, this.unclaimed.length);
	}

	resolve(call: AntigravityPendingToolCall, result: ToolResultMessage): void {
		this.results.get(call)?.(toCallToolResult(result));
	}

	clear(): void {
		this.unclaimed.length = 0;
		for (const settle of [...this.results.values()]) {
			settle({ content: [{ type: "text", text: "MCP bridge closed" }], isError: true });
		}
		this.results.clear();
	}

	private dropUnclaimed(call: AntigravityPendingToolCall): void {
		const index = this.unclaimed.indexOf(call);
		if (index >= 0) this.unclaimed.splice(index, 1);
	}
}

// Low-level Server on purpose: McpServer.registerTool only accepts Zod schemas,
// whereas Pi tools carry raw JSON Schema that must reach agy unchanged.
function createMcpServer(tools: Tool[], queue: ToolCallQueue, callbacks?: BridgeCallbacks): Server {
	const allowed = new Set(tools.map((tool) => tool.name));
	const server = new Server({ name: ANTIGRAVITY_BRIDGE_SERVER_NAME, version: "1.0.0" }, { capabilities: { tools: {} } });

	server.setRequestHandler(ListToolsRequestSchema, () => ({ tools: tools.map(toMcpTool) }));

	server.setRequestHandler(CallToolRequestSchema, (request, extra) => {
		if (!allowed.has(request.params.name)) {
			const error = new McpError(ErrorCode.InvalidParams, "Antigravity CLI requested an undeclared harness tool");
			callbacks?.onError?.(error);
			throw error;
		}
		const args = parseArguments(request.params.arguments);
		if (!args) {
			const error = new McpError(ErrorCode.InvalidParams, "Antigravity CLI passed non-object arguments to a harness tool");
			callbacks?.onError?.(error);
			throw error;
		}
		const call: AntigravityPendingToolCall = {
			id: `call_${randomUUID().replace(/-/g, "").slice(0, 16)}`,
			name: request.params.name,
			arguments: args,
		};
		const result = queue.add(call, extra.signal, callbacks?.onCancel);
		callbacks?.onCall?.(call);
		return result;
	});

	return server;
}

function isAuthorized(header: string | undefined, expected: Buffer): boolean {
	if (header === undefined) return false;
	const actual = Buffer.from(header);
	return actual.length === expected.length && timingSafeEqual(actual, expected);
}

function createHttpServer(transport: StreamableHTTPServerTransport, authorization: string): http.Server {
	const expected = Buffer.from(authorization);

	return http.createServer((req, res) => {
		if (!isAuthorized(req.headers.authorization, expected)) {
			res.writeHead(401).end();
			return;
		}

		transport.handleRequest(req, res).catch((error: unknown) => {
			console.error("antigravity tool bridge request failed", error);
			if (!res.headersSent) res.writeHead(500);
			res.end();
		});
	});
}

function listen(server: http.Server): Promise<AddressInfo> {
	return new Promise((resolve, reject) => {
		server.once("error", reject);
		server.listen(0, LOOPBACK_HOST, () => resolve(server.address() as AddressInfo));
	});
}

function closeHttpServer(server: http.Server): Promise<void> {
	server.closeAllConnections();
	return new Promise((resolve, reject) => {
		server.close((error) => {
			if (error) reject(error);
			else resolve();
		});
	});
}

export async function createAntigravityToolBridge(tools: Tool[], callbacks?: BridgeCallbacks): Promise<AntigravityToolBridge> {
	const authorization = `Bearer ${randomBytes(TOKEN_BYTES).toString("hex")}`;
	const queue = new ToolCallQueue();
	const mcpServer = createMcpServer(tools, queue, callbacks);
	const transport = new StreamableHTTPServerTransport({ sessionIdGenerator: () => randomUUID() });
	await mcpServer.connect(transport);

	const httpServer = createHttpServer(transport, authorization);
	let port: number;
	try {
		({ port } = await listen(httpServer));
	} catch (error) {
		await mcpServer.close();
		throw error;
	}

	let closed = false;
	return {
		mcpServer: {
			name: ANTIGRAVITY_BRIDGE_SERVER_NAME,
			type: "http",
			url: `http://${LOOPBACK_HOST}:${port}/mcp`,
			headers: [{ name: "Authorization", value: authorization }],
		},
		takeUnclaimedCalls: () => queue.takeUnclaimed(),
		resolveToolCall: (call, result) => queue.resolve(call, result),
		close: async () => {
			if (closed) return;
			closed = true;
			queue.clear();
			await mcpServer.close().catch(() => {});
			await closeHttpServer(httpServer).catch(() => {});
		},
	};
}
