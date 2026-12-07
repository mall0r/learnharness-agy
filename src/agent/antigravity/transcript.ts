import type { ImageContent, Message, TextContent, Tool } from "@earendil-works/pi-ai";
import { getCurrentSystemPrompt, getCurrentTools } from "@earendil-works/pi-ai/utils/transcript";
import { QUESTION_TOOLS } from "../../core/pending.ts";
import { ANTIGRAVITY_MCP_TOOL_PREFIX } from "./mcp-bridge.ts";

export type AntigravityPromptBlock =
	| { type: "text"; text: string }
	| { type: "image"; data: string; mimeType: string };

export type AntigravityInput = {
	systemPrompt: string;
	tools: Tool[];
	promptBlocks: AntigravityPromptBlock[];
};

type ReplayPart = string | ImageContent;

export function isInteractiveQuestionTool(name: string): boolean {
	return (QUESTION_TOOLS as readonly string[]).includes(name)
		|| name === "problem"
		|| name === "coding_question"
		|| name.endsWith("_question");
}

function formatToolLabel(name: string, declaredTools: ReadonlySet<string>): string {
	return declaredTools.has(name) ? `${ANTIGRAVITY_MCP_TOOL_PREFIX}${name}` : name;
}

function toImageBlock(image: ImageContent): AntigravityPromptBlock {
	return { type: "image", data: image.data, mimeType: image.mimeType };
}

function getLabelledParts(label: string, content: string | (TextContent | ImageContent)[]): ReplayPart[] {
	if (typeof content === "string") return [`${label}\n${content}`];

	const text = content.flatMap((block) => (block.type === "text" ? [block.text] : [])).join("\n");
	const images = content.filter((block) => block.type === "image");

	return [text ? `${label}\n${text}` : label, ...images];
}

function getReplayParts(message: Message, declaredTools: ReadonlySet<string>): ReplayPart[] {
	switch (message.role) {
		case "system":
			return [];

		case "user":
			return getLabelledParts("[user]", message.content);

		case "assistant":
			return message.content.flatMap((block) => {
				if (block.type === "text") return [`[assistant]\n${block.text}`];
				if (block.type === "toolCall") {
					return [`[tool call ${formatToolLabel(block.name, declaredTools)}] ${JSON.stringify(block.arguments)}`];
				}
				return [];
			});

		case "toolResult": {
			const toolLabel = formatToolLabel(message.toolName, declaredTools);
			const label = message.isError ? `[tool result ${toolLabel} error]` : `[tool result ${toolLabel}]`;
			return getLabelledParts(label, message.content);
		}
	}
}

function toPromptBlocks(parts: ReplayPart[]): AntigravityPromptBlock[] {
	const blocks: AntigravityPromptBlock[] = [];
	let pendingText: string[] = [];

	const flushText = () => {
		if (pendingText.length > 0) blocks.push({ type: "text", text: pendingText.join("\n\n") });
		pendingText = [];
	};

	for (const part of parts) {
		if (typeof part === "string") {
			pendingText.push(part);
		} else {
			flushText();
			blocks.push(toImageBlock(part));
		}
	}

	flushText();

	return blocks.length > 0 ? blocks : [{ type: "text", text: "" }];
}

function toUnlabelledBlocks(content: string | (TextContent | ImageContent)[]): AntigravityPromptBlock[] {
	if (typeof content === "string") return [{ type: "text", text: content }];

	const blocks = content.map((block) => (block.type === "text" ? { type: "text" as const, text: block.text } : toImageBlock(block)));
	return blocks.length > 0 ? blocks : [{ type: "text", text: "" }];
}

function toUserPromptBlocks(conversation: Message[], declaredTools: ReadonlySet<string>): AntigravityPromptBlock[] {
	const [first] = conversation;
	if (conversation.length === 1 && first?.role === "user") return toUnlabelledBlocks(first.content);

	const parts = conversation.flatMap((message) => getReplayParts(message, declaredTools));
	if (declaredTools.size > 0) {
		parts.push("[Continue from the latest message above. Respond to the learner and invoke any required mcp_learnharness_* tool in this turn.]");
	}
	return toPromptBlocks(parts);
}

export function buildSystemPromptAppend(systemPrompt: string, tools: readonly Tool[]): string {
	let policy: string;
	if (tools.length > 0) {
		const mappings = tools
			.slice(0, 4)
			.map((tool) => `\`${tool.name}\` -> \`${ANTIGRAVITY_MCP_TOOL_PREFIX}${tool.name}\``)
			.join(", ");
		const lines = [
			"[LearnHarness Runtime Tool Policy]",
			`You are operating inside LearnHarness. Only use the LearnHarness MCP tools registered in this session (${tools.map((tool) => `${ANTIGRAVITY_MCP_TOOL_PREFIX}${tool.name}`).join(", ")}).`,
			`Tool names referenced in the instructions above correspond to the \`${ANTIGRAVITY_MCP_TOOL_PREFIX}\` tools registered in this session (for example, ${mappings}).`,
		];
		if (tools.some((tool) => isInteractiveQuestionTool(tool.name))) {
			lines.push(
				`Important: writing prose that invites the learner to answer, predict, check, or solve an exercise does NOT display a question card. Whenever you intend to pose a question or exercise, you MUST invoke the corresponding \`${ANTIGRAVITY_MCP_TOOL_PREFIX}*\` question tool in the same turn before finishing your response.`,
			);
		}
		lines.push("Do not call built-in IDE, filesystem, shell, terminal, search, web, or browser tools—they are disabled and will be denied.");
		policy = lines.join("\n");
	} else {
		policy = [
			"[LearnHarness Runtime Tool Policy]",
			"You are operating inside LearnHarness. No tools are available for this request. Respond directly in text without calling any built-in tools.",
		].join("\n");
	}

	const trimmed = systemPrompt.trim();
	return trimmed ? `${trimmed}\n\n${policy}` : policy;
}

export function buildMissingQuestionRecoveryPrompt(tools: Iterable<string>): string {
	const mcpNames = [...tools]
		.filter(isInteractiveQuestionTool)
		.map((name) => `${ANTIGRAVITY_MCP_TOOL_PREFIX}${name}`);
	return `You ended your previous message with text only and did not invoke any LearnHarness question tool. If you intended to pose a question, prediction, check, or exercise to the learner right now (especially if your text referred to a question, code snippet, or prompt below), call the appropriate tool immediately (${mcpNames.join(", ")}) without repeating your previous explanation. If this turn is intentionally prose-only with no question needed right now, reply with exactly [NO_TOOL].`;
}

export function toAntigravityInput(messages: Message[]): AntigravityInput {
	const conversation = messages.filter((message) => message.role !== "system");
	const tools = getCurrentTools(messages);
	const declaredTools = new Set(tools.map((tool) => tool.name));

	return {
		systemPrompt: getCurrentSystemPrompt(messages),
		tools,
		promptBlocks: toUserPromptBlocks(conversation, declaredTools),
	};
}
