import type { ImageContent, Message, TextContent, Tool } from "@earendil-works/pi-ai";
import { getCurrentSystemPrompt, getCurrentTools } from "@earendil-works/pi-ai/utils/transcript";

export type AntigravityPromptBlock =
	| { type: "text"; text: string }
	| { type: "image"; data: string; mimeType: string };

export type AntigravityInput = {
	systemPrompt: string;
	tools: Tool[];
	promptBlocks: AntigravityPromptBlock[];
};

type ReplayPart = string | ImageContent;

function toImageBlock(image: ImageContent): AntigravityPromptBlock {
	return { type: "image", data: image.data, mimeType: image.mimeType };
}

function getLabelledParts(label: string, content: string | (TextContent | ImageContent)[]): ReplayPart[] {
	if (typeof content === "string") return [`${label}\n${content}`];

	const text = content.flatMap((block) => (block.type === "text" ? [block.text] : [])).join("\n");
	const images = content.filter((block) => block.type === "image");

	return [text ? `${label}\n${text}` : label, ...images];
}

function getReplayParts(message: Message): ReplayPart[] {
	switch (message.role) {
		case "system":
			return [];

		case "user":
			return getLabelledParts("[user]", message.content);

		case "assistant":
			return message.content.flatMap((block) => {
				if (block.type === "text") return [`[assistant]\n${block.text}`];
				if (block.type === "toolCall") return [`[tool call ${block.name}] ${JSON.stringify(block.arguments)}`];
				return [];
			});

		case "toolResult": {
			const label = message.isError ? `[tool result ${message.toolName} error]` : `[tool result ${message.toolName}]`;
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

function toUserPromptBlocks(conversation: Message[]): AntigravityPromptBlock[] {
	const [first] = conversation;
	if (conversation.length === 1 && first?.role === "user") return toUnlabelledBlocks(first.content);

	return toPromptBlocks(conversation.flatMap(getReplayParts));
}

export function buildSystemPromptAppend(systemPrompt: string, tools: readonly Tool[]): string {
	const policy = tools.length > 0
		? [
			"[LearnHarness Runtime Tool Policy]",
			`You are operating inside LearnHarness. Only use the LearnHarness MCP tools registered in this session (${tools.map((tool) => `mcp_learnharness_${tool.name}`).join(", ")}).`,
			"Do not call built-in IDE, filesystem, shell, terminal, search, web, or browser tools—they are disabled and will be denied.",
		].join("\n")
		: [
			"[LearnHarness Runtime Tool Policy]",
			"You are operating inside LearnHarness. No tools are available for this request. Respond directly in text without calling any built-in tools.",
		].join("\n");

	const trimmed = systemPrompt.trim();
	return trimmed ? `${trimmed}\n\n${policy}` : policy;
}

export function toAntigravityInput(messages: Message[]): AntigravityInput {
	const conversation = messages.filter((message) => message.role !== "system");

	return {
		systemPrompt: getCurrentSystemPrompt(messages),
		tools: getCurrentTools(messages),
		promptBlocks: toUserPromptBlocks(conversation),
	};
}
