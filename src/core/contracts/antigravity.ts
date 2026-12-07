export const ANTIGRAVITY_PROVIDER = "antigravity";
export const ANTIGRAVITY_API = "antigravity-cli";
export const ANTIGRAVITY_LABEL = "Google Antigravity";

// ACP + HTTP MCP (--process-per-session) stability fixes landed by 1.5.16.
export const ANTIGRAVITY_MINIMUM_VERSION = "1.5.16";

/** Installation/version only. Never an authentication, quota, or billing verdict. */
export interface AntigravityStatus {
	state: "not-found" | "meets-minimum" | "update-required" | "version-unchecked";
	version: string | null;
	minimumVersion: string;
}
