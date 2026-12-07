export const ANTIGRAVITY_PROVIDER = "antigravity";
export const ANTIGRAVITY_LABEL = "Google Antigravity";

/** Installation/version only. Never an authentication, quota, or billing verdict. */
export interface AntigravityStatus {
	state: "not-found" | "available" | "version-unchecked";
	version: string | null;
}
