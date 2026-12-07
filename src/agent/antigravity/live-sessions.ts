export type LiveAntigravitySession = {
	readonly owner: symbol;
	readonly sessionId: string | undefined;
	toolCallIds: string[];
	kill(): void;
};

// Tools usually return within seconds, while learner-facing question tools pause
// until the learner answers. agy acp cancels a held MCP tools/call around 180s
// ("context deadline exceeded"), so retire parked sessions at 120s and let a
// later answer start a fresh ACP session with full transcript replay.
export const ANTIGRAVITY_LIVE_IDLE_TIMEOUT_MS = 2 * 60_000;

/** Test seam (mirrors claude-code liveProcessIdleTimeoutMs). */
export const antigravityLiveIdleTimeoutMs = { current: ANTIGRAVITY_LIVE_IDLE_TIMEOUT_MS };

const liveSessions = new Map<LiveAntigravitySession, NodeJS.Timeout>();

export function addLiveSession(session: LiveAntigravitySession): void {
	removeLiveSession(session);
	const timer = setTimeout(() => {
		removeLiveSession(session);
		session.kill();
	}, antigravityLiveIdleTimeoutMs.current);

	timer.unref();
	liveSessions.set(session, timer);
}

function hasSameIds(ids: string[], otherIds: string[]): boolean {
	return ids.length === otherIds.length && new Set(otherIds).size === otherIds.length && ids.every((id) => otherIds.includes(id));
}

export function getLiveSession(toolCallIds: string[], owner: symbol, sessionId: string | undefined): LiveAntigravitySession | null {
	if (!sessionId || toolCallIds.length === 0) return null;

	for (const session of liveSessions.keys()) {
		if (session.owner === owner && session.sessionId === sessionId && hasSameIds(session.toolCallIds, toolCallIds)) return session;
	}

	return null;
}

export function removeLiveSession(session: LiveAntigravitySession): void {
	clearTimeout(liveSessions.get(session));
	liveSessions.delete(session);
}
