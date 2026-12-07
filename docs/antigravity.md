# Models through Google Antigravity

LearnHarness can use Gemini 4 and Claude 5.5 models through an existing Google account sign-in in the Antigravity CLI (`agy`). The CLI owns your credentials, model access, and quota.

## Set up

1. [Install Antigravity CLI](https://antigravity.google/docs/getting-started) (`v1.5.16` or newer) on the machine running the LearnHarness server.
2. Run `agy` in a terminal and sign in with your Google account. Make sure `agy` is on `PATH` or installed in a standard location (`~/.local/bin` on macOS/Linux, `%LOCALAPPDATA%\agy\bin` on Windows).
3. Enable **Settings → Providers → External CLI → Google Antigravity**. This app-wide opt-in is **off by default**. Use **Check again** if you installed or updated the CLI after opening Settings.
4. Pick a Google Antigravity model (`Gemini 4 Hydrogen`, `Gemini 4 Carbon`, `Gemini 4 Neon`, `Claude Opus 5.5`, or `Claude Sonnet 5.5`) and thinking level in the model picker. Model availability depends on your Google account plan.

## Behavior and limitations

- The installation check verifies executable presence and `--version` against the minimum ACP version (`v1.5.16+`) only. It does not check authentication, model access, or quota. If a request fails, check your sign-in and quota in `agy`.
- Thinking levels map directly to the CLI's effort variants (`low`, `medium`, `high`, and `xhigh` for Gemini 4 Hydrogen and Neon).
- LearnHarness runs `agy acp --stdio --process-per-session` over JSON-RPC stdio and bridges declared LearnHarness tools through an ephemeral, Bearer-authenticated loopback HTTP MCP server (`127.0.0.1`).
- Thinking and response text stream incrementally in real time, images are forwarded natively in prompts and MCP tool results, and live ACP sessions stay warm across tool steps within a turn (up to 120 seconds idle before falling back cleanly to full transcript replay).
- Each ACP session runs in an empty temporary directory with filesystem and terminal capabilities disabled. Permission requests approve only declared `mcp_learnharness_*` tools and reject all other built-in or external tools.
- No Gemini API key or Google Cloud credential environment variables are passed to `agy`. Usage counts are retained without dollar estimates, and context windows are reported dynamically per session from ACP `usage_update` events rather than guessed statically.
