# Gemini through Google Antigravity

LearnHarness can use Gemini 4 models through an existing Google account sign-in in the Antigravity CLI (`agy`). The CLI owns your credentials, model access, and quota.

## Set up

1. [Install Antigravity CLI](https://antigravity.google/docs/getting-started) on the machine running the LearnHarness server.
2. Run `agy` in a terminal and sign in with your Google account. Make sure `agy` is on `PATH` or installed in a standard location (`~/.local/bin` on macOS/Linux, `%LOCALAPPDATA%\agy\bin` on Windows).
3. Enable **Settings → Providers → External CLI → Google Antigravity**. This app-wide opt-in is **off by default**. Use **Check again** if you installed the CLI after opening Settings.
4. Pick a Google Antigravity model (`Gemini 4 Hydrogen`, `Gemini 4 Carbon`, or `Gemini 4 Neon`) and thinking level in the model picker. Model availability depends on your Google account plan.

## Behavior and limitations

- The installation check verifies executable presence and `--version` only. It does not check authentication, model access, or quota. If a request fails, check your sign-in and quota in `agy`.
- Thinking levels map directly to the CLI's effort variants (`low`, `medium`, `high`, and `xhigh` for Hydrogen and Neon).
- LearnHarness sends text prompts, relevant conversation history, and declared LearnHarness tools to `agy` over `stdin` in headless structured-output mode, and executes tool requests through LearnHarness's normal tool loop.
- Built-in CLI tools are denied via inline settings and each invocation runs in an empty temporary directory. The provider accepts text input only and displays each reply once the CLI returns its structured result.
- No Gemini API key or Google Cloud credential environment variables are passed to `agy`. Usage counts are retained without dollar estimates, and context windows remain unspecified rather than guessed.
