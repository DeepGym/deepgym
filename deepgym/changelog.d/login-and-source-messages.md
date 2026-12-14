### Fixed

- When your Claude Code settings set an `apiKeyHelper`, the error now names only the fix that works: set `ANTHROPIC_API_KEY`. It also named `CLAUDE_CODE_OAUTH_TOKEN`, which did not help while the helper is set.
- The error for a local source with a name in its path that ends in whitespace or U+FEFF is shorter: it says what to do.
