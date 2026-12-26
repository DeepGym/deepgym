### Fixed

- `deepgym build` works when your home folder, or the folder of its records, is a link. The build named its own files to the agent by the link, and the agent's sandbox has them at their real path alone, so the agent found no `deepgym` command. Up to 0.8.18 that was so on macOS, and on Linux with Codex. The certificate file that you name in `NODE_EXTRA_CA_CERTS` or `SSL_CERT_FILE` reaches the commands of Claude Code by its real path too.
