### Fixed

- **More secrets are hidden in traces, exports and reports.** DeepGym finds a password or a key by the name in front of it. It could miss that name behind other words on the same line, as in `Setup failed: DB_PASSWORD = "..."` or `INFO:root:api_key: ...`, and in the lines that `grep -n` prints from an `.npmrc` or a `redis.conf`. It could also miss a key inside an address that is itself the value of a name, as in `url=https://example.org/?token=...`. What was recorded before keeps what it holds. Export a trace again before you share it: the export now hides these too.
