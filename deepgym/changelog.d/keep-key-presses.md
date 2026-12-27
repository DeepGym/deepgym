### Fixed

- Redaction leaves alone what an agent passes to its tools and is no secret: keys that are pressed (`{"key": "Shift+Tab"}`), names such as `last_sync_time`, the id of a record under `key`, and what asks for the next page of a list (`nextPageToken`, `end_cursor`). From 0.8.18 to 0.8.22 they stood as `[REDACTED]` in the messages of a trace and in the output of Claude Code and Codex, and from 0.7.0 on in JSON printed over several lines. A cursor such as `end_cursor` was hidden only if it stood in such JSON. A step's own `action` was never changed.
  - **If you train on messages that one of these versions recorded,** look for such calls. What was replaced can't be restored, so leave those traces out or record them again. This line names the traces to look at, also those with a real key under such a name:
    `grep -liE '(keys?|token|cursor|marker)\\*": *\\*"\[REDACTED\]' ~/.deepgym/traces/*.jsonl`
  - An export or a dataset that one of these versions made from an older trace is right once you make it again.
