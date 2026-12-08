### Fixed

- `LabelStore`, `LabelStore.export_jsonl`, `load_jsonl` and `read_labels` in `deepgym.console.label_store` now take a path given as a `str`, where they raised `AttributeError` before writing or reading anything.
- A screenshot holding a character that isn't ASCII, half a surrogate pair included, is now refused as not valid base64 with 422, where `POST /api/episodes` said redacting or storing the episode failed and the trace screenshot routes answered 500.
