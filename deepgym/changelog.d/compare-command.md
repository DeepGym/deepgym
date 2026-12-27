### Added

- `deepgym compare A.jsonl B.jsonl` says in one sentence which of two models solved more of the same gyms, and whether that may be chance. It reads two reports of `deepgym screen`, or the traces of two runs, and prints the pass rates, the difference with its interval and the p-value below that ([compare two runs](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/compare.md#with-one-command)). Until now this took Python.
