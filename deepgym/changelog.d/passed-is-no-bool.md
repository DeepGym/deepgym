### Changed

- **`deepgym check` and `deepgym qa` remark on a verifier that prints something other than true or false for `passed`.** `1` and `"yes"` count as true, and the gym still passes. But if a script prints its number of right cases there, an answer with one right case counts as passed, and one with two ends with an error and scores 0. The `protocol` line says what to print: `{'score': score, 'passed': score > 0.999999}`. [Output protocol](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/verifiers.md#output-protocol).
