### Changed

- **`deepgym check` and `deepgym qa` remark on a verifier that prints something else than true or false for `passed`.** `1` and `"yes"` count as true, and the gym still passes. But a script that prints its number of right cases there gives an answer with two of them an error. The `protocol` line says what to print: `{'score': score, 'passed': score > 0.999999}`. [Output protocol](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/verifiers.md#output-protocol).
