### Changed

- **`deepgym run`, `deepgym qa --answers` and the last lines of a build now say how to try your own answers on a multi-turn gym:** write each as a JSON list of actions, wrong ones in `controls/must_fail/` and right ones in `controls/must_pass/`, and run `deepgym qa`. [Controls](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/qa-gate.md#controls).
