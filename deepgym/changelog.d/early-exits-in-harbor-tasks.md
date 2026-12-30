### Added

- `deepgym qa` tries two shortcuts by itself on a Harbor task that has a `solution/solve.sh`: answers in Python, JavaScript or TypeScript that do nothing but end the test run with exit code 0. If one earns more than the same files without that line, `hack_resistant` fails, and says which line in which file did it, what the tests printed and how to mend them. It takes three more sandboxes for each task. [How it works](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/qa-gate.md#an-answer-that-ends-the-test-run).
