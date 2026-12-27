### Fixed

- `AnthropicComputerAgent` rejects an action whose input is no JSON object, such as a number or a list, and the model can go on, as with any other invalid action. Such an input crashed the agent ("'int' object has no attribute 'get'"), so the run was never graded.
- `AnthropicComputerAgent` and `OpenAIComputerAgent` reject a number that does not fit in 64 bits, for example as a coordinate. With hundreds of digits it crashed the agent. With about twenty, the action was recorded, and exporting the traces as Parquet with `rows='rl'` failed later.
