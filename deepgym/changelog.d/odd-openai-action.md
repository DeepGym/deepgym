### Fixed

- `OpenAIComputerAgent` rejects an action that is no JSON object, such as a number, and the model can go on, as with any other invalid action. A server that passed one on crashed the agent, so the run was never graded.
