### Added

- `deepgym build --repair GYM --agent claude` lets an agent [repair a verifier](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/second-ai.md#let-an-agent-repair-the-verifier) that does not grade answers as you settled them. It works on a copy, and the repair counts only if no right answer lost its full marks, no wrong one got them and no case is gone. The provider of the agent's model gets the gym for this, with its verifier.
- `deepgym settle` takes several answers at once, for one word and one reason.
