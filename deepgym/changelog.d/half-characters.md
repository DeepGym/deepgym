### Fixed

- **A grade is stored and sent also if the verifier's text holds half a character,** such as half an emoji (`\ud83d` in its JSON). It now reads as `�` (U+FFFD), as in the events of a Claude Code or Codex run. Until now such a grade came back from `dg.run`, but it could not be written as JSON (`PydanticSerializationError`): `record_episode` stored nothing, `score()` and `step()` of a traced session raised, `deepgym serve` answered 500, and in the DeepGym UI the run stayed at "running". Grade those answers again.
