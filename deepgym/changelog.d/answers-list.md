### Changed

- `deepgym qa --all` names the files with what to settle. Where an answer waits to be settled, `deepgym qa` says first to repair the verifier if that is mistaken.

### Fixed

- `deepgym qa --answers` names an entry of `answers.json` that no answer has. An input that does not end gets a second run before it counts, as the machine can have stood still.
