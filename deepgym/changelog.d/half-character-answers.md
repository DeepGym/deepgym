### Fixed

- **An answer or an action with half a character is graded and stored like any other.** Half an emoji is one (`\ud83d` in JSON). `�` (U+FFFD) takes its place before the answer is graded or the action runs, so a sandbox runs the text that the trace shows. Two halves of one emoji side by side, as a stream can leave them, become the emoji again. One case stays: an agent's run still ends with `error` at a reply whose own text holds half a character, and is graded and stored as it is then. Grade the answers and episodes of the other cases again. Until now:
  - An answer got no verdict from `dg.run`, a rubric or `deepgym screen`. The error says `surrogates not allowed`.
  - `deepgym serve` refused one sent to `POST /v1/run` (422, `unable to parse raw data as a unicode string`). The reward server for OpenRLHF failed the whole request (500), so the other answers in it got no reward either.
  - In a training integration, such as the one for verl, a right answer could score 0 if it had more code blocks than one.
  - In a traced session `step()` raised, and `record_episode` stored nothing. The action ran with `?` in that place (`bash`), was not sent (`tool`), or ended the episode with a 0, `policy_sandbox_failure` (`code` and `write_file`).
  - A Harbor grade could not be stored if `reward.json` has no `reward` and a name in it holds half a character.
