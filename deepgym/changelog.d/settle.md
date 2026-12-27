### Added

- `deepgym settle ENV ANSWER --as wrong|right|open --by NAME --why TEXT` says what an answer from `deepgym qa --answers` is, where the verifier does not see it as it was meant. The answer becomes a control of the environment, in `must_fail/`, `must_pass/` or `open/`, with a first line on who settled it and why. If the task changes, an answer that was settled as right or open is asked again.
