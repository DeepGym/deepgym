### Added

- Above its verdict, `deepgym build` shows what you have to check before you approve the gym, in the agent's words: what it decided where the request leaves something open, what it asks for beyond the request's words, and what no case checks. Until now a `--headless` build did not show it. The list is at the end of the gym's `SOURCE.md`.

### Fixed

- After a build with `--mode local`, the last lines tell you to read the grader before you score answers of your own, since scoring runs it on your own machine as you.
