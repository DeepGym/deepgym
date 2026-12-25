### Fixed

- The first list of traces after a start of the DeepGym UI is fast again on a folder with many CLI agent runs (Claude Code, Codex). To count a run's turns, 0.8.15 parsed its whole record. Now only the part that holds the run's events is parsed, and the counts are the same. On a few hundred recorded runs the first list took 1.7 to 2.0 seconds instead of 6.8 to 8.9, and the server used 0.84 GB after it instead of 1.70 GB. A CLI step whose record is damaged after its events now lists the turns it holds, where it was listed as one step. Such a trace still doesn't open.
