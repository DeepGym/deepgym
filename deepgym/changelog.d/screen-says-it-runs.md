### Changed

- **`deepgym screen` says in a terminal what it runs, and with one task the score of each attempt as soon as it ends.** Until now no result appeared before the last attempt on a task had ended, which can take many minutes. Where stderr isn't a terminal, as in a pipe or a log, nothing changes.
