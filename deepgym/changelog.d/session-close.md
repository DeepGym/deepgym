### Fixed

- In local mode, closing a session could also end another program of yours, since 0.4.0. That could happen if the system had meanwhile given that program the process number of a command that had ended in the session. It was rare, and most likely after a long session on a busy computer. A run of a multi-turn gym works in such a session too. Now a session ends only what it still runs.
