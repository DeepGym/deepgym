### Fixed

- SIGTERM, or closing the terminal, ends every command as Ctrl-C does, with exit code 143 or 129 in a shell. Until now the command ended at once, and its sandboxes went on: one in the cloud for up to a day. Under `nohup` a command still goes on when its terminal closes.
- SIGTERM to an interactive `deepgym build` also ends its agent, which ran on until now.
- Ctrl-C ends `deepgym console` also while a run there waits for a model's answer. Until now the command waited for that answer too.
