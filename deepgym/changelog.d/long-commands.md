### Fixed

- **Does your agent write big files with bash?** One command of more than 128 KB, such as a heredoc
  with a 200 KB Python file, ended the session with a 0 (`policy_sandbox_failure`), whatever the
  agent had done until then. That was so in local mode on Linux and in Docker since 0.5.0, on E2B,
  and in local mode on a Mac from 1 MB. In a sandbox each single quote made the command longer, so
  a file with very many of them was too much with 60 KB on E2B and with 100 KB in Docker. Now a
  bash command can have any length. For saved runs,
  `grep -rli 'argument list too long' ~/.deepgym/traces` lists those to run again. Train a model
  again that learned from such zeros.
- A null byte in a bash command no longer ends the session with a 0. Bash leaves it out and says so.
