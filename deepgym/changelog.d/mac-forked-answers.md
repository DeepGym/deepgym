### Fixed

- **On a Mac in local mode, wrong answers get their 0 again if your verifier starts them with `pty.spawn()` and prints no verdict for them.** That is so if it refuses one with `sys.exit(1)`, and if one never ends. In 0.8.32 they had no verdict. After `pty.fork()`, `os.fork()`, `pexpect`, `sh` and `gevent`, an answer that your verifier refuses with `sys.exit(1)` gets its 0, too. One that never ends still needs a time limit in your verifier there, such as `timeout` in `pexpect` or `_timeout` in `sh`.
