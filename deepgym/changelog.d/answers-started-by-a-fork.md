### Fixed

- **On Linux, an answer that never ends or breaks the verifier gets its 0 after a fork, too.** A run could end without a verdict if a fork had started the answer, as `gevent`, `pexpect`, `sh` and `pty.spawn()` do, or if the verifier's own stdout led elsewhere at that moment. What goes wrong in the verifier after such a start now counts as it does after `subprocess.run()`: after an error, `pexpect.TIMEOUT` for one, or an exit code other than 0, the answer gets a 0.
