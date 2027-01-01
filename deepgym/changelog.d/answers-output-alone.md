### Fixed

- **A verifier that starts the answer in a fork reads what the answer prints, and nothing else.** Two lines of DeepGym's own, an empty one and one of 32 letters and digits, could stand before it. A right answer then got a 0 from a verifier that compares the whole output. That was so if something that forks first started the answer, such as `gevent`, `pexpect`, `sh` or `pty.spawn()`. It was also so if the verifier's own stdout led into a file meanwhile, as in a test that reads the output through pytest's `capfd`.
- **A verifier can load the answer while `pyfakefs` is active.** A right answer got a 0 then, and also while a mock for `os.write()` raised an error such as `AssertionError`.
