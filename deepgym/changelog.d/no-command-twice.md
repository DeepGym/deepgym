### Fixed

- If SIGINT goes to every process of DeepGym, as `systemctl stop` does for a unit with `KillSignal=SIGINT`, a command in a Docker container is not run a second time beside the first. With Docker's client 26 and older it was, and a right answer could score 0. Now that run has no verdict.
