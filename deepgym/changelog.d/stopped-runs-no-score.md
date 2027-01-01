### Fixed

- An answer that is being graded gets no score if DeepGym itself is stopped by a signal to all of its processes, as with `systemctl stop`. That ended the judge too, or in Docker mode the `docker` command that waits for it, and the answer was scored 0, as if it had ended its judge. Now `deepgym serve` answers with an error, the DeepGym UI stores the run as failed, and `dg.run` in a program of yours raises `SandboxError`. An answer that does end its judge still scores 0.
- A container whose start or removal such a signal cut off is removed all the same. It could stay and run on.
