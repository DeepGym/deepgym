### Changed

- Where no local sandbox works, such as on Linux without `bwrap`, `deepgym qa` and `deepgym check` say so once, with what to do, and make no run. Before, each run failed on its own and the reason was printed many times. An earlier report in which a check passed or failed stays. The gate of a `deepgym build --mode local` ends there as "not run" (`gate_not_run`), where it was inconclusive.
