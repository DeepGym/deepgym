### Added

- `deepgym harbor grade` also grades scripts, for a task whose answer is no patch: one that writes a report, for example, or fills a database. A file that ends in `.sh` runs as an agent's script does and is graded however it ends. `--reference` takes the task's own `solution/solve.sh` too, with the files beside it. A line on stderr says when each answer starts.
- For a script, the table of `deepgym harbor grade` shows how it ended, such as `exit 0` or `timed out`, and the JSON has `script_exit_code`, `script_timed_out` and `script_output`. The first column of the table is now called `ANSWER`.
