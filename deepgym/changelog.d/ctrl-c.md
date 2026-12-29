### Changed

- One Ctrl-C ends a command within a second or two, with exit code 130. Until now some took three: `screen` waited for the attempts that ran, and `check`, `qa`, `run-batch`, `eval` and the gate of `deepgym build` also ran all that was still queued. With Docker, they graded first what they had begun, which took 18 seconds in our trial of `run-batch`. Now they end at once there too. Only `deepgym console` and `deepgym serve` still wait until the runs that are going on are over. An attempt that `screen` cuts off has no result. If it leaves a trace, that holds the model's answer or the steps that an agent had finished, and no verdict.

### Fixed

- Ctrl-C leaves no container and no sandbox behind. Before, some could run on, most often after `run-batch`, `eval` and `screen`. Now the command deletes them and says how many, which can take a little longer. A second Ctrl-C ends it at once, and it names those that may still run.
- A local session that your program does not close leaves no folders behind when the program ends, also after Ctrl-C. Before, they stayed in the temporary folder, with the files that the agent had written. If you need those files, copy them before the program ends.
