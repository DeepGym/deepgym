### Fixed

- **Host interrupts in a CLI run:** an interrupt on the host (Ctrl-C, an exit or a cancelled call) is no longer replaced by the run's cleanup when that fails too, as it does with the network down. `Session.run_cli` raised the cleanup's `CliExecutionError` in the interrupt's place and the session graded the run 0 (`policy_sandbox_failure`). Now the interrupt is raised as it is, the session's result has no verdict, and the cleanup's failures are logged with the sandbox's id.
