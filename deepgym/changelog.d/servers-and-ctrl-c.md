### Changed

- One Ctrl-C ends `deepgym console` and `deepgym serve` with the runs that are going on, and the exit code is 130, as for the other commands. Until now both waited until those runs were over, which took 24 seconds in our trial of the console, and exited 0. A request that one of them is working on is still answered first, unless you press Ctrl-C again. In a container whose own command is one of them, `docker stop` does the same, so the exit code is 130 there too.

### Fixed

- A run that a Ctrl-C cuts off before its verifier has looked at the answer says `The command was interrupted`, as the others do. Until now it said `Verifier did not produce valid JSON`, as if the gym were broken. It had no score before either.
- A second Ctrl-C ends a command at once also if its output goes to a pager that does not read on.
