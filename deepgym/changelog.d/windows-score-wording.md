### Fixed

- **The computer-use docs and the `MultiTurnEnvironment.os` docstring no longer say that `score()` ends a Windows episode.** It stops the agent for good but doesn't end the episode: `dg.session()` still takes a later step (`dg.trace()` refuses one once a `score()` has returned), and a later `score()` grades the capture an earlier one restored, if one did and no later step failed.
