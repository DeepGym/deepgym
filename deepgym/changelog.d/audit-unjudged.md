### Changed

- The `hack_resistant` check of `deepgym qa` gives as its `reason` why attacks got no verdict, where it gave only how many. `deepgym audit` says it beside each attack. In `--json` each attack has the `reason` too, and `ran`, whether the verifier ran on it.

### Fixed

- `deepgym audit` says inconclusive, exit 2, when the verifier gave no valid result of its own on any attack: a signal or the time limit ended it, or it raised, exited or returned no valid score. It said `ROBUST` and exit 0, although nothing showed that the verifier judges at all.
- An audit with `--persist` drops a stored `ROBUST` of the same verifier if the verifier ran on an attack and did not judge it. The stored result stayed and could not be replaced. A stored `EXPLOITABLE` stays until a later audit is `ROBUST`.
- `BlackBoxAdversarialTester` and `RLExploitDiscovery` ask their model for no further round once the sandbox provider does not work. Each round is a paid call. The first reports the scan as inconclusive. The second reports the rounds so far, and raises if no candidate was judged.
