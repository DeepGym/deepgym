### Changed

- When E2B cannot start the grader of a Harbor run that boots from the agent's snapshot (`504: Failed to place sandbox`), DeepGym asks again for up to 10 minutes. The run ended with no verdict at once.

### Fixed

- What a process left at E2B is deleted when Python ends: a sandbox whose creation or deletion got no answer, which ran on for up to 24 hours, and a snapshot that could not be deleted, which stayed. A sandbox that your own code still holds open is kept. This takes 15 seconds at most, and Ctrl-C ends it.
