### Changed

- **`deepgym qa` takes less time for a multi-turn gym with many controls.** It replays four of their episodes at a time where each has a sandbox of its own. Until now they ran one after the other. If the account allows fewer sandboxes at once, the episodes that got none are played again one at a time, so none stays without a grade for that reason. This holds for the broken versions of the reference too.
