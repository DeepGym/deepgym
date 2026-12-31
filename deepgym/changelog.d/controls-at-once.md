### Changed

- **`deepgym qa` takes less time for a multi-turn gym with many controls.** It replays four of their episodes at a time where each has a sandbox of its own. Until now they ran one after the other. If the account allows fewer sandboxes at once, the episodes that got none are played again one at a time, so none stays without a grade for that reason. The broken versions of the reference already ran four at a time. Their second try did too, so some of them stayed without a grade. Now it goes one at a time as well.
