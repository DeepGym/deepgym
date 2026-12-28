### Added

- You can mend a repaired copy by hand: `deepgym qa` of it fails as long as the repair has cost an answer or a case, and says which. It does the same after a repair whose last check was cut short, for example because Docker stopped.

### Changed

- After a change of a verifier, `deepgym qa` compares cases that have only a number by their inputs, so a new case no longer hides that an old one is gone.
- When two right answers do not do the same on an input, the file of open questions says that one of them may be wrong, and not only the fix.
