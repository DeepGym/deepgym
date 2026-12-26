### Fixed

- Looking for credentials takes about half the time it took in 0.8.18, where it had become three to four times slower than in 0.8.17. You notice it when a long agent run ends: a run of 4 MB took 13 seconds and takes 7 again, as in 0.8.17.
- Credentials right after the sign of a diff, as in `+postgres://app:...@db`, or right after a colour code are hidden too. They stayed readable in every version before. If you shared a recorded run that shows one, replace the credential.
- A credential with colour codes in the middle, as `grep --color` marks a match, is hidden. After a name, as in `DB_PASSWORD=...`, 0.8.18 showed it, though 0.8.17 had hidden it.
