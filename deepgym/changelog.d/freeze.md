### Added

- `deepgym freeze FOLDER` lists every file of a folder, such as a set of environments that goes to a customer, and `deepgym freeze FOLDER --check` says later which of them were changed, added or removed, and exits 1 then, or 2 if it could not compare them. The list is `frozen.sha256` in the folder, in the lines of `shasum`, so it can be checked without DeepGym too. Both commands print a fingerprint of the list itself. Keep it apart from the folder and compare it later, since whoever can change the files can also change the list.

### Fixed

- An approval holds after a clone even if a file of the environment has a letter such as `ü` in its name. Git on a Mac can write such a name in another way than the folder did, and `deepgym check` then named the file as added or removed. You need not approve again for this.
