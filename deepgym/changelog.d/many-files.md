### Changed

- **A gym with many files is graded faster at E2B and in containers.** Its files went into the sandbox one by one, both for a grading and at the start of a session. Now they go together. With 92 files, one grading at E2B takes 3 seconds and not 20.
- **`make` in a verifier can take a generated file of the gym for up to date.** The files now come at almost the same time, as with `git clone`, so it can't tell which is newer. If such a file has to be built anew, leave it out of the gym, or let the verifier delete it first. If it has to stay as it is, let the verifier `touch` it first.
