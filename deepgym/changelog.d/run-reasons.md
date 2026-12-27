### Added

- `deepgym run` says why an answer failed. Until now it often printed only a count, such as "14/16 cases passed". Now each failed case has a line with its input and the reason: the error, or what was expected and what the answer gave. It prints the first 20 cases, and the new `--json` prints the whole result.
- `deepgym check` takes the name of a registered environment too, such as `deepgym check fizzbuzz`, and prints where its folder is. A folder of that name in the current directory still comes first.

### Fixed

- The verifier that `deepgym new --kind script` writes says what the answer printed for a failed case, as the other kinds do. It said only what was expected.
- `deepgym run` no longer prints lines of hashes under `Stderr` when the answer is a patch. They are QA's record of the code that ran, and stay in the result.
- `deepgym run` writes out what does not print, such as `\x1b`, in the words of a grader or an answer. A character that the terminal's encoding lacks is written as its code, and no longer ends a command with an error.
