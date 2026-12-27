### Fixed

- In gyms whose verifier calls `apply_patch`, such as `repo-patch` ones and the bundled bug fixes, a right answer no longer loses points when a hunk's header counts its lines wrong or a blank line stands between two hunks. From 0.5.0 to 0.8.19 the rest of the patch for that file was dropped without a word, or the patch was refused. Score again every answer in such a gym that did not get full marks.
  - If a reference or a control of yours counts its lines wrong, run `deepgym qa` again.
  - A Harbor task that you exported with 0.5.0 to 0.8.19 holds a copy of the old patch code. Export it again.
- Such a hunk goes by its lines, as with `git apply --recount`, if the file has them, and a line in `RunResult.stderr` says so. If not, or if the hunk follows no file header, the patch is refused, and the error names the hunk and the reason. It is also refused if a header that counts too many lines takes in a list behind the diff.
- A patch from which a line would be left out is refused, and the error names that line. That is a context line that lost its leading space, if changed lines follow it.
