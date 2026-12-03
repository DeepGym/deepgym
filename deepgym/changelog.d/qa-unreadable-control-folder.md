### Fixed

- A control folder QA cannot list fails the `controls` check, with the folder named, as
  in `controls/must_fail could not be read: Permission denied`. Before, QA skipped a
  `must_pass`, `must_fail` or `must_zero` folder it could not read, or the whole
  `controls/` folder, without a word: its controls never ran and the gym could pass.
  The same holds for a Harbor task's `validation/` and `validation/canaries/`: on
  Python 3.14 an unreadable `validation/` read as a task with no canaries, so a task
  whose canary earns reward passed, and on earlier Pythons the check failed with a raw
  errno.
