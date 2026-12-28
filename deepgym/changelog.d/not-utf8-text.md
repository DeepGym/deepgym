### Fixed

- A file of a gym that is not UTF-8 text, such as `verifier.py`, `task.md` or the reference, is named with the line to look at: `mygym/verifier.py is not UTF-8 text: save it as UTF-8, and look at line 90`. `deepgym check` lists it as a failed check. `check`, `qa` and `run` used to stop with `'utf-8' codec can't decode byte` and no file name.
