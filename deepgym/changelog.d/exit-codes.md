### Changed

- The exit code 1 now says that what was judged is bad, such as a gym or an answer. If nothing was judged, the code is 2, also because the command was called wrongly. A script that reads the codes may notice it: a wrong name or folder, an option that cannot work, such as `--reruns -1`, or an output that is there already or cannot be written, was a 1 in most commands and is a 2.
- If a script of yours runs a command again after a 2, let it stop after a few times, as a wrong name gives a 2 as well.
- `eval`, `run-batch` and `screen` only measure, and exit with 0 even if every answer is wrong, as before.
- `deepgym build` exits with 2 if its agent failed or left no gym. It was 1. Its codes 3 and 64 are gone, and so is the 3 of `deepgym traces scan`: each of them is a 2 now.
- `deepgym harbor grade` exits with 2 if an answer got no verdict. It also does if E2B did not delete something and all else is well, and so does `deepgym check --mode e2b`. `deepgym qa --approve` exits with 2 if a check that the approval needs did not run. Each of these was a 1.
- `deepgym check` and `deepgym qa` on a folder that is no gym say what they looked for and what is there, and exit with 2, also if a registered name leads to it. Such a folder failed as a gym before. `deepgym screen` says the same, where it only said `No screen tasks`. A registered gym whose folder is gone or empty leaves its set undecided, where it failed it.
