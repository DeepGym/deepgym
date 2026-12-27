### Added

- `deepgym run`, `run-batch` and `eval` take `--mode`, as `check` and `qa` do. `deepgym run ./my_gym --solution wrong.py --mode docker` scores an answer in Docker. Without `--mode` they run where they did: in Daytona if `DAYTONA_API_KEY` is set, otherwise on your machine.
- Before `deepgym run` runs the grader of a gym from `deepgym build` on your own machine, it says that an agent wrote that grader and that it can read and change your files there. It says nothing about a gym from another machine, nor about one that you changed, once the folders that the build left are gone.

### Fixed

- `deepgym run ./my_gym --solution wrong.py` says that there is no file `wrong.py`, and exits 2. Before, it graded the name as code and said `FAIL`. The same holds for `--task` and `--verifier`, and in `run-batch`, `create` and `audit`.
- Code or a text of more than 255 characters can be given in place of a file with Python 3.11 to 3.13 too. It ended in "File name too long".
