### Added

- **Starting files that are not text:** `MultiTurnEnvironment.files` takes bytes, or a
  local file's `Path`, next to text, so a task can hand the agent a SQLite database or
  an image. A `Path` is read in when the environment is made, so the environment carries
  the file itself; a relative one is read from the folder the process runs in, so name a
  file beside the environment's code as `Path(__file__).with_name(...)`. In JSON a file
  of bytes is `{"base64": ...}`, which no text file reads as, and it reads back as bytes,
  so an inline session spec sent to `deepgym serve` can carry one too; a JSON string is
  always text. In an environment folder, a file that isn't UTF-8 text, or that holds a
  NUL byte, is kept as bytes, unchanged; such a file used to stop the folder from loading
  with `UnicodeDecodeError`, or, if its bytes happened to decode, it was read as text and
  its carriage returns became line feeds. A file of bytes is placed and checked as a text
  file is: written to its path in the work directory as the agent's, refused in a folder
  when it links outside it, and exported to a Harbor task byte for byte. Its fingerprint
  counts its bytes. Text files and their fingerprints are unchanged.
- **`deepgym screen FILE.py:NAME`:** screen an environment a Python file defines,
  anywhere on disk and registered nowhere, with the same attempts, concurrency, spend
  limit and traces as a registered task. The screen runs the file's code once, with its
  folder first on the import path, takes the `Environment` or `MultiTurnEnvironment`
  named `NAME`, and then forgets the file's neighbours (the modules and packages beside
  it, a link among them), so another file imports its own; the libraries of a virtual
  environment kept in the same folder stay loaded. The report names the task by the
  file's full path and `NAME`. See `docs/screen.md`.
- `scripts/build_e2b_cli_template.py` builds the E2B template that CLI agent sessions
  boot, with the sqlite3 CLI and Python 3 beside both CLIs at the tested releases.
  DeepGym names no template by default: build one and pass its name as the
  environment's `image`. `deepgym-cli-agents-20261202`, the template the 2026-12-03
  recordings ran on, has no sqlite3 CLI, so rebuild for a task that needs one. See
  `docs/agent-harnesses.md`.

### Fixed

- A computer-use environment folder's `approval.json` and reference solution files
  (`reference_solution.py`, `.diff`, `.jq`) no longer reach the agent. They were written
  into the work directory with the task's other files: the approval names the
  environment and who approved it, and a reference is a right answer. A multi-turn
  folder already left them out.
- A multi-turn or computer-use environment folder no longer hands the agent a file it
  keeps from it under another name: a link or hard link such as `hint.py` to
  `reference_solution.py`, `notes.json` to `approval.json`, `check.py` to `verifier.py`
  or one to a QA control or a multi-turn support file was written into the work
  directory as a file of its own, and on a disk that ignores case, as macOS's does, so
  were a link to `Verifier.py` and a folder's own `Verifier.py`, `Approval.json` or
  support file named in another case. A hard link in a computer-use suite's `_shared/`
  to one of an environment's kept-out files reached that environment's agent too. Files
  are now compared by what they are (device and inode), not by name; before, only a link
  into `controls/` or to a support file was kept out.
- The fingerprint of a folder with one of these files or links changes with these
  fixes, since the agent no longer starts with them; no built-in environment has one.
