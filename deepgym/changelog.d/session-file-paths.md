### Fixed

- An environment's `files` must stay in the work directory: an absolute path, or one with `..`, is refused when the environment is made, as it already is for `support_files` and `write_file`. On a Windows desktop a path with a drive letter is refused too. A Linux sandbox used to put a file named `/data/in.txt` at `data/in.txt` in the work directory, so name it `data/in.txt`.
- `files` and `support_files` that changed after their environment was made are checked again when a session starts or a run is graded.
