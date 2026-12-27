### Added

- `deepgym qa`, `deepgym check` and the gate of a build look at the place where an answer runs, for environments that take a function, a script or a patch. If the fix can be read there, for example because the project that the environment came from is installed, `reference_hidden` fails with the path of the file: such an environment would not test the repair. With `--mode local` they look only into Python's own folders, never into a project of yours.
- `packages_installed` names the packages that an environment's code needs wherever it runs, and fails with the name of one that is missing. Until now that ended in "ModuleNotFoundError", and nothing said which packages a finished environment needs.
