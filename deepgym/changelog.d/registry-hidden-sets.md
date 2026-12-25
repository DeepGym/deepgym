### Fixed

- In the DeepGym folder, only a folder with all the files of a gym (`task.md` and `verifier.py`, say) is taken for one, so a note called `task.md` hides no set of gyms below it. A `registry.json` beside a gym's files that is not JSON fails the lists of gyms with an error that names it, as one in any other folder does, and a registry entry whose path is not text is skipped.
