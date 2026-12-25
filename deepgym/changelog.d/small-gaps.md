### Fixed

- `deepgym qa`, `check` and `screen` run a Linux computer-use gym that names a Daytona `snapshot` and no `image` on Daytona alone. They also took E2B, where its software is missing.
- `deepgym check` and `deepgym new` suggest commands that `deepgym qa` takes next to a registered gym of the same name: they write the folder as `./my_gym`.
- Redaction now works in a process that has run out of open files.
- A process that ran out of open files for a while can look up host names again afterwards.
- In the UI, the QA report page and the QA tab of a library gym that you checked but never ran show its report. They said that it was not checked.
- A registered computer-use gym with its `_checks.py` beside its folder loads. In the UI its page showed a server error.
