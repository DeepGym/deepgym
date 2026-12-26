### Fixed

- On Linux, a multi-turn gym in local mode scores an episode right when the folder for temporary files leads through a link: a `/tmp` that is one, or a TMPDIR on a cluster's disk. In releases up to 0.8.18 the check did not find the agent's files there and gave a right answer 0: score those again. Sandbox providers, macOS and gyms with one answer were not affected.
- On Linux, local runs work with a Python that `pyenv` built in a home folder that is a link. They ended without a verdict.
