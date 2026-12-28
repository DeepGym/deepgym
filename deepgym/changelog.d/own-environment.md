### Fixed

- A verifier may clear or change its own environment after its imports, with `os.environ.clear()`, say. The answers that it runs itself now keep their sandbox and their limits. Two variables still count if it sets them: `DEEPGYM_CASE_TIMEOUT`, the seconds that each call has, and `DEEPGYM_PYTHON`, the Python that runs its answers. If a verifier of yours clears or replaces its environment, grade its answers again. If you have exported its gym to Harbor, export it again.
