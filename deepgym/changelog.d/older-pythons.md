### Fixed

- **With Python 3.7 or 3.8 in the image, every answer could get a 0, the right one too:** in a Harbor task with declared outputs, or with tests that have an image or a work directory of their own, and in a session with `stop_agent_before_grading=True`.
  - Before: a 0, with `TypeError: 'ABCMeta' object is not subscriptable` or `TypeError: 'type' object is not subscriptable` in the `output`.
  - Now: a right answer gets its 1, with Python 3.7 or later in a Harbor task and 3.8 or later in a session. Grade such answers again. An agent's session has to run again.
- **Verifiers that load the answer with `deepgym_solution` work with Python 3.8, and CLI agents and strict mode on E2B do as well.**
  - Before: an error and no score, for instance `module 'functools' has no attribute 'cache'`.
  - Now: they score. In a Harbor task, CLI agents and strict mode work with Python 3.7 too.
- **An image whose Python is too old for a run, or lacks something that the run needs, is refused before the agent's first command.**
  - Before: an error later on, or a 0 for every answer. A Harbor task with declared outputs gave that 0 if the image has only Debian's `python3-minimal`, or a Python in root's home.
  - Now: no score, and the reason, such as `the image has Python 3.6.8, and this run needs 3.7 or later`. A Harbor task with a collect hook needs a whole Python too. Grade such answers again once the image has one that every user can start.
