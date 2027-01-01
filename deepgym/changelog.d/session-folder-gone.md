### Fixed

- **A session is graded also if its work folder is no longer there.** The verifier then starts in an empty one. So does the agent's next `bash` command, and its output says so first. In local mode, a folder that is only closed is opened again.
