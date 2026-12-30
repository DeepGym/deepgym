### Fixed

- **A session whose container stopped before the agent did anything has no verdict.** In Docker that happens when the program in the image's `ENTRYPOINT` ends while the agent still thinks about its first action. Until now the score was 0.
- **A session whose container stops while a verifier runs gets a 0 once the agent has run something or written a file,** as the guide says. Until now it had no verdict in Docker if the verifier hadn't read the agent's work yet.
