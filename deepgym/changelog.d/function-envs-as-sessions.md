### Added

- A function-style coding env, such as an MBPP, EvalPlus or BigCodeBench import, can run as a shell session with `deepgym.session_env.as_session_env`: the agent writes `solution.py`, and the env's own verifier grades it. Every process the agent left running is killed before that verifier runs (`MultiTurnEnvironment.stop_agent_before_grading`), so none can change what it grades or starve it; a stop that fails once the agent acted is its 0. The verl agent loop runs these envs by name. The image needs sudo: without it, sessions have no `deepgym_solution`, so every episode gets no verdict and the verl loop warns about the share kept out of training.

### Fixed

- In a session, a final verifier that finds the disk full (too little space or inodes) once the agent has acted is now the agent's judged 0 (`policy_sandbox_failure`), not a missing verdict: the agent shares that disk. Before the agent acts, and in a single-turn run, it has no verdict, now as `sandbox_full`. Any other failure to start the code under test still has no verdict.
