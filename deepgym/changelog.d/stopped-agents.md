### Fixed

- **Where the agent is stopped before its work is graded, a right answer could get a 0** (`policy_sandbox_failure`): in an environment with `stop_agent_before_grading` since 0.8.10, and in a Harbor task without `artifacts` on E2B since 0.8.15. Run an episode again if its `output` has one of these lines:
  - `ipcrm: permission denied`: in Docker, the agent had started a program that keeps System V shared memory, such as PostgreSQL.
  - `Agent process survived its stop`: a program that the agent had started, such as a database, still waited for a slow disk after 5 seconds. It now gets up to 10 minutes.
