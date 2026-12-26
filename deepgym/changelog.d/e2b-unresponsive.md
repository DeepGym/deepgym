### Changed

- On E2B, a sandbox counts as one that died if E2B's daemon in it was replaced while a command was lost, or if it gave no answer for 10 minutes and still gives none once a fresh sandbox works. In a session or a Harbor run that is a judged 0 (`policy_sandbox_failure`) once something of the policy has run in it. It had no verdict. `metrics['failure_kind']` is then `SandboxUnresponsiveError`.
- A command that E2B's daemon could not start for want of a process or a file handle is sent again until it starts, for up to 10 minutes. A file or a snapshot that E2B lost is sent once more, and so is the command that a sandbox boots with.
- E2B has at most 10 minutes to report the start of a command. Then DeepGym looks for it in the sandbox. It waited for as long as the command itself may run.

### Fixed

- An HTTP error or a web page from E2B's front end, such as a 403, 500 or 520, no longer counts as the policy's doing. In place of an answer about a command it was a judged 0 in a session or a Harbor run. DeepGym asks again now, for up to 10 minutes, and if the command stays lost, the run has no verdict.
- An agent may remove the folder that its sandbox starts commands in while it works in another. Some of DeepGym's own commands started there and then failed, so such a Harbor run was a judged 0, whatever the agent did. They start in `/` now.
- What a command on E2B printed is checked for its length when DeepGym has to read it back. A web page in its place, or a part of it, counted as the output, and an honest run could get a 0. DeepGym asks for it again now.
- Fewer runs on E2B end with no verdict because a connection hung. DeepGym gives up a question that hangs after 15 seconds and asks again, where it waited 60. E2B holds the exit code of a command that ended for 30 seconds only.
- An E2B sandbox that runs, but that E2B does not find for a moment, no longer counts as one that died, a judged 0 in a session or a Harbor run. E2B says so while a snapshot of it is taken. It counts only if E2B's API agrees, or if the sandbox then gives no answer for 2 minutes.
- A new sandbox that E2B hands over only after a minute is no longer lost. DeepGym gives E2B 90 seconds for it, where it was 60.
- An E2B snapshot that fails no longer stays in your account if E2B made it and only the answer was lost.
- `metrics['failure_kind']` names the cause, not `ActionError`, when the sandbox fails while a Harbor grader takes over the agent's work.
