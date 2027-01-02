### Fixed

- **In Docker, processes that have ended no longer use up a container's 512 processes.** From 0.4.0 to 0.8.34 they could, if the program that had started them was gone. With about 500 of them nothing more could start, and a right answer could get a 0. Code that has 512 processes running at once still gets one. To find old results:

  | What ran | Releases | How to find it |
  |---|---|---|
  | A session | 0.8.30 to 0.8.34 | A 0 with `policy_sandbox_failure` and `OCI runtime exec failed` in the output |
  | | 0.7.0 to 0.8.29 | A 0 whose output ends with `Failed to upload /opt/deepgym-verifier/final_reply.txt:` |
  | | 0.4.0 to 0.6.0 | No score: `score()` raised `SandboxError` or `VerifierError` |
  | A session or a single run, if the verifier starts several programs or threads | 0.4.0 to 0.8.34 | A 0 with `Resource temporarily unavailable` or `can't start new thread` in the output, and `solution_error` or `runtime_error`. If the verifier catches that error itself, a 0 without these words |

  Grade the answer of a single run again. A session has to run again.

  An image with an `ENTRYPOINT` of its own is as before: its containers can still fill up, unless that program collects ended processes, as `tini` does. If the task doesn't need the `ENTRYPOINT`, the line `ENTRYPOINT []` in the image's Dockerfile turns it off.
