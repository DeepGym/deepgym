### Fixed

- A grader that returns a dict with a `score` but no `passed` no longer fails every answer: one with full marks counts as passed. Any other stays failed, as before. The reward was right all along, but `deepgym run` said `FAIL` with a score of 1.0, and batches, evals and pass@k counted no pass.
- `deepgym check` fails such a grader in its `protocol` check and says what to add. It also fails one that gives its reference full marks and does not say that it passed, as `score == 1.0` can do with added-up weights. A script that prints its JSON without `passed` still gets no verdict, or a 0 once it has read the answer, but the error now says what is missing.
- Verdicts recorded before stay as they are. A new one says `passed_from: score` in its `metrics`. `deepgym.compare` reports a task as `changed` if an attempt from before failed with full marks and another is from a later DeepGym.
