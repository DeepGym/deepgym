### Fixed

- `deepgym qa` is inconclusive now if a change of your gym leaves an answer that you settled as wrong with nothing but an error: the verifier breaks on it or does not end, or its patch does not fit the code any more. So far QA passed, and named the answer in the first run only. The line names the error and what you can do.
