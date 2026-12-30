### Added

- **`deepgym check` warns about three slips that let a new gym pass every check and still score wrong.** The task never names the function that the verifier calls. A line end more or less at the end of the answer changes its score. A loop over the cases returns in its first round, so only the first case counts. Each warning says where it is and what to write instead. They change no result, and no approval keeps them. For the second one, a reference without a function or class is graded once more.
