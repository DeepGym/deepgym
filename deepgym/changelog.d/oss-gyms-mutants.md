### Fixed

- Right answers to two of the six bundled `oss_python_fixes` gyms failed. If you trained or measured on these two, look at your results again:
  - `range_equality`: three hidden cases wanted two unequal ranges to have the same hash, because in the upstream repair they do by chance. A right answer with other hashes got 0.96 and failed. Only equal ranges must have equal hashes now.
  - `distinct_permutations`: 73 cases have items that can be neither compared nor hashed, such as a list beside a number, and the task did not say so. A right answer that needed hashable items got 0. The task says it now.
- `range_equality` checks that a range equals itself, as a later upstream test does. An answer for which no range equals itself got full marks.
- `deepgym qa NAME --mutants` passes for all six `oss_python_fixes` gyms, in local mode each within about a minute and on E2B in 2 to 8 minutes. In 0.8.18 the check was inconclusive for them in local mode. 17 of the 210 broken versions behave like the reference, two of them except for an overflow within two steps of the first or last day of the calendar, which no case asks about. Each is marked with its reason. Each gym has a right answer of another kind as a `must_pass` control.
- `distinct_permutations` stops reading an answer that yields permutations without end. Such an answer could fill 5 GB of memory and took the run's full 90 seconds.
- An answer to an `oss_python_fixes` gym that hangs in a required case ends its run there, because its score is 0 by then. The result says so in one sentence, where it listed hundreds of failed cases.
