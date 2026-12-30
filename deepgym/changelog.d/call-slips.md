### Changed

- **The error of an answer that is a model's whole reply now says how to take the code out.** `dg.run` grades a text as it is. With a code fence, a think block or words around the code, a right answer scores 0 with a `SyntaxError`, and nothing said why. If the output shows that error and there is a code block to take out, it now also names `extract_code(reply, env)`. The score stays 0. The guide says so where it first shows `dg.run`. The reward functions for trainers take the code out themselves, as before.
- **`run_batch` raises a `TypeError` if you pass one text in place of a list.** It graded each character as an answer of its own, and all of them scored 0. The same goes for `AsyncDeepGym`, `step_batch` and the reward classes. For one answer, pass `[text]`.
