### Fixed

- **A right answer could get a 0 because of the kind of value that the verifier gave.** That was so in every version until now, in runs, sessions and exported Harbor tasks. These count now:
  - A `verify` function or a body that returns a number or bool of numpy's, such as `np.float32(0.7)` or `np.mean(scores) > 0.9`, a `Fraction` or a `Decimal`. In a dict that it returns, `passed`, `truncated`, `seed`, `metrics` and the values of a case may be numpy's too.
  - `details`, or in a case `id`, `error` or a summary, that is no text, as in `"details": ["a", "b"]` or `"id": 1`, returned or printed. It is kept as its `str()`. An `error` that is `False` or empty counts as none.
  - A set, a date or another value in the returned `metrics` that JSON has no kind for. It is kept as text.
  - A returned dict with `passed` and no `score`. It gives 1 or 0. If it also has `reward_components` or any key that DeepGym doesn't know, such as `reward` or `message`, or if it has neither of the two, the score stays 0 and the `output` of the result says what to return.

  The `output` of such a result begins with `Invalid result from the solution` or `The judge gave no valid verdict after the solution ran`, in a session with `The verifier failed after reading the agent's output`, and in old versions with `Unexpected return type` or `The judge ended without a verdict after the solution ran`. After a dict without `score` it says nothing, so look for a score of 0 with `passed` true. Grade these answers again, and export your Harbor tasks again. [Verifier shapes](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/verifiers.md#verifier-shapes).

### Changed

- If a `verify` function or a body returns something that is no result, such as a text, the `output` begins with `The judge gave no valid verdict after the solution ran`, as for a script, and no longer with `Invalid result from the solution`. The `protocol` line of `deepgym check` and `deepgym qa` then names the reason. If a script prints its verdict without `json.dumps`, the `output` says so.
