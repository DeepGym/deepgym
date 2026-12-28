### Fixed

- **If the verifier of a gym calls `load_solution`, some right answers scored 0 or lost cases there.** Most gyms that come with DeepGym call it, and so does each from `deepgym new --kind function` and from the import scripts for HumanEval, MBPP and EvalPlus. For others, `grep -rl load_solution --include=verifier.py GYMS` tells, with your folder in place of GYMS. An answer couldn't look up its own module there, as it can when Python imports it. This was so in every version since 0.4.0, in local mode and in every sandbox. These answers work now, among others:
  - with a dataclass whose types are text, through `from __future__ import annotations` or through quotes, as in `next: 'Node | None'`
  - with a `multiprocessing` pool that runs a function of the answer. Only the sandbox of local mode on macOS still refuses a pool.
  - with `pickle` for an object whose class is in the answer
  - with `typing.get_type_hints` for a class that names another class of the answer
  - with `sys.modules[__name__]`

  **Grade such answers again.** `grep -rlE "attribute '__dict__'|not the same object as solution|KeyError.{1,5}'solution'" RESULTS` finds most of them in results that you have saved, with that folder in place of RESULTS, such as `~/.deepgym/traces`. With `typing.get_type_hints` the error is a `NameError` for a class that the answer has. If a verifier does not say why a case failed, grade again each answer that lost marks. If you exported such a gym as a Harbor task, export it again first: the task holds a copy of the old code.

  One kind of answer can score less now: files that import each other in a circle, if Python's own `import` fails on them too. The error is then `cannot import name ...` or `module ... has no attribute ...`.
- **If you imported BigCodeBench with `scripts/import_bigcodebench.py`, run the script again.** Its verifiers had the same fault, and an upgrade alone doesn't repair them, since they load the answer themselves. Then grade again each answer that scored 0: the results often say only how many tests passed.
- **If a verifier of yours has `spec_from_file_location`,** it has the same fault, unless it puts the module into `sys.modules` before it runs the file. The one in the quickstart notebook had it, and calls `load_solution` now. Change yours in the same way, then grade such answers again.
