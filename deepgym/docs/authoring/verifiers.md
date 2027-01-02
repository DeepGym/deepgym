# Write a verifier

This page covers writing a verifier: the shapes it can take, the `deepgym_solution`
helpers it must use to run the solution, how the solution is isolated from it, and the
JSON protocol it prints.

```python
from deepgym import DeepGym, Environment

dg = DeepGym(mode='local')
env = Environment(
    task='Write `parse_amount(text)`, which returns the number in an amount like "1,234.50 USD".',
    verifier_code=(
        'from deepgym_solution import load_solution\n'
        'sol = load_solution(solution_path)\n'
        'ok = hasattr(sol, "parse_amount") and sol.parse_amount("1,234.50 USD") == 1234.5\n'
        'return 1.0 if ok else 0.0\n'
    ),
)

answer = 'def parse_amount(text):\n    return float(text.split()[0].replace(",", ""))\n'
result = dg.run(env, model_output=answer)
print(result.score)   # 1.0
```

`run` grades the text as it is. A model's reply often has words or a code fence around the answer,
so take that out first: `dg.run(env, extract_code(reply, env))`, with `extract_code` from
`deepgym.integrations.verl`. You don't need verl for it. The reward functions for trainers do this
themselves.

For a full environment folder with seeded cases and a reference, start from
`deepgym new` instead (see [new, check, qa](new-check-qa.md)).

## Say in the task what you grade

If the task leaves open what your verifier looks at, a right answer can get 0. So name what your
verifier calls, and say:

- **Whether the answer returns its result or prints it.** `load_solution` gives you what a function
  returns, which is `None` if the function only prints. `run_solution` gives you what a script
  prints.
- **How an answer in words has to look,** as in "Answer with the name of the city only". Then
  compare the whole text:

  ```python
  from pathlib import Path

  text = Path(solution_path).read_text(encoding='utf-8')
  return 1.0 if text.strip() == 'Lisbon' else 0.0
  ```

  `strip()` is for the line end, which some answers have and some don't. Don't use
  `'Lisbon' in text`: an answer that names three cities would pass, too.

## Running the solution

Never import or run the solution yourself. Use the helpers in `deepgym_solution`:

- `load_solution(path)` starts it in a separate, isolated process and returns a proxy:
  `sol.parse_amount("1,234.50 USD")` runs there and returns plain data. The process ends when
  your verifier loads the next one, unless it still keeps the module, or a function or an object
  of it. So if an answer has started a server that you still need, keep the module in a variable.
  A module works on one call at a time: calls from several threads take turns in the order in
  which they came, and the time limit of each begins with its turn. `dir(sol)` lists the names
  that don't begin with an underscore. A function called `_sum` is there too if you ask for it,
  as in `sol._sum([1, 2])`.
- `run_solution(path, cwd=..., env=...)` runs it as a script and returns a
  `subprocess.CompletedProcess`; check its `returncode`. Locally it can write only inside
  `cwd`; in a sandbox it runs as the solver user, which can still write world-writable
  paths.
  Pass `allow_subprocess=True` if the script needs to start other programs. Locally on
  macOS that is refused (the run ends with no verdict), since nothing there contains a
  child that detaches: run such environments on Linux or a sandbox provider. Pass
  `loopback_port=port` to let it reach a server the verifier runs on `127.0.0.1:port`
  (nothing else on the network). Output past 64 MiB, printed or read back with
  `read_output_bytes`, is the solution's failure, never cut to a prefix.
- `read_output(path, cwd)` reads its files back and refuses symlinks.
- `solution_source(path, name=None)` reads the source for static checks without running
  it. The run's time counts as the solution's from that read on. If it runs out before the
  solution starts (on a diff that takes too long to apply, say), the call that would start
  it raises a `SolutionError` that is a `TimeoutError`, and the run is a judged 0.
- `apply_patch(diff, files)` applies a unified diff to a dict of file texts in memory, and
  `load_files(files, entry)` imports the result like `load_solution`. Together they score
  repo-patch answers. A hunk applies at the line its header names when its context and
  removed lines match there. When they don't, it applies at the nearest line where they
  all match exactly, as `patch` does, so a miscounted line number doesn't fail a correct
  diff. Hunks stay in order, and a hunk that only adds lines goes where its header says.
  A header can also count the lines of its hunk wrong. The hunk then has the lines that
  follow it, as with `git apply --recount`, if the file has its context and removed lines,
  and a line in `RunResult.stderr` says so. Otherwise `apply_patch` raises a `ValueError`
  that names the hunk and says why. Text around the diff is left out. Behind the last hunk
  that can be a list, a rule or a heading such as `--- in short ---`, too, but never a line
  that the header counts, unless it is blank. A hunk without a file header is refused, unless
  it only quotes changes that were read under the same `@@` line. So is a patch from which a
  line would be left out, such as a context line that lost its leading space and has changed
  lines behind it.

Don't start a reference solution with these helpers to get the expected values. In a sandbox it
runs as the same user as the answer, so an answer that is loaded can read it, and with
`run_solution` also read and change what it prints. And if the reference fails, the answer scores
0, even if you start the reference first. Compute the expected values in the verifier itself, or
keep them in its data.

Whatever a `load_solution` call does (raise, exit, hang, die, return garbage) reaches the
verifier as a `deepgym_solution.SolutionError`, nearly always also of the builtin type the
solution raised, so `except ValueError` keeps working. If the verifier doesn't handle it, the
run is a judged 0 (`solution_error`, or `solution_timeout` for a hang past the time limit), not
a verifier error, so a solution can't dodge its score by breaking the verifier. Load test data
before starting the solution: a verifier that crashes after that scores 0 too.

`except ValueError` also catches an error of a class that inherits from it, such as
`json.JSONDecodeError` or a `class InvalidAmount(ValueError)` in the answer. The text of such an
error begins with the name of its class, as in `InvalidAmount: bad amount`. So look for your text
with `in`, as `str(error) == 'bad amount'` is false. The class itself stays with the answer, and
`except sol.InvalidAmount` fails. Let the task ask for a builtin type, or look for the name of the
class in the text. A class can inherit from two builtin types, and then counts as each, as in plain
Python. If your task tells them apart, check that the other one isn't there:
`assert not isinstance(error, TypeError)`.

If your verifier calls the solution only in processes that it starts, as in a pool, an error that
the solution raises there is a judged 0 too, and so is the end of its process, or a `SolutionError`
that you raise yourself. The error only has to reach the verifier's first process, as
`future.result()` of a `ProcessPoolExecutor` sees to.
The run has no verdict if an `assert` of the verifier fails over a wrong result, if one of the
verifier's processes ends, or if the error stays in one that you started by hand.

A solution that is too slow there has no verdict either, as the machine may be why. Nor has what
fails later in that process, as the time limit has ended the solution and all that it held is lost,
nor a `SolutionError` that you raise after it. If an endless solution has to score 0 in your gym,
call it in the verifier's own process.

When the verifier itself can't judge (a fixture it needs is missing, a service it checks
against is down), it must raise, never return 0. Raised before it starts the solution, the
run ends with no verdict, which trainers mask; a returned 0 is a real verdict that training
learns from. So check what you need before starting the solution: after that, a crash is
the solution's 0, as above.

When the machine can't start the solution before any solution code has run (out of
processes, say), these raise `LaunchError`. It isn't an `Exception`, so `except Exception`
doesn't catch it. Let it propagate: the run ends with `sandbox_error` and no verdict, or
with `sandbox_full` when the disk has too little free space or inodes left (under a
session's final verifier, once the agent has acted, that is the agent's judged 0 instead).
Once solution code has run, the same failure is the solution's (it may have used up the
disk or processes) and reaches the verifier as a `SolutionError`.

## Asking for more than plain data

`load_solution` hands your verifier numbers, texts, lists and other
[plain data](verifier-isolation.md#what-crosses-the-boundary). Anything else stays in the answer's
process, such as an object of the answer's own class or a generator. Your verifier can call the
object's methods, but it can't read an attribute, compare the object, take its `len()` or loop over
it. So `sol.Account().balance == 0` is false for a right answer, and `next(sol.primes())` is an
error.

If your task needs such a thing, write the lines that touch the object into a file of your own and
load it next to the answer:

```python
from deepgym_solution import load_files, solution_source

ASKS = '''
from answer import Account, ordered, primes

def balance_after(deposits):
    account = Account()
    for amount in deposits:
        account.deposit(amount)
    return account.balance

def first_primes(count):
    numbers = primes()
    return [next(numbers) for _ in range(count)]

def order(xs):
    return ordered(xs), xs
'''

asks = load_files({'answer.py': solution_source(solution_path), 'asks.py': ASKS}, 'asks.py')
assert asks.balance_after([2, 3]) == 5
assert asks.first_primes(4) == [2, 3, 5, 7]
assert asks.order([3, 1, 2]) == ([1, 2, 3], [3, 1, 2])  # its input has to stay as it was
return 1.0
```

In the same way you can use `with`, hand in a function that stands in these lines, run a coroutine
with `asyncio.run`, read what a function prints, or catch an error of the answer's own class. A
mistake in these lines gives every answer a 0, so grade a right one first.

**Let these lines give values back, and compare them in your verifier.** They run in the answer's
process, where the answer can read them. So an expected value in them is given away, and an `==`
in them asks the answer's own class, which can say that it equals everything. Put an answer whose
class does that into [`controls/must_zero/`](qa-gate.md#controls), so that `deepgym qa` tries it on
your verifier. If your task asks for a class with its own `==`, let the lines give the result back,
once for two equal objects and once for two that differ.

## Time limits

Each call is bounded by `case_timeout` (default 10 s) and by the run's `timeout` (default
30 s); loading the solution has its own 30 s limit. A slow case raises a `SolutionError`
that is a `TimeoutError`: catch it per case to keep partial credit, since an uncaught one
makes the whole run a judged 0.

If you wait for a case in a thread, as with `future.result(timeout=2)`, give the script that limit
too: `run_solution(path, timeout=2)`. To give up on the thread doesn't end the script. It runs on
until its own limit, and the cases after it get less CPU time or find no free thread. At that
limit `run_solution` raises a `SolutionError` that is a `subprocess.TimeoutExpired`, not a
`TimeoutError`, so catch that too.

**A case that is cut off costs the answer what it had in memory.** That goes for each limit
here, and for an alarm of your own, as with `signal.alarm(2)`. The script ends, or the
module that you called. DeepGym loads that module again, so the next case works. But it
starts anew: what it had stored since it was loaded is gone, and so is each object that you
got from it. To use one raises a `SolutionError` that is a `ReferenceError`. Rather than an
alarm, take `with case_timeout(2):`, which you import from `deepgym_solution`. An alarm also
counts the time in which other programs have every CPU.

**A limit counts the seconds in which the answer could work.** It stands still while the
answer wants to go on and other programs have every CPU. So for most gyms a limit that is right
on a free machine is right on a busy one. A limit also stands still while the CPU limit of the
container in which DeepGym runs holds the answer back, as `docker run --cpus=1` sets one, and
while the host of a virtual machine takes the CPU away. Nor does a run's limit count the time in
which no line of the answer can run: while its process starts, and what your verifier waited for a
CPU before the first start.

If your verifier asks about several cases at once, in threads or processes, each of them has its
whole `case_timeout`: that stands still while the others have every CPU, too. The run's `timeout`
counts the seconds that the CPUs of the run need for all of them. Eight cases of 5 seconds take
20 of these on two CPUs, as many as a Docker sandbox has, and 5 on eight.

**In some gyms a busy machine can still cost right answers their score.** Yours is one of them if
one of these is true:

- **Your verifier calls `load_solution` or `load_files` for each case.** Only the first start is
  free then. Every later one counts against the `timeout`, since the module before it still runs
  at that moment. The same goes for a verifier that starts a new process for each case. Load the
  answer once, before the first case. If each case needs a fresh one, give the gym a longer
  `timeout`.
- **Your verifier asks about many cases in a few processes,** as in `ProcessPoolExecutor(2)`, and
  a right answer needs more than about four fifths of the `timeout`. When many runs share the
  machine, it can run out of time. Give the gym a longer `timeout`.
- **Answers start programs of their own,** as a script may with `allow_subprocess=True`. Give the
  gym a longer limit, most of all if an answer runs several times in one run.
- **Answers keep several CPUs at work.** On a busy machine such an answer gets fewer of them and
  takes longer, and that counts. Give the gym a longer limit.
- **Answers are graded in a [session](../environments/sessions.md), on Modal, or after an
  [export to Harbor](../environments/run-in-harbor.md).** What an answer waits for a CPU counts
  there, also if other cases of the same run have it. Give the gym a longer limit.

`RunResult.stderr` says which limit to raise:

- **`the run reached its limit`:** raise `timeout`, or `timeout_per_step` in a multi-turn or
  computer-use gym. You set it in `metadata.json`, or as an argument of the environment.
- **`a call reached its limit`:** raise `case_timeout`, which you set in the same place. If your
  verifier gives the call a limit of its own, as in `run_solution(path, timeout=15)`, raise that
  one instead. A multi-turn or computer-use gym has no `case_timeout`. There, put the call into
  `with case_timeout(seconds):`, which you import from `deepgym_solution`.

In detail:

- By the clock a run may last three times its `timeout`, or 10 seconds more than it if that is
  longer: 90 s with the default of 30 s, and 12 s with one of 2 s. It ends within 5 seconds after
  that, whatever it waited for. If you wait for runs yourself, wait 10 seconds longer than a run
  may last. The start of a sandbox comes on top of that. DeepGym's reward functions, its API
  client and its sandboxes wait long enough.
- So right answers can still run out of time if very many share a few CPUs. 32 answers that need 4 s
  each take 128 s on one CPU, and with the default `timeout` a run ends after 90 s. Start fewer at
  once, or raise the `timeout`.
- The first start may take as long as a run may last beyond its `timeout`, but 30 seconds at most.
  If it takes longer, the run has no verdict: the machine is too busy. Run fewer at once, or raise
  a short `timeout`.
- A start does count while a module of the answer is loaded, or once another process of your
  verifier has started the answer too, as it could go on working there. Without a sandbox only the
  first start is left out.
- An answer gets no more time to work by sleeping, by starting processes, by lowering its priority
  or by ending its process at each call.
- `RunResult.stderr` says what ended a call, its own limit or one of the run: `Time limit: a call
  reached its limit. The call had 10.0s and used 9.9s of CPU time; it waited 14.2s more for a
  CPU, which does not count.` For a run that is over between two calls it says the same of the run.
  If the answer waited mainly because of the container's CPU limit, it says `it waited 1.3s more for
  a CPU, as its container's CPU limit held it back, which does not count`.
- What an answer waits for a CPU also counts on a Linux without control groups of version 2, since
  the system does not tell enough there. So does what a CPU limit takes that can't be seen from
  inside the container, such as one for a whole Kubernetes pod.
- Every second counts in a session, in an environment that was exported to Harbor and in a
  benchmark's own runner.

## Isolation

See [how verifier isolation works](verifier-isolation.md) for the boundary diagram, what each
backend guarantees and which reward hacks it blocks.

- **Sandboxes (Daytona, Modal, E2B, Docker, Apple container):** the solution runs as a
  separate Linux user that can't read the judge's files, touch the judge's process, or
  write to its output, with no network.
- **Locally:** it runs under `sandbox-exec` on macOS or `bwrap` on Linux and can read only
  the operating system, the software trees a Python links against (Homebrew's, say), the
  Python installation and its own run's files. Your home directory, temp directories
  (another run's verifier, an answer key under `/tmp`) and daemon sockets aren't
  readable, and no deepgym package is. Where neither sandbox works, local runs refuse
  unless you set `DEEPGYM_ALLOW_UNSANDBOXED=1`; the solution can then read your files.

What this blocks:

- Only plain data crosses the boundary, so an object that claims to equal everything
  can't fake a pass.
- A fake score line printed by the solution never reaches the judge's output, if you run the
  solution with `load_solution` or `run_solution`. A verifier that starts or imports it in
  another way has to capture what it prints, and to give a verdict for every answer.
- Patching the verifier at runtime has no effect.

## Verifier shapes

Detected by parsing, or set explicitly with `verifier_mode`:

- `script`: has a `__main__` block that prints protocol JSON.
- `verify_function`: defines `verify(solution_path, test_cases_path=None)`.
- `body` (the example above): the body of that function.

Only a `script` gives its result by printing it; the other two return it. If the source shows
that one can't give a result, as when it only prints its verdict, the run has no verdict
(`verifier_error`). Where that can't be told, as with an import of a package or of a file of your
own, and in a [session](../environments/sessions.md), the solution gets a judged 0, as a wrong one
does after `if ok: return 1.0`. Both errors say what to write.

Return a float, bool or dict; the wrapper turns it into the protocol. Say in a dict
whether the answer passed, as in `return {'score': score, 'passed': score > 0.999999}`:
added-up weights such as 0.7, 0.2 and 0.1 can give a little less than 1. A dict without
`passed` counts as passed with full marks only, but a float from 0.5 on. `deepgym check`
and `deepgym qa` fail both: such a dict lacks `passed`, and a float brings no `cases`.

numpy's numbers and bools count as Python's own, and so do a `Fraction` and a `Decimal` as the
score. Compare arrays with `np.array_equal(got, want)`: `(got == want).all()` is also true for
some of another shape, such as one number where three equal ones are wanted.

A dict with `passed` and no `score` gives 1 or 0. If it also has `reward_components` or any key that
DeepGym doesn't know, such as `reward` or `message`, or if it has neither of the two, the score is 0
and the `output` of the result says what to return.

Any other return value, a `passed` or `truncated` that isn't a bool, or a NaN, infinite or
out-of-range score is never reward: it is a verifier error (exit 2), or a judged 0
(`solution_error`) once the solution's output is in play. `from __future__` imports are fine in
any mode.

Give full marks only for as many right results as you have inputs, as in
`sum(ok is True for ok in results) == len(inputs)`. Don't compare with `len(results)`, and don't
just look for wrong ones: if a call fails in a thread, or in `__getitem__` or a property of a
class of your own, your verifier may see no error, only fewer results. And let nothing stand in
for a missing result: no default, as in `get(case, True)`, and no `True` from before the call.

Shared helper code goes in `support_files` (name to content). These files sit next to the
verifier, are importable by it, and are hidden from the solution. In a registry env, list
paths in `metadata.json`, for example `"support_files": ["../_shared/scoring.py", "repo"]`.

- A path to a file places it next to the verifier under its own name: `scoring.py` here.
- A path to a folder places every file under it at its path below that folder:
  `repo/pkg/__init__.py` at `pkg/__init__.py` and `repo/pkg/sub/__init__.py` at
  `pkg/sub/__init__.py`. `__pycache__`, `.git` and `.DS_Store` are left out.

Two files can't take the same place, so list the folder when two files share a name.
Support files are read as UTF-8 text, so keep other files out of a listed folder.

In a sandbox the files of a gym come at almost the same time, as with `git clone`, so `make` can't
tell which is newer. If a generated file has to be built anew, leave it out of the gym, or let the
verifier delete it first. If it has to stay as it is, let the verifier `touch` it first.

## Output protocol

Verifiers print JSON to stdout:

```json
{
  "schema_version": "1.0",
  "score": 0.85,
  "passed": true,
  "details": "12/14 tests passed",
  "cases": [
    {"id": "test_0", "passed": true, "score": 1.0, "input_summary": "text='1,234.50 USD'"},
    {"id": "test_1", "passed": false, "score": 0.0, "error": "expected 98.6, got 98.0"}
  ],
  "seed": 42
}
```

- `score` is in [0, 1], and `passed` is true or false. A script has to print both. Don't print the
  number of right cases for `passed`: 1 counts as true, which `deepgym check` and `deepgym qa`
  remark on, and 2 is an error. Optional fields: `reward_components` (shaped rewards such as
  `{"correctness": 0.8}`), `metrics`, `truncated` and `error_type`.
- The last JSON line that a script itself prints is its verdict, whatever a server or the
  solution prints. Print it with Python's own `print` or `sys.stdout`, for every answer, as the
  last thing the script does. If a script that has read or run the solution ends without it, that
  is a judged 0 (`solution_error`). A `verify` function or a body returns its result instead.
- If DeepGym sees no such line from your script, and can't be sure that the last JSON line of all
  is the solution's, that line counts, and `RunResult.stderr` says so. That is often the case, for
  example if a package that your script imports, or another program that it starts, can have printed
  the line, or if it sets an audit hook or a trace function. Then capture what the solution prints,
  and give a server that logs in JSON `stdout=subprocess.DEVNULL` or a file. Do so too if the
  `python3` of your image is not CPython but PyPy, for example: there the last JSON line of all is
  always the verdict.
- `cases` tells you which tests passed and failed, so your training loop gets a denser
  signal than 0 or 1. A failed case without an explicit `score` counts 0.
- Exit codes back the result: 0 passed, 1 failed (it keeps its partial score but can't
  claim a pass), 2 verifier error. Any other exit (killed by a signal, say) has no
  verdict, whatever it printed first.
- An uncaught exception overrides anything printed before it, in every verifier shape:
  before the solution's output is in play it is a verifier error with no verdict (such
  as `runtime_error`), after it a judged 0 (`solution_error`).
- A printed `score` that is NaN, infinite, outside [0, 1] or a whole number too large for
  a float, an `error_type` of `invalid_score`, or a last JSON line Python can't read (nested
  too deep, say) follows the same rule: no verdict before the solution's output is in
  play, a judged 0 (`solution_error`) after.
- `details`, and in a case `id`, `error` and the three summaries, are text. Any other value there
  is kept as its `str()`, but an `error` that is `False`, 0 or empty counts as none. Put structured
  data in `metrics`: what JSON has no kind for, such as a set or a date that a function returns in
  it, is kept as text too.
- `deepgym screen` grades each task's untouched start state first and stops a task whose verifier
  fails there ([Screen tasks](../screen.md#grade-the-start-state-first)).
- Only stdout counts, so a JSON line on stderr can't replace the verdict; stderr is kept
  in `RunResult.stderr`.

A verifier that returns a float or bool is wrapped into this format automatically.
