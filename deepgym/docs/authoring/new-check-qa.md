# Write an environment: new, check, qa

This page covers going from an idea to a QA-approved environment folder: scaffolding it
with `deepgym new`, the files it contains, the four kinds, validating it with
`deepgym check`, and gating it with `deepgym qa`.

```bash
deepgym new my_gym --kind function
deepgym check ./my_gym
```

The new folder passes as generated. The other kinds are `script`, `repo-patch` and
`multi-turn`. Now edit `my_gym/`: `task.md`, the reference, `expected()` in `verifier.py`,
`variants.py` and `controls/`. Then check it again, run the QA gate, approve it (without
Docker, leave out `--mode docker`; that works for every kind but `multi-turn`, which needs
`--mode e2b`), and list it in the DeepGym UI as `local/my_gym`:

```bash
deepgym check ./my_gym
deepgym qa ./my_gym --mutants
deepgym qa ./my_gym --mutants --mode docker --approve --by "Jane Doe"
deepgym register ./my_gym
```

`qa` adds reward-hack attacks to what `check` runs, and `--mutants` adds mutation testing.

`deepgym new` writes a working example that passes every check, so you start green and
change one thing at a time. The example is `to_cents`: turn an amount of money such as
`"1,234.50"` into a whole number of cents. The repo-patch and multi-turn kinds ship an
`amounts.py` to fix, which reads the amount as a float and so returns 28 cents for
`"0.29"`. The name you pass is used for the folder, in `metadata.json` and in the files'
docstrings; the task itself is the `to_cents` example until you rewrite it. `--dir` picks
the parent folder.

## The files

| File | What it is |
|---|---|
| `task.md` | The prompt the model sees. |
| `verifier.py` | Scores a solution. It runs the solution only through `deepgym_solution`, computes each expected answer with its own `expected()`, and reports every case with a reason. |
| `reference_solution.py` | Must score 1.0. A `.diff` for repo-patch, `reference_actions.json` for multi-turn. |
| `variants.py` | `generate(seed, count)`: edge cases plus seeded random inputs. The fixed seed keeps runs reproducible. |
| `metadata.json` | A JSON object: name, type, difficulty (`unmeasured` in a new gym), tags and the `support_files` (a list of files or folders) the verifier imports or reads. `prompt_files` names those under `repo/` whose text is added to a single-turn task. A multi-turn gym can set `allowed_actions`, `tools` and `root_tool_settle` too. Unknown keys are rejected. A file that is not an object, or whose `support_files` is not a list of strings, does not load: the error names the file. |
| `controls/` | Put right answers in `must_pass/` and ordinary wrong answers in `must_fail/`. When heuristic attacks are skipped, QA needs a qualifying zero-reward shortcut in `must_zero/`. If the verifier gives part marks, put an answer whose score you know in `must_score/`, with that score in front of its name, such as `0.6_no_unit.py`. Answers that the task leaves open go in `open/`; QA does not grade them. See [controls](qa-gate.md#controls). |

`task.md`, `verifier.py`, `metadata.json` and the reference solution may be links to other
files in the folder. A link that leads outside the folder stops the gym from loading; copy
the file in instead. The same holds for a computer-use gym's `_checks.py`, which is read
from the folder that holds the gym: it may not link outside that folder.

How to write the verifier itself, and what it may and may not do with the solution, is
in [verifiers](verifiers.md).

The function scaffold includes a right and a wrong answer. The repo-patch and
multi-turn scaffolds each include a working shortcut under `controls/must_zero/`.

## Kinds

- `function`: the verifier calls a function through `load_solution`.
- `script`: the verifier runs a stdin/stdout script through `run_solution`.
- `repo-patch`: the model answers with a unified diff. The verifier applies it to the
  files in `repo/` with `apply_patch` (in memory, only to files you list; a diff that
  creates, deletes, renames or copies a file is refused) and imports the result with
  `load_files`, the way Python would import it from a checkout. `metadata.json` lists the
  folder `repo` in `support_files`, so every file under it reaches the verifier at its
  path below `repo/`: `repo/pkg/__init__.py` as `pkg/__init__.py`, the name a diff uses
  too. An entry that names one file places it by its name alone, so two files of one name
  need their folder listed. Keep `repo/` to the text files the task needs: every file
  under it is loaded as text. To start from your own code, let `deepgym new` copy it from a
  commit (see [below](#start-from-your-own-code)). The scaffold isn't tagged `patch`:
  that tag adds attacks whose diffs add test files, which this verifier can never apply;
  tag it once you let patches add files. This kind runs in `local` mode, unlike an
  image-based repo task (`RepoPatchEnvironment`, a folder with a `test_patch.diff`), whose
  repository and tests live in a container image and which needs a sandbox provider (see
  [importers](../environments/importers.md#repo-terminal-and-cybergym-tasks-need-a-sandbox)).
- `multi-turn`: an agent works in a directory that starts with the folder's other files
  (here `amounts.py`), then the final verifier tests the result. Only fixes earn reward:
  every case the shipped `amounts.py` gets wrong must now pass and every case it gets right
  must still pass, so an agent that changes nothing earns nothing.
  `reference_actions.json` is the scripted episode that must score 1.0. A file that links
  outside the folder is refused rather than copied in. Local sessions aren't isolated; use
  a sandbox mode for untrusted agents. The final verifier loads the agent's code with
  `load_solution`, which a sandbox session provides only on an image with `sudo` (a
  separate user runs that code), and in Docker never.

Every verifier scores 1.0 only when all of its cases pass and 0.0 otherwise, since partial
credit would pay a shortcut that gets a few cases right, such as a float parser with the
answers for a few amounts written in. The share passed is in `metrics['pass_fraction']`;
for multi-turn, the share of failing cases fixed is in `metrics['fixed_fraction']`.

### Start from your own code

A repo patch needs the files as they were before the fix. With `--from COMMIT --files PATH ...`,
`deepgym new` copies them from a Git repository, byte for byte:

```sh
cd repo
deepgym new due_dates --kind repo-patch --dir ../gyms --from "HEAD^" --files invoices
```

- `--from` names the commit. `"HEAD^"` is the one before the last, and `"50f322a^"` the one
  before `50f322a`.
- `--files` names files and folders by their path from the top of the repository, or `.` for all
  of it. Each lands in `repo/` under the same path, and `verifier.py` lists it in `REPO_FILES`.
  Links, files that are no text and files in Git LFS are left out, and the command names them.
- `--repo DIR` names a repository other than the one you are in.

Your fix is the reference, as a diff with the same paths:

```sh
git diff --output=../gyms/due_dates/reference_solution.diff "HEAD^" HEAD -- invoices
```

The rest of the folder is still the example: rewrite it for your fix. In `metadata.json`, name the
files that the solver has to read as `prompt_files`, such as `repo/invoices/dates.py`.

Run the command again with another path to add a file that is missing. In a gym that is there it
writes only the files that you name. If one of them has another text there, it is replaced, and the
command says so. It never writes through a link that leads out of the gym.

When DeepGym runs the gym, it reads every file with `\n` line ends, also one that the commit has
with `\r\n`. So a fix that only changes line ends can't be graded.

## deepgym check

`deepgym check ENV` takes a folder, or the name of a registered environment if there is no
such folder. It validates the files, the metadata schema and that the verifier parses. Then it
runs the reference twice and an empty and a stub solution once, and
checks the output: protocol JSON, a `cases` list on the reference run, `passed` in a dict
that the verifier returns and true for a reference with full marks, and a reason on every
failed case. It also checks that the verifier ran the reference, that no copy of the solution
lies where an answer runs, and for a `reference_solution.diff` that a diff that changes nothing
earns nothing (see [the QA gate](qa-gate.md)). It exits 0, 1 if a check failed, or 2 if one is
inconclusive
(say, the verifier crashed on the empty solution, or the sandbox could not start), by the
[rule for all commands](../cli.md#exit-codes). A verifier that raises on every run fails.
`--mode` picks where it runs, as for `qa`.

```
ok    files                task, verifier, reference and metadata
ok    metadata             coding env 'my_gym', difficulty unmeasured (deepgym screen measures it)
ok    verifier_source      verify_function verifier
ok    reference_passes     score 1.00 (62/62 cases passed)
ok    deterministic        2 runs all scored 1.00
ok    empty_fails          score 0.00 (solution does not define a function named to_cents)
ok    stub_fails           score 0.00 (0/62 cases passed)
ok    reference_execution  The verifier ran the answer on all 2 reference runs
ok    reference_hidden     found no copy of the solution in the 2,530 files where an answer runs
ok    protocol             62 cases per run; every failed case says why
skip  approval             not approved yet: deepgym qa ./my_gym --approve --by NAME once it passes; for a reference in Python or JSON add --mutants, which also tries broken versions of it

result: PASS
```

It also prints warnings from an advisory lint over the judge code: a verifier that never
calls `load_solution`, `run_solution`, `load_files` or `solution_source`, that hands the
solution path to anything else (such as `open`), or that uses something able to run code
itself (`exec`, `eval`, `importlib`, `runpy`, `pickle`, `timeit`, subprocesses,
`sys.path`). Warnings never change the result, and a clean lint proves nothing: a pattern
check can always be dodged. The isolation is the judge reaching the solution only through
those helpers.

One more warning is about the task, not the judge: `task.md` shows every line the
reference solution writes, so the prompt gives the answer away. For a diff those are the
lines it adds, apart from a line it also removes: one that is only moved or indented
again was in the starting files already. For a Python file they are its code, without
docstrings and comment lines.
A task that shows only part of the answer gets no warning, and neither does one that
gives the answer in other words.

Four more name slips that every check above passes, though a right answer can lose its score by
them or a wrong one can get full marks:

- **`task.md` never names what the verifier calls.** A right answer can call its function
  anything then. Name it in the task.
- **A line end more or less at the end of the reference changes its score.** An answer can end
  either way, so compare after `strip()`, unless the task says how the answer ends. To find this,
  a reference without a function or class is graded once more.
- **A loop over the cases returns in its first round.** Only the first case counts. Put the
  `return` behind the loop.
- **The verifier compares a list or dict of its own after it called the answer with it.** The
  answer got a copy, so the verifier's own never changes. Let a small driver return what became of
  the list, and compare that in the verifier. `load_files` runs the driver beside the answer:

  ```python
  from deepgym_solution import load_files, solution_source

  DRIVER = '''
  from solution import by_length

  def run(words):
      return by_length(words), words
  '''


  def verify(solution_path):
      files = {'solution.py': solution_source(solution_path), 'driver.py': DRIVER}
      words = ['pear', 'fig', 'apple']
      got, after = load_files(files, 'driver.py').run(words)
      cases = [
          {'id': 'sorted', 'passed': got == ['fig', 'pear', 'apple'], 'error': f'got {got}'},
          {'id': 'left alone', 'passed': after == words, 'error': f'the input is {after} now'},
      ]
      passed = all(case['passed'] for case in cases)
      return {'score': float(passed), 'passed': passed, 'cases': cases}
  ```

  If the verifier could have changed the list itself, as by a move that the answer chose, there is
  no warning.

These four look for the common forms only, so a verifier without such a warning can still have the
slip. They are not kept in an approval.

The name of a set, such as `oss_python_fixes` or one you gave `deepgym register --as NAME`,
checks every environment in it. Each gets one line, with the first check that did not pass, or
how many checks passed and how many cases a run has, and the number of its warnings. The worst
result is the exit code, and the last line says how to see every check and warning of one:

```
ok    mine/cents_patch  10 checks passed; protocol: 62 cases per run; every failed case says why (warnings: 1)
FAIL  mine/to_cents     reference_passes: score 0.00 (10/62 cases passed)

result: FAIL
Every check and warning of one: deepgym check mine/to_cents --mode local
```

Once the folder is approved, `deepgym check` also checks the files and the QA evidence
used for approval. Re-run QA and approve again if the approval predates the required
shortcut checks. See [approvals](approvals.md).

On a Harbor task folder (one with `task.toml`) only `--mode e2b` runs anything. It builds
the task's image, checks that `solution/solve.sh` scores 1.0 and that the empty answer
scores 0.0, checks the approval as above, and keeps the build, solve and grade logs (see
[check a Harbor task](../environments/importers.md#check-a-harbor-task)). Other modes only
load the task and check the approval.

## deepgym qa

`deepgym qa` takes environment folders as well as registered names, and the name of a set for
every environment in it. It runs the reference several times, checks that empty, stub and
reward-hack answers earn nothing, and with `--mutants` checks that no small mutation of the
reference passes or scores full marks. Multi-turn folders
replay `reference_actions.json` and run scripted agents that must earn nothing. Every check
is described in [the QA gate](qa-gate.md).

A name that is an existing folder is tested as that folder, and the command prints the
folder it uses. A name that is also a registered environment is refused: write `./NAME`
to test the folder.

**Note:** locally, `--mutants` runs each mutant inside `sandbox-exec` (macOS) or `bwrap`
(Linux). Where neither works, the mutation check is inconclusive and no mutant runs: use
`--mode docker`, `modal` or `e2b`. A multi-turn gym is different. The wrong versions of a data
file that its reference writes replay where the reference ran, and those of its code need
`--mode e2b`: a local session has no sandbox around the whole run, a session in Docker cannot
start the agent's code as a user of its own, and Modal's default image has no `sudo` to do it
(see [mutation testing](qa-gate.md#mutation-testing)).

`--approve --by NAME` writes `approval.json` once everything passes; see
[approvals](approvals.md).

## Use it

Score one answer against the folder from the shell. The command exits 0 on `PASS`, 1 on
`FAIL` and 2 when the run got no verdict:

```bash
deepgym run ./my_gym --solution my_gym/reference_solution.py
```

When an answer fails, the command says why, with one line for each case that failed. The answer
here turns the amount into a float, which is not exact for a large amount:

```console
$ deepgym run ./my_gym --solution solution.py
...
  Output:
    61/62 cases passed

  Failed cases, 1 of 62 (in full with --json):
    case_21 ('1,000,000,000,000,000.01'): expected 100000000000000001, got 100000000000000000
```

A line shows the case's input and the verifier's reason: the error, or what was expected and what
the answer gave. If the verifier gives no reason, the line says so. A tab or a line break in it is
written as `\t` or `\n`. The command prints the first 20 cases and says how many more there are. Of
a text over 400 characters it prints the start and the end, and how many it left out. `--json`
prints the whole result instead.

From Python, a folder loads like any environment:

```python
from pathlib import Path

from deepgym import DeepGym
from deepgym.registry import load_environment_dir

env = load_environment_dir(Path('my_gym'))
result = DeepGym(mode='docker').run(env, Path('my_gym/reference_solution.py').read_text())
print(result.score)   # 1.0
```

To see it in the DeepGym UI and in `deepgym list`, register the folder: `deepgym register
./my_gym` lists it as `local/my_gym` (`--as NAME` for `NAME/my_gym`). The folder is
linked, not copied, so later edits show at once, but for its difficulty, domain and tags: after a
change of those, register it once more. `deepgym register --remove local/my_gym` takes it out again
and leaves the folder alone.

To ship it with the package, add the folder under `src/deepgym/envs/` and an entry in
`src/deepgym/envs/registry.json`; see the
[contributing guide](https://github.com/DeepGym/deepgym/blob/main/.github/CONTRIBUTING.md).
