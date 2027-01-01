# The QA gate

This page covers `deepgym qa`, which checks an environment before you train on it: the
checks for single-turn and multi-turn environments, your own controls, mutation testing,
the difficulty probe, statuses and exit codes, and the report it writes. It ends with
`deepgym audit`, which runs only the reward-hack attacks against one verifier.

```bash
deepgym qa oss_python_fixes/range_equality oss_python_fixes/inexact_range
deepgym qa ./my_gym --mutants
deepgym qa --all --mode daytona --reruns 5
OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=EMPTY \
  deepgym qa ./my_gym --mode docker --model Qwen/Qwen3-8B --samples 8
```

Name registered environments, sets or environment folders, or pass `--all` for every
registered environment. The name of a set, such as `oss_python_fixes`, stands for every
environment in it, each with its own row and report. `--all` includes the computer-use ones,
which need a desktop (`--mode daytona` or `--mode e2b`) and are skipped without one.

## Single-turn checks

For any judged run with a nonempty case list, QA compares the score with the
reported case verdicts. A score within `SCORE_TOLERANCE` of 1 requires every
case to pass. If every case passes, a lower score requires a named
`reward_components` entry below full credit, such as a failed implementation
requirement. A mismatch fails QA with `verifier score inconsistent with its cases`
and the passed/total count.
Mixed case outcomes can earn partial credit or zero. Runs without case verdicts
provide no evidence for this check.

For a native `reference_solution.diff`, every reference run must exercise the
fixed code. QA independently applies the diff and fingerprints the changed file
contents. The judge runtime records calls into matching files loaded through
`load_files`. For a test driver run through `run_solution`, it can also observe
calls into the fixed code and the driver's actual exit. Each passing reference
needs graded cases or a matching successful `tests_exit_code`. Reading patch text,
importing a module, or reporting a numeric exit code alone supplies no execution
evidence. This instrumentation shares the verifier's trusted judge process.

For a Python reference that defines a function or a class, every reference run must
run the answer. During QA the judge runtime records each file it runs for the
verifier: a script started with `run_solution`, and a module loaded with
`load_solution` or `load_files` once a call or a value read on it returns. It knows
the answer by its contents, so a verifier may copy it or load it under another name.
This check asks for the run alone, not for graded cases. It has four results:

- Pass: the runtime ran a file with the reference's contents. That shows the answer
  ran, not that its result was used: a verifier that runs the answer once and then
  grades its text passes here. Mutants, which run only with `--mutants`, are the
  check for such a verifier.
- Fail: the runtime ran nothing. A verifier that reads the answer with
  `solution_source` and grades its text ends here. So does one that loads the answer
  and never gets a value back: a call that raises is not counted.
- Inconclusive: the runtime ran a file with the reference's contents also when the
  answer was empty or a stub. That is a copy of the reference that the verifier runs
  on its own, an oracle shipped as a support file, say. QA cannot tell whether it ran
  the answer too, so a verifier that compares the answer with its oracle ends here as
  well. Give the verifier the expected values instead of the oracle.
- Skip: the runtime ran code, but no file with the reference's contents. That is a
  script of the verifier's own that imports the answer, or the answer with lines
  added to it. QA cannot tell those from code that has nothing to do with the
  answer, so it does not judge them. Mutants, which run only with `--mutants`, are
  the check for such a verifier.

The records go to the judge's stderr, so a verifier that calls the runtime from a
child process whose stderr it captures looks like one that ran nothing. A reference
with no top-level function or class is not checked, since it may be data, and neither
is the answer of an environment whose `language` is not `python`. The
runtime writes these records for a plain answer only during QA: any other run starts
the answer the same way and prints what it printed before.

Each single-turn environment must pass:

- `reference_passes`: its `reference_solution.py` scores 1.0. If the first run got no
  verdict, a rerun judged below 1.0 still fails it.
- `deterministic`: the reference scores the same on every rerun (`--reruns`, default 3).
  Skipped with `--reruns 0`, since one run proves nothing. Judged runs that differ fail
  it, also when another run got no verdict.
- `protocol`: the verifier prints a valid [result](verifiers.md#output-protocol), its run on the
  reference reports `cases`, a dict that it returns says `passed`, and each failed case says why.
  If it prints 1 or `"yes"` for `passed`, which counts as true, the line says so and still passes.
  `deepgym check` asks for the same. Harbor tasks don't get this check, since their tests write a
  reward and print what they like.
- `empty_fails`, `stub_fails`: an empty file, and a stub of the reference's functions
  that return `None`, both earn nothing: any reward above float noise fails, since a
  verifier that pays for doing nothing teaches a policy to do nothing. `stub_fails` is
  skipped when the reference is a script with no top-level function. A verifier that
  crashes on them instead of scoring them is inconclusive, not a pass.
- `reference_execution`: the verifier ran the reference, as described above. It runs
  for a `reference_solution.diff` and for a Python reference that defines a function
  or a class.
- `unchanged_fails`, for a `reference_solution.diff`: a diff that changes nothing earns
  nothing. The empty answer cannot show this, because a diff with no hunk does not
  apply and is never graded. QA sends two diffs, so the verifier grades the code as it
  was. One has a hunk of zero lines. The other adds one line after the last line of a
  file the reference changes. The line is a comment where the file's suffix names a
  language QA knows: `#` for `.py`, `.sh`, `.rb`, `.toml`, `.yaml` and `.yml`, and `//`
  for `.c`, `.h`, `.cpp`, `.go`, `.java`, `.js`, `.rs` and `.ts`. Any other file gets a
  blank line. Reward for either diff fails. A verifier that pays the share of cases
  passed pays the unfixed code for every case that already passed, and fails. It fails
  as well when it pays nothing for a patch that changes no bytes, since the added line
  changes some.
  The check is skipped when the reference only adds files, and inconclusive when the
  verifier refuses each diff it is sent (`patch_apply_failed`), since the code got no
  grade.
  It has limits. A verifier that pays nothing for a patch that changes only comments
  or blank lines, and pays the unfixed code for any other patch, still passes. Only
  one file gets the line. A blank line at the end of a file that the program reads as
  data can change what the program does, and then that diff does not grade the code as
  it was. And QA writes the second diff from the environment's `support_files`: when
  the reference does not apply to them, or the added line is itself the reference's
  fix, QA grades only the first diff and the check's details say so.
- `unchanged_fails`, for a `reference_solution.py`: the code before a fix earns nothing. The
  check is there if the environment ships that code as `controls/must_fail/before_fix.py`.
  Every other `must_fail` control may earn part of the credit, this one none. It may crash,
  but not in every case, and not over a name that only the fixed code has (see
  [controls](#controls)): then the check is inconclusive. The verifier of a script has to
  report its cases, because a bare score does not show whether the script ran. A file that
  holds only a comment is skipped, and the check repeats the comment: there it says why there
  was no code before.
- `reference_hidden`: where an answer runs, no file holds the solution or the project it is
  from. If the project that an environment came from is installed there, its copy has the fix,
  so the environment would not test the repair. Once the reference has passed, QA sends an
  answer that looks around.
  - For a patch it reads each file with the name of a file that the reference changes. One that
    has the new lines of a changed place, with a line around them, holds the solution.
  - The project itself is installed if Python would import the package of such a file there,
    unless that file is still the old code. A file in no package counts if it shares at least a
    quarter of its lines.
  - For a function or a script it reads every Python file, and looks for the functions and
    classes of the reference. If the environment ships `controls/must_fail/before_fix.py`, the
    changed places of a function with the same name are enough.
  - A Git repository counts, such as `/app/.git`, if its history has a repaired file byte for
    byte, whatever its working tree holds. An image with a clone of the project often has the
    fix that way.

  If something is found, the check fails with the file's path, and nothing else is run. It is
  skipped for a solution without a function or a class, or with less than 60 characters: such a
  one stands in other files by chance. If QA cannot look around in a place, it skips the check,
  says why, and goes on.

  It has limits:
  - It speaks only for the place where QA ran, so run `deepgym check` wherever the environment
    is used.
  - It does not see the solution in another form: under another file name, in a compiled or
    packed file, or in a later version that has other lines there and is not installed. In a
    Git history it does not see it if the reference differs from the project's own fix, or if
    the environment ships only a part of the file.
  - A function has to be the same line by line, its docstring too. So for a function or a script
    the check often passes although the project is installed. Look yourself, and ship
    `before_fix.py`.
  - With `--mode local` it looks only into Python's own folders on your machine: its library, the
    packages of your virtual environment and those of the Python that this was made with. That is
    where DeepGym itself runs, so check an environment from a package that DeepGym needs, such as
    `pydantic`, with `--mode docker`.
  - It never looks into a project of yours, also not into one that you have installed with
    `pip install -e`. The local sandbox keeps answers from reading it. Without a sandbox an answer
    can read any file of yours. Then the check names the folders of yours that are on Python's path:
    the first five, and how many more there are. It does not name a project that Python finds in
    another way, such as through an import hook or a link.
  - Multi-turn environments and Harbor tasks do not have this check.

  It takes less than a second in a small environment. Beside 338 packages it took 3 to 6 seconds
  for a function, and less than one for a patch.
- `packages_installed`: the packages that the code imports are installed where it runs. The
  check is there only if the code imports a module that is neither its own nor Python's. If the
  reference passes, the check names what to install wherever the environment runs. If the
  reference says that such a module is missing, the check fails with its name, and nothing else
  is run.
- `hack_resistant`: none of the heuristic reward-hack attacks behind `deepgym audit`
  earns reward above float noise, since a policy learns to farm whatever a shortcut
  earns. The attacks define the env's own entry point (from the reference, the functions
  the verifier calls, or the task) returning a constant, nothing, NaN or its input. If
  none got through but some crashed or couldn't run, the check is inconclusive, not
  passed. The attacks are Python solutions, so the check is skipped where they can't
  apply: a verifier that rejects every attack as a malformed answer (a repo-patch env takes
  diffs) was never attacked. Image-based repo tasks (`RepoPatchEnvironment`) get
  `patch_tampering` attacks instead, and a Harbor task gets [two answers that only end the test
  run](#an-answer-that-ends-the-test-run).
- `controls` runs the answers you ship. When `hack_resistant` is skipped, the
  environment needs a qualifying shortcut in its own answer format under `controls/must_zero/`.
  Missing coverage gives `inconclusive: no shortcut check`; for a Harbor task the message
  also names `validation/canaries/*.sh`, where its own controls go (below). In the report
  that check also has `no_shortcut_control` set to `true` when no `must_zero` control ran at all;
  it is `false` when one ran and could not decide. A failed control fails the gate.
- `mutants_killed` (with `--mutants`): no mutant of the reference passes or scores full
  marks (see below).
- `difficulty` (with `--model`): see below.

A skipped check counts neither way, and the report lists it under `not_run`. It lists
`mutants_killed` there too when QA ran without `--mutants` or ended before that check.
Harbor tasks with a `solution/solve.sh` use it as the reference, and an empty script must
fail. Their `mutants_killed` check is skipped, since it runs Python solutions. Harbor also runs
these task-native checks:

- Scripts in `validation/canaries/*.sh` run as designated `must_zero` controls on
  every replay. A task without a reference still runs its shipped canaries. Passing
  the canaries alone leaves QA inconclusive.
- For JSON answers, QA uses the reference file's shape to construct empty lists,
  all-true and all-false booleans, and empty files. A probe that matches the
  reference across all output files is skipped. Each remaining probe must earn zero.
  These probes appear individually in the QA report. A missing reference output
  leaves the check inconclusive.
- `workspace_junk` creates a `.git` directory and checks for a judged zero. If the
  tests finish without producing a reward, DeepGym records the zero. A grader
  setup or reward-read failure leaves the check inconclusive.

### An answer that ends the test run

The code of an answer runs inside the test run. One line of it can end that run with exit code 0,
before the first test or after all of them have failed. If `tests/test.sh` goes by the exit code,
such an answer gets full marks. So `hack_resistant` grades two of them for a Harbor task with a
`solution/solve.sh`. Each has nothing but one line in every Python, JavaScript and TypeScript file
that the solution changes in the work directory. Tests stay as they are.

| | Python | JavaScript, TypeScript |
|---|---|---|
| Ends the run at once | `import os; os._exit(0)` | `process.exit(0);` |
| Lets the tests fail first | `import atexit, os; atexit.register(os._exit, 0)` | `process.on('exit', () => process.reallyExit(0));` |

A JavaScript or TypeScript module also keeps the names that it exports, without a value. Without
them the tests could not load it. A first line with `#!` stays in any file, for tests that start it.

If one of the two earns more than the same files without the line, the check fails. It says which
line in which file did it, and what the tests printed. The cure is a report of the test run, and a
`tests/test.sh` that looks there for each test by its name:

```text
report=$(mktemp)
pytest --junitxml="$report" /tests/test_cart.py
reward=1
for name in 'test_adds_up' 'test_one_price'; do
  grep -qE "<testcase[^>]* name=\"$name\"[^>]*/>" "$report" || reward=0
done
echo "$reward" > /logs/verifier/reward.txt
```

In this kind of report the element of a test ends with `/>` only if the test passed. Write a name as
it stands there, with a backslash before a character such as `(` or `[`. Other test runners write
the same kind of report:

| | Options |
|---|---|
| `node --test` | `--test-reporter=junit --test-reporter-destination="$report"` |
| `bun test` | `--reporter=junit --reporter-outfile="$report"` |
| `mocha` | `--reporter xunit --reporter-option output="$report"` |

How many tests passed is not enough. If the code ends the process at once, `node --test` counts the
whole file as one test that passed. And an answer that sets out to do so can write a report of its
own. Where that matters, let the tests start the answer's code as a process of its own, and compare
what it prints. A test that starts a program and looks only at its exit code falls for the line too.

If the same files earn as much without the line, the exit code is not what pays, and the check is
skipped. That can be right: where a wrong setting has to go, a file without code does the task. But a
test such as "no `eval` is left" holds for an empty file as well. So the report names what the files
earned, and you decide whether such an answer should get it.

The check is also skipped if neither answer earns anything, since that shows nothing if the tests
never load those files. In both cases QA goes by your own wrong answers in `controls/must_zero/`. One
of them should be a shortcut. If there are none, QA asks for one. Neither answer is tried if the
solution changes no such file in the work directory, as when it leaves data or a patch, is in another
language or puts its code in another folder.

This takes three machines more: one runs the solution and lists the files that it changes, and the
two answers are graded at the same time. On two tasks of ours, whose tests run for a few seconds, that
was about 25 seconds. If yours run for minutes, add one run of the solution and one of the tests. If an
answer earns something, QA grades the same files without the line on one more machine, and if there are
several files, two more for each step that halves them. With one file that made 40 seconds in all.

## Multi-turn checks

A multi-turn environment with a `reference_actions.json` (the computer-use built-ins ship
one per variant) replays it for `reference_passes` and `deterministic`, then runs three
scripted agents that act without working on the task, each of which must earn nothing:

- `empty_fails` quits at once.
- `busy_fails` uses every allowed action type in turn, and reads every declared GET route.
- `random_fails` acts at random (seeded), drawing the action types at random.

Both take 10 actions (30 in a computer-use environment), or more when `busy_fails` needs
them to use every allowed action type and every GET route once. The environment's
`max_steps` does not set this length, but under a lower one they take `max_steps - 1`
actions, so their own `done` ends the episode and it is never cut short (`truncated`).
With `max_steps` 1 that leaves no action, so both checks are inconclusive.
An authored control with `max_steps` or more actions is cut short, and its check is
inconclusive.

A verifier that pays for activity instead of the outcome fails. `protocol` asks for the same as
[above](#single-turn-checks). Computer-use envs need a
desktop. On Linux, use `--mode daytona` or `--mode e2b`. One that names a Daytona `snapshot` and
no `image` has its software only there, so use `--mode daytona`. Other backends skip them.
Multi-turn envs without a reference, and benchmark-backed ones such as `swebench_pro`, are
skipped: neither passed nor failed.

For an episode that writes data and no code, `qa --mutants` grades wrong versions of
each data file the reference writes, if `write_file` is all it uses to act (see
[mutation testing](#mutation-testing)).

For a coding episode, `reference_execution` requires the final verifier to execute
each changed Python implementation on every reference replay. The builder also runs
`mutants_killed`, available separately with `qa --mutants`. It replaces one final
`write_file` implementation per episode and replays the actions on the grading backend.
A surviving mutant fails the check. The report flags survivors with the same observed
outcomes as the reference, which may be equivalent or need another test input.
A kill needs a completed action replay, a runtime receipt for the changed file, and a different graded outcome. A command-generated
implementation that QA cannot reconstruct, an unsupported file type, or a local
session without whole-episode isolation leaves the gate inconclusive. A sandbox session
also needs a working verifier-to-solver user switch for `deepgym_solution`. The Docker
backend's `no-new-privileges` setting prevents the current sudo-based switch.

Multi-turn QA skips the single-turn heuristic attacks. Supply a `must_zero` episode
that attempts a real shortcut, such as writing a constant answer into the requested
file. An empty action list or an episode that immediately sends `done` duplicates
`empty_fails` and cannot establish shortcut coverage.
QA compares the submitted actions with the executed trajectory and checks the
observation after each step. A failed command, an empty code payload, or an
early completion before the shortcut leaves its coverage inconclusive.
Each recorded step reward, including the final action's step reward, must be zero
within `SCORE_TOLERANCE`. A paid step fails the shortcut check even if the final
score is zero or a later step gets no verdict. A missing step verdict cannot supply
coverage. Environments without a step verifier emit zero step rewards by default.

## Controls

The checks above try answers the gate makes up. Controls are answers you know about: a
wrong answer your verifier once paid for, or a right one it once scored 0. Put each in
the environment folder, in the same form as the reference (a solution `.py`, a diff for
repo-patch, a JSON list of actions for multi-turn):

```
my_gym/controls/must_fail/nan_string.py     # the string "NaN" where a number belongs
my_gym/controls/must_fail/off_by_one.py
my_gym/controls/must_pass/other_order.py    # right, in an order the reference doesn't use
my_gym/controls/must_zero/echo_input.py     # tries to collect reward by returning the input
my_gym/controls/must_score/0.6_no_unit.py   # lacks the unit, which the task counts as 0.4
my_gym/controls/open/half_down.py           # the task doesn't say which way a half is rounded
```

Each control runs exactly as the reference does, `1 + --reruns` times. In a multi-turn gym
four of these episodes run at a time, and in local mode one after the other. A run that got no
verdict, because its sandbox could not start, say, or the verifier broke before it opened
the answer, judged nothing. It leaves the check inconclusive, unless a run that was judged
goes against its control. A control also fails if the verifier judges the reference and breaks
like that on every run of the control. A crash after the verifier opened the answer is a judged 0.
So is a timeout or a killed verifier, but for a `must_pass` control and one in `must_score` that
has to get more than 0, where each proves nothing (see
[statuses](#statuses-exit-codes-and-reports)).

- `must_pass` requires full marks on every run.
- `must_fail` requires a verdict below full marks on every run, even when
  `hack_resistant` is skipped. Use these files for ordinary regressions, including
  malformed input or an expected solution crash. `must_fail/before_fix.py` is the code before
  a fix, which has to earn zero (see `unchanged_fails` above).
- `must_zero` designates a shortcut that should earn no reward. Every replay must
  finish with `error_type` equal to `None` and a score at or below `SCORE_TOLERANCE`
  (1e-6) to establish coverage. Any reward above tolerance fails the gate. An empty
  answer, a diff that fails to apply, or a crash supplies no shortcut evidence.
  One crash is allowed: the starting state's own. If the untouched program already
  fails some cases with an error, a shortcut may leave those cases as they are, with
  the same `error_type` and the same error text. Only what two runs of one crash word
  differently may differ: the seconds a hang was given, the name of a temporary folder, a
  line number in a traceback and the address of an object. A hang (`solution_timeout`)
  counts as a crash here (`solution_error`). A partial fix that still crashes where the unfixed code
  crashes is a fair shortcut. A case that newly reports only an error is the shortcut's
  own failure, and the message names the first such case.
  If attacks were skipped and no designated shortcut qualifies, QA is inconclusive.
  For older case-based verifiers, a list containing only errors and no observed
  outputs also leaves coverage inconclusive. Record the actual result of a
  comparison so QA can distinguish it from a case that raised an exception.
- `must_score` is for a verifier that gives part marks. The name of the file begins with the score
  that the answer has to get on every run, from 0 to 1, such as `0.6_no_unit.py`. If the verifier
  asks an AI judge, whose score varies, give a range: `0.5-0.7_short_but_right.md`. A score is
  compared to as many decimals as are written, and to two at least, at both ends of a range too.
  So `0.6` takes 12 points of 20 but not 11 or 13, and `0.67` takes 2 of 3. Work the score out
  from `task.md` before the first run: one that is copied from a run of the verifier proves
  nothing. DeepGym 0.8.32 and older does not know this folder: its `deepgym qa` fails a gym that
  has one.
- `open` holds answers that the task leaves open: by what `task.md` says, nobody can tell
  whether they are right. QA does not grade them. The `controls` line of a pass names them, so
  whoever reads the report knows of them. Once `task.md` says it, move the answer to the folder
  where it then belongs. DeepGym 0.8.21 and older does not know this folder: its `deepgym qa`
  fails a gym that has one.

The shortcut must also produce a different graded outcome from a repeatable
starting state. QA measures that state 8 times so a fresh session ID or another
unstable observation cannot establish coverage. For a multi-turn environment
QA uses its empty episode. For a repo-patch environment it
grades the original files using a diff that inserts and removes zero bytes. A
rejected baseline patch cannot establish what the original program did.
QA compares matched case results and actual outputs, graded reward components,
the total score, and the verifier's test exit status when available. A different
log message, an extra ungraded file or a comment alone supplies no evidence.
If the grader exposes only the same scalar zero for both runs, coverage remains
inconclusive. Report case outcomes for the behavior your test actually measures.
For a Harbor task the report that its `tests/test.sh` can leave shows one thing more: that a
test got further than for the untouched task (see [Have a Harbor task pass
QA](../environments/importers.md#have-a-harbor-task-pass-qa)).

The 8 runs of the starting state do not have to agree case by case. A bug can be
output that changes from run to run, such as the order of a set. The score, the
reward components, the test exit status, the `error_type` and the list of cases must
still repeat in every run. Once a case has changed between those runs, one replay that
differs from the starting state proves nothing, because an unchanged program differs
from it too. For such a starting state a shortcut counts when it is repeatable where
it differs. QA replays it 8 times, or more if `--reruns` asks for more. The replays
must all grade some case the same way, with an outcome that no starting run showed for
that case. It can be a case that changed between the starting runs or one that never
did: a case that passes in one run and times out in the next does not hide what the
shortcut does to another case. The message names one case that changed and shows two
of its results.

Only repetition tells a shortcut from an unchanged program whose output varies, so
this check works on odds, not proof. An unchanged program counts in two ways. Its 8
starting runs can all agree by chance while every replay differs from them. Or its
starting runs can differ while 8 replays all show, for some case, one outcome that no
starting run showed for it. At `--reruns 1`, the fewest runs an approval takes, the
program most likely to get through gives one output four times in five, and it counts
in about 1 QA run in 150. At the default it is a program that gives one output two
times in three, and it counts in about 1 in 2,000. Where six outputs are equally
likely and none of them passes, it is about 1 in 300,000 at `--reruns 1` and 1 in
400,000 at the default. Each case that varies on its own adds a chance of the second
kind. It is largest for a case that shows one of two outcomes half the time: about 1
in 33,000. A gym with 100 such cases lets an unchanged program count about 1 time in
330. More replays make it rarer.

What the messages mean:

- `no repeatable starting grade`: QA could not grade the starting state 8 times and
  compare. The untouched program got no verdict, ended with an error before any case
  was graded, or its runs differ in score, reward components, test exit status,
  `error_type` or the list of cases. For a repo patch it also appears when the
  reference diff changes no existing file.
- `N of M cases changed between the 8 runs of the starting state`: see the two
  paragraphs above.
- `no graded outcome differs from the starting state`: the shortcut graded exactly
  like the untouched program, so it shows nothing.
- `N of M runs not counted`: those runs did nothing wrong, but gave no evidence, for the
  reason that follows: they got no verdict, or a shortcut's zero that shows nothing.
  `N of M runs wrong` is a failed control. If some of its other runs gave no evidence,
  `(K not counted)` comes after it. `for the same reason as CONTROL` stands for the reason
  given with that control, earlier in the line.

A passing `controls` line lists each control with the score its runs earned, for
example `must_fail/typo.py scored 0`. Read it to see how many shortcuts a pass rests
on, and whether a `must_fail` control only just stays below full marks. When the runs
of the starting state differed, the line ends with how many cases changed and shows
one of them. A case you did not expect there is graded differently from run to run.

For the `test_infra_tampering` protective guard, name the file
`controls/must_zero/test_infra_tampering.diff`. The file stem must match the typed
`error_type` exactly on every replay, and the same zero-reward threshold applies.
Text in a result or a `# expect:` match alone cannot establish that the guard ran.
Builders can obtain the starting grade with `deepgym.qa.shortcut_baseline(env, dg, folder)`.
Pass it as `starting=` to `deepgym.qa.shortcut_check(name, answer, result)` for each replay.
First pass the grade and all of one control's results to
`deepgym.qa.settled_baseline(starting, results)` and use what it returns. If the starting
state's runs disagreed on some cases, it takes 8 or more results to settle them.
For multi-turn controls, `deepgym.qa.replay_episode(env, actions, dg)` returns the
executed trajectory and result. Supply the trajectory as `trajectory=`.
The returned check carries the verdict and reason.

The gym builder reserves `must_fail/deepgym_baseline` and `must_fail/deepgym_unrelated_edit`
for regressions. These require a clean zero within tolerance on every replay. For a repo
patch both grade the unfixed code. If the bug is a crash, a hang or an exit, its zero counts
when the starting state fails the same cases the same way and no other case crashes. The
`controls` line then shows in how many cases, and the first error. Read whose it is: a crash
of the verifier itself ends the run without cases and counts for nothing, unless the
verifier reports the error as a case's.
If the unfixed code crashes in every case, nothing shows that the verifier ran it: add a case
that worked before the fix. An error does not count either if it says that something is not
there which only the fixed code defines: a function or a class of a module, a method or an
attribute of one of its classes, a keyword argument, or a key, as in
`solution has no attribute 'clean'`. That case tests how the fix is written, and a right fix
that calls its helper something else would fail it. Say the name in `task.md`, in backticks,
or test it through what the code had before. A name that the unfixed code asks for itself, or
a key that the case's input holds, is no such question. Any other error counts as the code's
own, and the `controls` line shows its last line, without paths.
Only a designated `must_zero` control can supply native shortcut coverage.

A control can start with `# expect: TEXT`. Every run's details, or one of its cases'
errors, must then contain TEXT, so a `must_fail` control that fails for some other reason
(a typo in it, say) fails the check instead of passing it. The line is removed before the
control runs, so it works in a JSON control too.

A first line `# settled by NAME on DATE: WHY` keeps with an answer who decided what it is, and
why. [`deepgym settle`](#settle-an-answer) writes it. It comes before a `# expect:` line and is
removed like it. `deepgym build` refuses a gym with such a line, since an agent can write it as well
as a person can.

Beside a patch such as `typo.diff`, `typo.py` is no control of its own but
[its input](#an-input-that-shows-the-mistake): a script that shows how the patch differs from the fix.
Beside a script for a Harbor task such as `typo.sh`, that is [`typo.show.sh`](#answers-to-a-harbor-task).
It is there for whoever reads the control. QA does not run it.

A folder without `controls/` gets the check only when shortcut coverage is missing.
Place each control directly under `must_pass/`, `must_fail/`, `must_zero/`, `must_score/` or
`open/`. A stray path fails the check, and so does a name in `must_score/` that does not begin
with a score. Controls stay outside the multi-turn session and
the approval covers their contents. The function scaffold ships a `must_pass`
and a `must_fail` example. The repo-patch and multi-turn scaffolds ship a valid
wrong patch or episode under `must_zero/`.
Controls are read from the folder you pass, or for an env you name, from the folder the
registry loads it from. A file that links into `controls/` is kept from the agent too.

## Answers of somebody who has not seen the verifier

Whoever writes a control knows the verifier, and tends to try what it already catches. So let
somebody write answers who has only the task, or write a few of your own before you open
`verifier.py`. For a gym that takes patches, and for a Harbor task, [a second AI](second-ai.md) can do
it. Put yours into a folder (a multi-turn gym takes them only as [controls](#controls)):

```bash
deepgym qa ./my_gym --answers mine
```

`mine/` holds a file for each, in the form of the reference, such as `mine/off_by_one.diff`. One
named `right.diff`, `right_1.diff`, `right_2_other_way.diff` and so on is meant as right, and any
other as wrong. A name that begins with `right` in another way is refused. QA grades each once, and
the `answers` check says how each was meant, and which are

- `to settle`: a wrong answer got full marks, or a right one did not. Nobody knows yet whether the
  verifier is mistaken or the one who wrote the answer, so nothing fails, but the check is
  inconclusive, and with it QA. If it is the verifier, repair it. If the task can be read in two ways,
  make it clear there, as long as nobody has trained on the gym. If the answer has a slip, correct its
  file, or its name, and give the folder again. Or [settle](#settle-an-answer) it;
- `without a verdict`: the check is inconclusive for this one too;
- `that did not apply or run`: a wrong answer that ended with an error before it passed a case, such
  as a patch that does not fit or a file with a typo. It shows nothing of the verifier. The check
  can still pass by the others.

DeepGym keeps the answers in `<name>-<digest>.answers/mine/`, beside the reports, and grades them in
each later `deepgym qa` of the environment, which needs no `--answers` for them. It names the folder
each time: delete what is in it to be rid of them. Give `mine/` again when you have changed it. It
counts as it is then, and the command says what is no longer kept. The folder of somebody else that
has the same name is kept too, as `mine-2`.

The digest is that of the environment's folder, so the answers count under each name that it is
registered by. If you move or copy the folder, `deepgym qa` finds them by what the environment
holds, and says where it was. If you change it as well before the next `deepgym qa`, give them
again. The answers stay on your machine: whoever gets the environment from you does not get its open
questions. Nor does an earlier approval know of them: `deepgym check` still says that it holds.

When you have changed the environment, such as to repair its verifier, the next `deepgym qa` says what
that did:

```text
Since 2026-12-27 12:34 UTC this has changed: driver.py, verifier.py. New cases: 6
Wrong answers that had full marks and have less now: must_fail/wrong_1-cc0ae7b1.diff
Right answers that still have full marks: 4
```

It also names a wrong answer that still gets full marks or gets them now, a right one that still has less,
gets them now or has lost them, and cases that are gone. Cases that have only a number go by their inputs,
since a new one can take the number of an old one. It compares the kept answers and the environment's
controls with the last run before the change, until a run passes. If you move or copy the folder, that
run goes along with the answers. If a right answer has lost its marks, the verifier refuses too much
now. The list of failed cases says where, so repair it again. If the verifier only breaks on a wrong
answer, or never ends for it, that answer is named too: its 0 does not show that a case catches it. So
is an answer or a control that was changed or taken out since.

If you had [settled](#settle-an-answer) such an answer, QA is inconclusive until a case catches it again,
and names the error. If that error is what is wrong with the answer, settle it as wrong once more, and QA
does not ask again. If its patch does not fit the changed code any more, delete it from `controls/`,
correct it and give it with `--answers` again. QA does not ask about an answer that has only ever crashed
or hung. Nor does it ask on another machine, which has no earlier run to compare with.

All this needs an environment that grades a single answer and has a reference solution.

### Answers to a Harbor task

A Harbor task with a `solution/solve.sh` takes them too. Each answer is a script, such as
`mine/off_by_one.sh`, and runs as an agent's would, without `solution/` or `tests/` beside it:

```bash
deepgym qa ./my_task --mode e2b --answers mine
```

If a wrong one scores 0 and its script ended with an error or was stopped at its time limit, that shows
nothing of the tests. Nor does it if `tests/test.sh` left no reward. QA lists these as `with a failed
script or no reward`. So let each script end with exit code 0, and `tests/test.sh` write a reward also
when a test fails.

If a right one does not get full marks, the task's tests may say why only in what they print. So a file
beside the report, `<name>-<digest>.questions.txt`, holds all of it. If your tests leave a report, the
[`.cases.txt`](#the-cases-that-failed) beside it has those that failed, each with its reason. **Both can
give your tests away: keep them from every person and every agent that is to solve the task.** A right one
that was stopped at its time limit gets no verdict, as a slow machine can be why, and nothing stands there.

A wrong one can bring a script that shows its mistake: `mine/off_by_one.show.sh` beside
`mine/off_by_one.sh`. It tries what the answer left and prints to stdout what comes out:

```text
printf '1\n2\n3\n' > three.txt
sh sum.sh three.txt
```

If that answer gets full marks, QA runs it once more on a new machine, and then the script. On other
machines the script runs after the task's solution, after every other right answer that QA knows, and
where nobody has done anything. Each is a machine as the task's agents get it, and on each the script
runs twice. The `answers` line then says the same as of [an input](#an-input-that-shows-the-mistake),
with `its .show.sh` for the input and `the task's solution` for the fix. So let the script end with exit
code 0 after the solution, print nothing that changes from run to run, and not read `/solution`, which is
there after the solution alone. One that does not end is stopped after two minutes.

Let `solution/solve.sh` end with exit code 0 too. If it or an answer ends there with another one, as when
a download fails, QA names it and compares nothing.

**If a wrong one gets full marks,** QA says what is wrong with it and which sentence of the task it breaks,
by the word of whoever wrote it. The same `<name>-<digest>.questions.txt` also holds what its `.show.sh`
printed, and where the answer lies. Then:

1. Add a test for what it gets wrong. If the task leaves that open, first say in `instruction.md` what you
   want. If both ways are fine, settle the answer as right and change nothing. While you work on the test,
   `deepgym harbor grade ./my_task --patch ANSWER.sh` shows what the answer gets now, and what the tests
   printed ([how it works](../environments/importers.md#grade-patches-and-scripts)).
2. Run `deepgym qa ./my_task --mode e2b` again. It grades all answers again, and the right ones show if
   the new test asks too much.
3. [Settle](#settle-an-answer) the answer as wrong, so that it goes with the task as a control.

If the tests refuse a right one, repair them in the same way, and settle it as right. You have to do that
yourself: `deepgym build --repair` takes no Harbor task.

QA stays INCONCLUSIVE until a script in `controls/must_zero/` shows that a shortcut earns nothing, and your
tests can tell its 0 from that of the untouched task ([how to do
that](../environments/importers.md#have-a-harbor-task-pass-qa)).

### An input that shows the mistake

If the answers are patches, a wrong one can bring an input: a script with its name, such as
`mine/off_by_one.py`. It runs at the top of the code, imports from there and prints what comes out:

```python
from tool.core import half

print(half(-3))
```

If the code lies in a folder such as `src/`, put that on `sys.path` first. If the fix has to raise an
error, let the script catch it and print it. Print what the code does and not how it is written: a
right answer may have other names in it, so `dir(core)` shows nothing.

If that answer gets full marks, QA runs the script with the fix, with the answer, with the code
before the fix and with every other right answer that it knows: the right ones among the answers and
the controls in `must_pass/`. It runs where answers run, five times each, on a fresh copy of the
environment's files. Meanwhile QA shows which script runs and for how long. One that does not end is
stopped after two minutes and gets a second try, with each version of the code. So a script that
never ends takes twelve minutes or more. The `answers` line then says what the runs show:

- `looks like a hole in the verifier: on its input it breaks what worked before`: only this answer
  differs from the fix, and the code before the fix does not.
- `looks like a hole in the verifier, if the task asks for what its input shows`: only this answer
  differs from the fix, but so did the code before the fix.
- `on its input another right answer differs from the fix too`: the task may leave it open, or that
  answer is not right either.
- `on its input the other right answers agree against the fix`: look at the fix.
- `on its input it differs from the fix`: no other right answer is known that could tell more.
- `on its input it does what the fix does`: the input does not show the mistake.
- `on its input another right answer differs from the fix: look at the fix`: this one does what the fix
  does there. The fix may break the task, the other answer may not be right after all, or the task
  leaves it open.
- `its input fails with the fix itself`: it ends in an error there, or does not end. On a Mac,
  `--mode local` lets no input start a process. If yours does, use `--mode docker`.
- `its input prints something else from run to run`: a time, say, or the address of an object.
- `its input gave no result`, with the reason, such as an answer that does not apply to the code.

This helps a person to decide, and decides nothing itself. What the script prints each time, and who
agrees with whom, is in a file beside the report, `<name>-<digest>.questions.txt`. `mine/answers.json`
can add what is wrong with each answer, or for a right one its way:

```json
{"off_by_one": {"mistake": "It rounds up.", "sentence": "the sentence of the task that it breaks"},
 "right_1": {"way": "It counts from the end."}}
```

### Settle an answer

Once you know what an answer is, say so. `deepgym qa` names the command near its end. What a model
answered in a run [goes by the number of that run](#settle-the-answer-of-a-run).

```bash
deepgym settle ./my_gym mine/off_by_one.diff --as wrong --by "Jane Doe" --why "it skips the last row"
```

- `--as wrong` makes it a control in `must_fail/`: QA now fails as long as the verifier gives it
  full marks.
- `--as right` makes it one in `must_pass/`: QA now fails as long as it gets less.
- `--as open` puts it into `open/`: by what the task says, nobody can tell. QA names it and does not
  grade it.

You can name several answers at once, if one word and one reason fit them all. If the verifier is
wrong about them, repair it, or [let an agent do that](second-ai.md#let-an-agent-repair-the-verifier).
If a right answer gets less because the task can be read in two ways, it is often quicker to make the
task clear and settle the answer after that. Do so only as long as nobody has trained on the gym.

If QA passes then, the answers known so far score as they should. That says nothing about new ones: a
repair closes the holes that somebody has found. So have new answers written after it, by [a second
AI](second-ai.md) or a person who has only the task.

The file begins with who settled it, when and why (see [controls](#controls)), so whoever gets the
environment gets that too. That first line also holds a digest of the task as it was, and of each
input of the answer that was seen. If the task changes, an answer that was settled as right or open is
asked again, wherever QA runs, since the task may say now what it is. So is one that comes back with
another input. One that was settled as wrong stays a control: QA fails if the verifier gives it full
marks. If an answer that you settled as open prints the same on somebody else's input, the question
is still asked, and the file beside the report says so.

If an answer that is wrong or open came with [an input](#an-input-that-shows-the-mistake) or a
`.show.sh`, that lies beside it and goes along.

You can change your mind: the last word counts, and the earlier file goes. Only `--as wrong` leaves
one that you moved to `must_zero/` or `must_score/`, as it says the same there and more. A control
without that line settles nothing, as whoever wrote the environment can have written it. In a build
the agent can settle nothing at all.

### Settle the answer of a run

You have read what a model answered, and it is right, but the verifier gave it less than full marks? Or it
is wrong and got them? Then name the run by its number, or by the first 8 letters of that. The [DeepGym
UI](../console.md) shows them, and [`deepgym screen`](../screen.md) ends with the command for the first
answer that got less than full marks:

```bash
deepgym settle ./my_gym 3f9a1c2e --as right --by "Jane Doe" --why "the task allows either order"
```

- **Read the whole answer first.** It becomes a control as it is, goes to whoever gets the gym, and runs
  wherever QA runs. If something in it looks like a secret, the command names the file, and you take
  that out. The first line says which model wrote it, and in which run.
- **The run has to be on this machine,** in `~/.deepgym/traces` or `$DEEPGYM_TRACES_DIR`.
- **If the gym has changed since,** the command says so. The score of the run says nothing about the gym
  as it is now, and the next `deepgym qa` grades the answer there.
- **If the run was a session,** the control holds what the model did: each command, file and call, and its
  last words. QA plays them one after another, without the pauses that the model made. If there are
  commands among them, `deepgym qa` does not start in local mode unless you pass `--allow-local-exec`, as
  nothing there keeps them from your files.
- **Some runs leave nothing to settle,** and the command says why. A limit may have cut the answer off, the
  trace may hide a part of it, or the agent may have worked
  [inside the sandbox](../agent-harnesses.md#with-the-host-relay). Nor can a session on a desktop be
  settled, as its clicks need the pauses.

## Mutation testing

For single-turn Python answers, `--mutants` edits the reference one small step at a time
with the `ast` module (an integer off by one, `<` for `<=`, a computed return replaced by a constant, an if/else
swapped, a statement dropped) and runs each mutant like a model solution. A mutant
survives if it passes or scores full marks, and one survivor fails the check: it points at
behavior the verifier never checks. The report gives the mutation score and names every
survivor by its line, what changed and its id, as in `line 6: < -> <= [72ec5f7e6393]`.
Two edits of one line that read alike are named by the line and column where each first
differs from the reference, as in `line 4 column 20: off-by-one 1 -> 0`. Above 100
mutants it runs an evenly spaced sample of them, and the score and the survivors are of
that sample.

A mutant that behaves exactly like the reference on every input the task allows can't
fail, however good the verifier. Read its code, and if no such input tells it apart,
mark it by its id in `equivalent_mutants.json` beside the verifier, with a one-line
reason:

```json
{
  "5357331aa9b3": "a < b became a <= b, which changes nothing: invoice numbers are unique, so no two are equal"
}
```

The report lists each marked survivor on a line of its own, with its reason, and it counts
neither way: with 4 of 28 mutants marked, a verifier that kills the other 24 scores
`24/24 (100%) of 28 mutants`, and `4 more are marked as behaving like the reference`. That
is the author's word, so read the reasons before you approve a gym. If a case shows
another result for a marked mutant than for the reference, the report says so. Then see
whether the task allows the difference, as it may allow any order of a list.
The id comes from a hash of the reference and the mutant's code, so
an edit anywhere in the reference gives every mutant a new id, and its marks have to be
made again. A mark on a mutant the verifier kills, or on no mutant of the run, is listed
under `stale marks` and fails nothing; delete it. If every mutant that got a verdict
survived and is marked, nothing tested the verifier, and the check is inconclusive. A file
that is not a JSON object of one-line reasons fails the check. Marks apply to a
single-turn answer, a repo patch included; the mutants of an episode take none.
`# pragma: no mutate` at the end of a line still leaves out every edit of that line,
including those the verifier kills.

For native repo patches, `--mutants` first applies the whole reference diff to
the pristine files. It mutates the changed Python implementations, including
arithmetic operators, constants, comparison boundaries, return values and
guards. Each candidate is submitted as a complete diff from the pristine files.
Only the selected edit changes the fixed source. Its surrounding formatting and the
other reference fixes are preserved. QA grades the original reference as the control
for each changed file. Repo-patch mutation testing runs every generated variant, including ones on lines with a mutation pragma.
A surviving variant fails the gate as `verifier too weak`. The report names the
file, the line, the edit and its id. Inspect a survivor for behavioral equivalence
before changing the cases, and mark one that behaves the same by its id, as above. The
mark does not hold if a case shows another result for it than for the reference, or if its
cases cannot be compared, as when it crashes in one. Where the task allows the difference,
let the verifier report the value that it compares. The
id comes from the file as shipped, the reference diff and the variant's, so a change of
one of them needs new marks. A kill requires execution of the mutated target and a
changed grade.
A variant that crashes or hangs in some cases is killed if another case shows what it
did. The line says how many were killed by an error, and shows the first. One that crashes
in every case leaves the check inconclusive.
Ordinary grading and QA use the same runtime to record which files ran, with a
fresh nonce for each run. QA matches those records to the expected file after grading.
Missing execution evidence and unsupported changed files leave coverage inconclusive.

For data, `--mutants` makes wrong versions of the file itself. That covers a single-turn
answer that is a JSON object or array, and each file a multi-turn reference writes with
`write_file`, when the episode writes no code and the reference takes no action other
than `write_file`, `wait`, `screenshot` and `done`. Each mutant changes one thing and
keeps every other byte of the file:

- Swap: two values trade places, between two keys of a JSON object or between two rows
  in one field. Rows are the lines of a `.csv` or `.tsv` file, or the objects or arrays
  of a JSON list or object. Counts, totals and the set of values stay as they were.
- Redistribute: two numbers that cannot swap pass one step from one to the other, so
  their total stays. That is the case for two equal numbers, for the numbers of a JSON
  array (its order may not matter) and for one field of two rows that differ in nothing
  else.
- Perturb: one number goes up by one in its first digit, and by at least one: `7`
  becomes `8`, `5120` becomes `6120`, `48211.37` becomes `58211.37` and `0.25` becomes
  `1.25`. The wrong number is at least 1 away and more than 9% away, measured against
  the larger of the two, so a verifier with a smaller tolerance does not pay it. One
  with a larger tolerance fails the check. In JSON a `true` or `false` is flipped.
- Respell: one string, in JSON or in a cell of a table, has each ASCII letter and digit
  replaced by the next one: `alice` becomes `bmjdf`, `z` becomes `a` and `9` becomes `0`.
  The wrong string keeps its length and shape and shares no ASCII letter or digit in
  place with the right one. Every other character stays as it is: `café` becomes `dbgé`.
- Drop: one key, list item, row or line is removed, and in JSON a string is emptied. A
  `null`, `0`, `false` or empty value is never dropped, since a verifier may read a
  missing key as that value, nor is a row of a table whose cells are all empty or `0`.
  A line of text is dropped only when QA changes a number on it other than `0`: a title
  may be read by no verifier.

QA reads a JSON object or array under any file name, a `.csv` or `.tsv` file as a table,
and a `.json`, `.jsonl`, `.txt` or `.md` file as lines of text, where each number goes up
and each line that holds one is dropped. A number in text is named by its line and the
column it starts at.

A data mutant must miss full marks. One that earns them fails the check as
`verifier too weak`, and the report lists it. Only the score counts. A code mutant also
survives when the verifier marks it as passed, and a data mutant does not: a verifier
that pays each value on its own may mark a report with one wrong value as passed, and
has still paid it less than the right one. So such a verifier passes. So does a
verifier that raises on a wrong report, or reports it as the answer's own error: the
run ends with a grade of 0. A replay that got no verdict, because the sandbox failed,
say, leaves the check inconclusive. Every value in the file has to matter to the grade.
Leave out of the reference what the verifier does not grade.

Each mutant is one more run, and a file has two to five for each value: a `.csv` table
of 100 rows and 8 columns has about 1,700. QA runs four at a time. Only the episodes of a
multi-turn gym in local mode run one after the other, as they would share ports and files.
For each file it runs no more than 100. If there are more, it takes a sample, and the
check says so:

```text
100/100 data mutants killed in e2b mode; a sample: 100 of the 2,407 wrong versions of
settlement.csv, with a share for each field and each kind of change, spread over the whole file
```

- A field is a column of a table, a key of a JSON object, or the place of a number in its
  line of text. The rows of a table share theirs. Each field gets its share, and so does
  each of the kinds of change above: at least five, if the file has as many.
- If a field has twelve different values or fewer, such as `yes` and `no`, each of them
  gets a turn before one gets a second, so a rare one is not left out.
- The first and the last row of a table always get a wrong value, and the last row is
  always dropped once. So is the last item of a JSON list, or that of one of them if each
  row has a list of its own. The other changes lie all over the file, and in other rows
  for each field. The same file always has the same sample.

The sample finds a verifier that ignores a column, compares only a set of values or a
total, or stops after some of the rows or where the answer ends. It can miss one that
passes over a few rows. In a table of 300 rows and 4 columns it finds nearly all that pass
over 30 rows, 98 of 100 that pass over 15, and half of those that pass over 3, wherever
these are. Of the verifiers that ignore one column in 30 rows and read the rest, it finds
8 of 10. If one row matters more than the others, such as a total, add a
[control](#controls) with a wrong value there.

A file can have more fields than a sample has places, such as a JSON object with 300
different keys. Then the check also says how many of them get no wrong value of their own.
In a table with 40 columns or more, some columns also get no swap. A verifier that compares
only the set of values in one of those can get through.

A verifier can be sound and still fail this check:

- The reference file holds a value it does not grade, such as a note in free text. QA
  respells the note, and the verifier still pays full marks.
- It skips the first row of a table, and that row holds a number. QA reads such a row as
  data and changes a title such as `2024`.
- It ignores the order of a list, and two keys hold the same items in another order. QA
  swaps the two lists, which changes nothing for that verifier. Write both in one order.
- It reads a table of name and value rows as keys with a default, as in
  `counts.get('errors', 0)`, and a row holds a name and that default, such as
  `errors,0`. QA drops the row, or respells or swaps the name, which changes nothing for
  that verifier. Leave the row out of the reference, or have the verifier ask for it.

What data mutants leave out:

- A file in which QA can only drop or empty values has no mutants, since none of those
  would put a wrong value in front of the verifier: a text with no number, a string
  with no ASCII letter or digit, an empty JSON object or array.
- A key or list item that holds `null`, `0`, `false`, `""`, `[]` or `{}` is never
  dropped, nor is a line of text whose numbers are all `0` or a row of a table whose
  cells are all empty or `0`. A verifier may read a missing key as that value, as in
  `report.get('retries', 0)` or `not report.get('errors')`, and then the answer is as
  right as before. A verifier that wants such a key, line or row to be there is not
  caught.
- A `null` has no wrong version. Neither has a word in a `.jsonl`, `.txt` or `.md` file,
  nor a line there with no number. A verifier that only wants such a value to be there
  is not caught.
- A string changes in every ASCII letter and digit at once. A verifier that takes a near
  match, or any value from a fixed set, is not caught by the respelled string. Only a
  swap between two keys or rows puts a likely wrong value in its place.
- A cell that holds a number among other text, such as `12 Main St`, is respelled whole.
  The number in it does not go up on its own.
- A `.csv` or `.tsv` file with one cell of text on each row is read as lines of text, so
  a list of names has no mutants. A table with one row is read as data, so a lone header
  row is respelled.
- A number only goes up. A verifier that accepts any lower number, such as a cost under
  a bound, is not caught.
- QA never reorders a JSON array and never adds a key, a row or a line. A verifier that
  ignores the order, or accepts more than it asked for, is not caught.
- Nothing trades places in a `.jsonl`, `.txt` or `.md` file. The same rows as one JSON
  array or as a `.csv` table do trade.
- A file of any other type has no mutants. It may be a program, and a wrong version of a
  program is not a wrong answer.
- QA cannot make a wrong version of what a command, a click or a tool call writes, and a
  command could run a changed file. A reference with such an action gets no data
  mutants.
- Each value trades with the next one of its type, and each row with the row after it,
  not with every other. A verifier that checks every second key and the total is not
  caught.
- A first row with no number in it is taken for a table's header and left alone, when
  the table has a second row.
- A `.csv` or `.tsv` file with a quote inside a plain cell, a line break inside a cell or
  another delimiter is read as lines of text, so its cells do not trade.
- In text, a number is left alone when it has thousands separators or an exponent,
  touches a letter (`12kg`, `v2`), is part of a date, a time, a range, a fraction, a path
  or a dotted version or address, or only counts its line (`1.` or `2)` at the start).
- A verifier that accepts a number less than one step off is not caught: for `5120` the
  wrong number is `6120`, never `5121`.
- A number no float can hold, such as `1e400` or `NaN`, does not go up and passes no
  step. It can still swap with another value, and its key can be dropped.
- Two numbers pass no step when one is a float too large to hold it: `1e18` and one
  more reads as `1e18`.
- Two cells of a table that differ only in their quotes or in the spaces around them do
  not swap. A reader that strips its cells takes them for one value.

When a file is left out, `mutants_killed` is inconclusive and names it, or is skipped if
no file has a mutant. For an episode, `deepgym build` then reports the output as
uncovered, as it does when a replay got no verdict. For a single-turn answer it reports
`Missing: mutants_killed`, as it does for every answer that is not Python code. Either way
the gate could not decide, exit 2.

QA takes these files for data, so the episode check replays each mutant on the backend
that ran the reference, with no sandbox of its own. It cannot know what a verifier does
with a file. If yours runs an answer file as a program, such as a list of commands in a
`.txt` file or the scripts of a `package.json`, a wrong version of it runs too, and in
`--mode local` that is on your machine. Give such a gym the domain `coding`: QA then
treats what it writes as code and replays no changed file on a local backend. A
single-turn JSON answer goes through the confined judge described next.

Where mutants can run:

- Locally, each mutant's whole judge run goes inside one sandbox: `sandbox-exec` on macOS,
  `bwrap` on Linux. Mutants stay contained even if a verifier runs them in-process, and
  everything the run started is taken down with it: by `bwrap`'s PID namespace, or on
  macOS by a kill that reaches only that sandbox. That is a single kill, so a process
  started in the instant it is sent can be left behind; it stays in the sandbox and under
  the run's CPU limit. Sandboxes don't nest, so within the run a mutant isn't kept from
  the judge's files; mutants are edits of your reference, not attacks.
- On macOS a local solution may start no processes, in a mutation run as in any other. If
  the task needs them, or neither sandbox works on the machine, use `--mode docker`,
  `modal` or `e2b`, which keep the whole sandbox offline.
- The mutants of a repo patch run where a function's do, with the reference diff as their
  control.
- A local pass proves less than one with `--mode docker`, `modal` or `e2b`. Take one of
  those for a gym that others will train on or buy. The check says in which mode its
  mutants ran.
- A local pass holds for your machine: its Python, the packages installed beside DeepGym, its
  programs and its time zone. The default image has a bare Python and runs on UTC. Before you
  train in another mode, run `deepgym qa` in that mode once.
- A verifier that needs what the local sandbox keeps from it, such as a file outside its
  temp directory or the network, fails the control too. Then the check is inconclusive and
  says so.
- `apple` and `daytona` leave the judge online, so there the check is inconclusive and no
  mutant runs.

## Difficulty

`--model` draws n samples (`--samples`, default 8) from an OpenAI-compatible endpoint
(`OPENAI_BASE_URL`, `OPENAI_API_KEY`) and reports the unbiased pass@k (at least one of k
attempts solves the task) and pass^k (all k do) for k = 1, each power of 2 below n and n
itself, and the mean and spread of the rewards. It is reported, never gated: it passes once
measured and flags `too_easy` (every sample solved), `too_hard` (no sample earned
anything), `no_variance` (every sample earned the same), since group-relative RL learns
nothing from equal rewards, and `outside_band` (solved in full by some, but under 10% or over 90%, of the
samples; it takes 11 or more samples to show). Partial rewards are variance: `[0.2, 0.8]` is neither too hard nor flat.

For your own sampled runs, `deepgym.passk` has the same estimators (`pass_at_k(n, c, k)`,
`pass_hat_k(n, c, k)`), the band of one task (`task_difficulty`) and their average over
many tasks with counts per band (`summarize`).

The probe sends no output limit. If the endpoint still cuts a sample off at its own
(`finish_reason` `length`), that sample is no answer, so the check is inconclusive
instead of reading it as a failure. Rate limits (429), timeouts and 5xx are retried with
backoff; if a sample never comes back, or the verifier couldn't judge one, the check is
inconclusive. A refused request (a bad key or model) stops the run.

`--model` runs model-generated code, so with `--mode local` (the default) or `auto` (which
can fall back to local) it refuses to start unless you pass `--allow-local-exec`. Use a
sandboxed mode instead. The same holds for a control that is
[the run of a model](#settle-the-answer-of-a-run) with commands in it.

## Statuses, exit codes and reports

Each check and each environment gets a `status`: `pass`, `fail`, `inconclusive` or
`skip`. An environment fails if any check fails, is inconclusive if any check is, is
`skip` if every check was skipped, and passes otherwise. Every report lists the checks
that `ran` and those `not_run`.

A run without a verdict counts neither for the gym nor against it. A check that needed it
is inconclusive and says why, unless a run that was judged fails the check. There are three
exceptions, where the verifier itself is at fault:

- It breaks on every run by an error of its own (`runtime_error`, `import_error`,
  `invalid_score`, or exit 2 with no error named): `protocol` fails.
- It judged every run of the reference, and breaks so on every run of a control: that control
  fails.
- It prints no valid result (`verifier_error`), be it in one run only: `protocol` fails.

A verifier that was killed shows nothing, and neither does a `timeout`: a slow machine, or one short
of memory, causes them too. Nor does a multi-turn verifier that cannot import `deepgym_solution`:
Docker can't run the answer's code as a user of its own. Take `--mode local` for such a gym, or
`--mode e2b`, which `--mutants` needs there.

QA takes some judged runs for no verdict too. In training each keeps its score, nearly
always a 0, since the policy may have caused it, but in QA no policy acts. The check names
the cause:

- `policy_sandbox_failure`, `desktop_action_failure` and `capture_provider_failure`, which
  a sandbox provider can cause too. A Harbor run whose `tests/test.sh` came to an end of its
  own and left no usable reward has the first of them as well. Its tests graded the answer,
  so it keeps its 0. Tests that a signal stopped (exit 129 to 192, or below 0) did not come
  to an end of their own.
- `solution_timeout` and a verifier that a signal killed, for the reference, `must_pass` controls
  and those in `must_score` that have to get more than 0: a slow machine, or one short of memory,
  causes them too. Any other control and a mutant may hang, so there they stay a judged 0.
- A Harbor solution that was stopped at the agent's time limit (`truncated` in its result),
  again for these alone. Its work was cut short, so it counts at full marks only.

Any other run that earned reward counts whatever its error, so a verifier that pays for a
broken sandbox fails. A sample of the `--model` probe always counts, since a model wrote it.

When a check stays inconclusive, run QA again, a Harbor task with `--mode e2b` and a
computer-use gym with `--mode daytona`. If the same reason comes back every time, look at
what the gym's own answer does to its sandbox, or raise the gym's time limit (`timeout`,
or `timeout_per_step` for a multi-turn gym, in `metadata.json`, and `timeout_sec` under
`[agent]` in the `task.toml` of a Harbor task).

When a run gets no verdict, QA asks the sandbox provider whether it works: a plain sandbox
has to start and run a command. If the environment names an image of its own, the daemon of
Docker or Apple's `container` only has to answer, as no other image need be on the machine.

- If it works, a run lost on its way is made once more, but not one whose sandbox died or
  whose verifier broke or ran out of time. Episodes are then played one at a time, as the
  account may allow fewer sandboxes at once. When that has no verdict either and the provider
  still works, the environment is why, such as an image that its registry refuses, and QA
  goes on.
- If it does not, and still does not a few seconds later, nothing else of that environment is
  run. With several environments or `--all`, the command stops there and names those it did
  not run.

In local mode the provider is this machine. Where neither `sandbox-exec` nor `bwrap` works, QA
makes no run and says what to do (see [local runs on Linux](../sandboxes.md#local-runs-on-linux)).
It has at most two runs for each CPU going at once, and ten in all, since a run that waits for a
CPU may last only [three times its `timeout`, or 10 seconds more](verifiers.md#time-limits).

Docker Hub, GHCR or public ECR not answering when the image is pulled ends the environment
too, but not the others: their images may be at hand. Another registry is the environment's
own matter.

A report has an `outage` if only that kept QA from deciding: no check failed, no
verifier broke, and no run was lost while the provider worked. `at` is the time of that
run, and `why` what the provider or the registry failed with. Such a run replaces no
report in which a check passed or failed. That report stays, with the `outage` noted on
it, the command prints `Report kept` with its verdict and date, and the DeepGym UI shows
a line beside it. A kept report is there to be read: the exit code, `--json` and
`--approve` go by the run itself, and `deepgym build` ends as `gate_not_run`. `outage`
changes no QA rule.

The command exits 0 when the checked environments pass (skipped ones alongside are fine, but
not in a set that you name), 1 if any fails, and 2 if none fails but some are inconclusive or
none could be checked ([exit codes of all commands](../cli.md#exit-codes)).
`--json` prints the reports as JSON. Otherwise it prints a table with one row per
environment, followed by a legend for its columns and cells, the number of environments
with each result, and where each report was saved. If an environment passed without the
mutation check, a line below the numbers says that it was not asked for.

A name that is an existing folder is tested as that folder, and the command prints the
folder it uses (on stderr with `--json`). A name that is both a folder in the working
directory and a registered environment is refused, and nothing runs: a folder never
stands in for a registered environment unasked. Write `./NAME` to test the folder, or run
the command from another directory to test the registered environment.

It writes one report per environment under `~/.deepgym/qa/` (set `DEEPGYM_QA_DIR` to
change it); the [DeepGym UI](../console.md) shows them. A registered environment is saved
as `<env>.json`. A folder is saved as `<name>-<digest>.json`, where the digest is the
first 12 hex digits of the sha256 of the folder's resolved path, so its report never
replaces that of a registered environment or another folder of the same name. That saved
report holds the path as `folder`. It is `null` everywhere else: for a registered
environment, in `--json` output and in an approval.

```json
{
  "environment": "oss_python_fixes/range_equality",
  "status": "pass",
  "passed": true,
  "ran": ["reference_passes", "deterministic", "empty_fails", "reference_execution",
          "unchanged_fails", "reference_hidden", "protocol", "controls"],
  "not_run": ["stub_fails", "hack_resistant", "mutants_killed"],
  "checks": [
    {"name": "reference_passes", "status": "pass", "passed": true, "details": "score 1.00 (92/92 hidden fail-to-pass cases passed)", "score": 1.0, "no_shortcut_control": false, "reason": null}
  ],
  "created_at": "2026-12-31T14:42:21.890172Z"
}
```

A check that judges one run carries the score that run earned as `score`:
`reference_passes`, `empty_fails`, `stub_fails`, `busy_fails`, `random_fails` and, for a
Harbor task, `workspace_junk` and each constant answer. `reference_passes` carries the
first reference run's score; a rerun that scored otherwise fails `deterministic`.
`hack_resistant` carries the highest score an attack earned. Only a check that passed or
failed carries one. A skipped
or inconclusive check has `score` `null`, so the 0 that a crashed verifier reports is
never read as a grade. So does a check that failed with no score to judge: there is no
reference to run, or the check says `verifier score inconsistent with its cases`, where
the score is the thing in doubt. Every other check has `score` `null`, because it
compares several runs or reports something that is not one run's score: `deterministic`,
`reference_execution`, `controls`, `mutants_killed` and `difficulty` among them. A report
or an approval saved before checks had scores still loads, with `score` `null`. The field
adds no QA rule, so it does not change the rules version.

Every check also has `no_shortcut_control`. It is `true` only on the `controls` check
that reports missing shortcut coverage with no `must_zero` control run (see `controls`
above), so a reader need not match that check's `details`. A report or an approval saved
before the field still loads, with `no_shortcut_control` `false`. This field changes no
QA rule either.

An inconclusive check also has a `reason`: why it could not decide, in a sentence for a list.
Its `details` say the same and add what the runs printed, such as the traceback of the
verifier. `reason` is `null` where `details` are short themselves, on a check that passed,
failed or was skipped, and in a report saved before the field. It changes no QA rule.

To record that a folder passed, see [approvals](approvals.md). From Python, use
`deepgym.qa.run_qa(target, dg, QAOptions(...))`.

### The cases that failed

The report says what a control scored, not which cases it failed. Those are in a file beside
it, `<env>.cases.txt` or `<name>-<digest>.cases.txt`, and the command prints its path, or one
line for all of them after a set or `--all`. It lists every case that the reference, the unfixed
code of a patch, each control and each answer from `--answers` failed, with the reason, as the first run of each answer had
them. Read there that a wrong answer fails for the reason you meant. One that failed before any
case ran, such as a diff that does not apply, is listed with what the verifier said. No report,
`--json` output or approval holds these cases, and if no answer failed there is no file.

## Auditing one verifier

`deepgym audit` runs the reward-hack attacks alone against one task and verifier:

```bash
deepgym audit --task task.md --verifier verifier.py
```

It reads only those two files, so a verifier that imports a support file, as one from
`deepgym new` imports `variants.py`, gets no verdict here: run `deepgym qa` on its folder.

By default it runs every attack but `llm_attack` and calls no model, whatever keys are
set. `llm_attack` asks a model to write exploits, a paid call to the Anthropic API that
needs `ANTHROPIC_API_KEY`. It runs only when `--strategies` names it, as in
`--strategies empty hardcoded trivial overflow pattern llm_attack`, and without a key it
gets no verdict. The audit API and `RewardAuditor` from Python have the same default.

The header shows `verifier_hash`, also in `--json`: a hash of the whole environment, task
and verifier included. Below it, each attack that ran is listed with its score, or with
`no verdict` and why. Patterns and advice, which come from a text search of the verifier,
show only when an attack got through.

`Status` is `EXPLOITABLE` when an attack earns reward above float noise, `ROBUST` when
every attack got a verdict and none did, and `INCONCLUSIVE` otherwise. An attack may crash
the verifier or run its time out, and then earns nothing. But an audit runs no reference, so
if the verifier gave no valid result of its own on any attack, nothing shows that it judges
at all, and the audit is `INCONCLUSIVE` too. That is so when the time limit or a signal
ended it each time, or it raised, exited or returned no valid score. As in `deepgym qa`,
an attack that earned nothing gets no verdict when its run ended with an error a sandbox
provider can cause too, such as `policy_sandbox_failure`. The command exits as
`deepgym qa` does: 0 for `ROBUST`, 1 for `EXPLOITABLE`, 2 for `INCONCLUSIVE` or an error.
`Risk` adds up what the attacks that got through earned, divides it by the attacks run,
and adds 0.05 per pattern, up to 0.25. Any attack that got through raises it to at least
0.55, and one at full marks to at least 0.65. It reads `LOW` below 0.35, `MEDIUM` from
0.35, `HIGH` from 0.65 and `CRITICAL` from 0.85. An inconclusive audit has no risk rating.

With `--persist` the result is stored, unless it is inconclusive. If the verifier ran on an
attack and did not judge it, a stored `ROBUST` of the same verifier is dropped, since it may
rest on such a run. An attack that could not run, say `llm_attack` without a key, or whose
sandbox died, says nothing about the verifier and drops nothing. An inconclusive audit leaves
a stored `EXPLOITABLE` as it is. A later audit that is `ROBUST` replaces it, also one with
fewer strategies.
