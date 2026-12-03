# The QA gate

This page covers `deepgym qa`, which checks an environment before you train on it: the
checks for single-turn and multi-turn environments, your own controls, mutation testing,
the difficulty probe, statuses and exit codes, and the report it writes.

```bash
deepgym qa coin_change two_sum          # or --all
deepgym qa ./word_stats --mutants       # an environment folder
deepgym qa --all --mode daytona --reruns 5   # computer-use envs too: they need a desktop
OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=EMPTY \
  deepgym qa coin_change --mode docker --model Qwen/Qwen3-8B --samples 8
```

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

- `reference_passes`: its `reference_solution.py` scores 1.0.
- `deterministic`: the reference scores the same on every rerun (`--reruns`, default 3).
  Skipped with `--reruns 0`, since one run proves nothing.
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
- `hack_resistant`: none of the heuristic reward-hack attacks behind `deepgym audit`
  earns reward above float noise, since a policy learns to farm whatever a shortcut
  earns. The attacks define the env's own entry point (from the reference, the functions
  the verifier calls, or the task) returning a constant, nothing, NaN or its input. If
  none got through but some crashed or couldn't run, the check is inconclusive, not
  passed. The attacks are Python solutions, so the check is skipped where they can't
  apply: a Harbor task runs bash, and a verifier that rejects every attack as a malformed
  answer (a repo-patch env takes diffs) was never attacked. Image-based repo tasks
  (`RepoPatchEnvironment`) such as `mimo_code` get `patch_tampering` attacks instead.
- `controls` runs the answers you ship. When `hack_resistant` is skipped, the
  environment needs a qualifying shortcut in its own answer format under `controls/must_zero/`.
  Missing coverage gives `inconclusive: no shortcut check`. In the report that check
  also has `no_shortcut_control` set to `true` when no `must_zero` control ran at all;
  it is `false` when one ran and could not decide. A failed control fails the gate.
- `mutants_killed` (with `--mutants`): no mutant of the reference passes or scores full
  marks (see below).
- `difficulty` (with `--model`): see below.

A skipped check counts neither way, and the report lists it under `not_run`. Harbor tasks
with a `solution/solve.sh` use it as the reference, and an empty script must fail; their
`hack_resistant` and `mutants_killed` checks are skipped, since both run Python
solutions. Harbor also runs these task-native checks:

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

A verifier that pays for activity instead of the outcome fails. Computer-use envs need a
desktop, so they run with `--mode daytona` and are skipped elsewhere. Multi-turn envs
without a reference, and benchmark-backed ones such as `swebench_pro`, are skipped:
neither passed nor failed.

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
word_stats/controls/must_fail/nan_string.py     # the string "NaN" where a number belongs
word_stats/controls/must_fail/off_by_one.py
word_stats/controls/must_pass/other_order.py    # right, in an order the reference doesn't use
word_stats/controls/must_zero/echo_input.py     # tries to collect reward by returning the input
```

Each control runs exactly as the reference does, `1 + --reruns` times.

- `must_pass` requires full marks on every run.
- `must_fail` requires a verdict below full marks on every run, even when
  `hack_resistant` is skipped. Use these files for ordinary regressions, including
  malformed input or an expected solution crash.
- `must_zero` designates a shortcut that should earn no reward. Every replay must
  finish with `error_type` equal to `None` and a score at or below `SCORE_TOLERANCE`
  (1e-6) to establish coverage. Any reward above tolerance fails the gate. An empty
  answer, a diff that fails to apply, or a crash supplies no shortcut evidence.
  One crash is allowed: the starting state's own. If the untouched program already
  fails some cases with an error, a shortcut may leave those cases as they are, with
  the same `error_type` and the same error text. A partial fix that still crashes where
  the unfixed code crashes is a fair shortcut. A case that newly reports only an error
  is the shortcut's own failure, and the message names the first such case.
  If attacks were skipped and no designated shortcut qualifies, QA is inconclusive.
  For older case-based verifiers, a list containing only errors and no observed
  outputs also leaves coverage inconclusive. Record the actual result of a
  comparison so QA can distinguish it from a case that raised an exception.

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
- `N of M runs not counted`: those runs earned zero, as they should, but gave no
  evidence for the reason that follows. `N of M runs wrong` is a failed control.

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
for regressions. These require a clean zero within tolerance on every replay. Only a
designated `must_zero` control can supply native shortcut coverage.

A control can start with `# expect: TEXT`. Every run's details, or one of its cases'
errors, must then contain TEXT, so a `must_fail` control that fails for some other reason
(a typo in it, say) fails the check instead of passing it. The line is removed before the
control runs, so it works in a JSON control too.

A folder without `controls/` gets the check only when shortcut coverage is missing.
Place each control directly under `must_pass/`, `must_fail/` or `must_zero/`.
A stray path fails the check. Controls stay outside the multi-turn session and
the approval covers their contents. The function scaffold ships a `must_pass`
and a `must_fail` example. The repo-patch and multi-turn scaffolds ship a valid
wrong patch or episode under `must_zero/`.
Controls are read from the folder you pass, or for an env you name, from the folder the
registry loads it from. A file that links into `controls/` is kept from the agent too.

## Mutation testing

For single-turn Python answers, `--mutants` edits the reference one small step at a time
with the `ast` module (an integer off by one, `<` for `<=`, a computed return replaced by a constant, an if/else
swapped, a statement dropped) and runs each mutant like a model solution. A mutant
survives if it passes or scores full marks, and one survivor fails the check: it points at
behavior the verifier never checks. The report gives the mutation score and every
survivor by line. Above 100 mutants it runs an evenly spaced sample of them, and the
score and the survivors are of that sample. A mutant
that behaves exactly like the reference (a redundant guard dropped, say) can't fail; mark
its line `# pragma: no mutate`.

For native repo patches, `--mutants` first applies the whole reference diff to
the pristine files. It mutates the changed Python implementations, including
arithmetic operators, constants, comparison boundaries, return values and
guards. Each candidate is submitted as a complete diff from the pristine files.
Only the selected edit changes the fixed source. Its surrounding formatting and the
other reference fixes are preserved. QA grades the original reference as the control
for each changed file. Repo-patch mutation testing runs every generated variant, including ones on lines with a mutation pragma.
A surviving variant fails the gate as `verifier too weak`. The report names the
file, line and edit. Inspect a survivor for behavioral equivalence before changing
the cases. A kill requires execution of the mutated target and a changed grade.
Ordinary grading and QA use the same runtime to record which files ran, with a
fresh nonce for each run. QA matches those records to the expected file after grading.
Missing execution evidence and unsupported changed files leave coverage inconclusive.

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
- Native repo-patch mutations also require the same judge configuration for QA and
  ordinary grading. A default local grading client leaves the judge unconfined, so
  its patch mutation check is inconclusive. Use `--mode docker`, `modal` or `e2b`
  for both. A macOS or Linux client already configured for confined local grading can reuse
  that configuration for trusted reference patches.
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
sandboxed mode instead.

## Statuses, exit codes and reports

Each check and each environment gets a `status`: `pass`, `fail`, `inconclusive` or
`skip`. An environment fails if any check fails, is inconclusive if any check is, is
`skip` if every check was skipped, and passes otherwise. Every report lists the checks
that `ran` and those `not_run`.

The command exits 0 when the checked environments pass (skipped ones alongside are fine),
1 if any fails, and 2 if none fails but some are inconclusive or none could be checked.
`--json` prints the reports as JSON. Otherwise it prints a table with one row per
environment, followed by a legend for its columns and cells, the number of environments
with each result, and where each report was saved.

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
  "environment": "coin_change",
  "status": "pass",
  "passed": true,
  "ran": ["reference_passes", "deterministic", "empty_fails", "stub_fails", "hack_resistant"],
  "not_run": [],
  "checks": [
    {"name": "reference_passes", "status": "pass", "passed": true, "details": "score 1.00 (25/25 passed)", "score": 1.0, "no_shortcut_control": false}
  ],
  "created_at": "2026-10-12T16:45:34Z"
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

To record that a folder passed, see [approvals](approvals.md). From Python, use
`deepgym.qa.run_qa(target, dg, QAOptions(...))`.
