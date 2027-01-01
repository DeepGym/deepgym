# The DeepGym UI

This page covers the DeepGym UI, the local web app that `deepgym console` starts for the
environments, task sets, runs, jobs, episodes, traces, sandboxes and QA reports on your
machine: what each page shows, where data is stored, the trace, scan, dataset and judge
agreement routes, how the server protects itself, and how to build the UI or serve your own. Labels on runs,
episodes and traces and review queues for experts have their own pages:
[Labels](labels.md) and [Review queues](review-queues.md).

```bash
pip install "deepgym[server]"
deepgym console --port 8080 --allow-local-exec
```

The UI is then at http://127.0.0.1:8080. `deepgym web` is an alias.

## Pages

Every page, and every list, count and detail route below, shows only runs graded on the
model's own output. A run, episode or trace without a verdict, or one judged 0 with an error a
provider can cause too (`policy_sandbox_failure`, `desktop_action_failure`,
`capture_provider_failure`), is left out: its detail answers 404 and its page reads not found,
as an unknown id does. A trace is listed once it is graded. Nothing is deleted:
`deepgym traces scan` and `deepgym traces export` still read every run.

- **Environments:** your gyms, searched and filtered; open one to read its task, verifier,
  reference solution and metadata. A gym folder of your own is listed once
  `deepgym register FOLDER` has registered it, as `local/<folder name>`, and so is each
  task of a Harbor import, whatever its folder is named. A gym that ships with the
  library, or a benchmark an import script copied into the DeepGym folder, is listed
  once a trace or a run of yours that
  the pages show names it, so a run without a verdict lists no gym; `GET /api/environments`
  and every picker list the same gyms. A gym your traces or runs name that the registry
  does not hold, one run from a folder, gets a row too, with
  its runs and last verdict, and opens its runs; `GET /api/unregistered` lists their names,
  never a starter example's. A folder checked with `deepgym qa FOLDER` that nothing ran gets
  a row with its QA gate, and opens its report. The starter examples the library ships
  (the coding puzzles and small demos its registry marks `"example": true`) are not listed
  here, in a count or in any picker, even once run; they stay in the library for its
  tests, and a link to one still opens it. A record is an example's when
  its name loads the example's folder under the library's `envs/` (its id, its folder name
  or its path there) or, for the QA report of a folder (`deepgym qa FOLDER`), when that
  folder is the example's own. So a gym of your own in a folder named as an example is
  still shown. A folder checked with `deepgym qa FOLDER` that holds a copy of an example
  is the example too, whatever its name or files: a copy keeps the example's
  `metadata.json`, whose `id` is the example's. Give a gym you start from an example an
  `id` of its own.
  `GET /api/environments/{id}` also returns the hashes of
  its files as they are now: `environment_sha256`, `task_sha256`, `verifier_sha256`,
  `step_verifier_sha256` and `reference_sha256`, the values a trace of that environment
  records in `provenance.env`, made the same way. `?variant=N` gives those of that variant
  of a computer-use environment. `step_verifier_sha256` is null without a step verifier,
  and `reference_sha256` without a reference solution, so for every multi-turn or
  computer-use environment; a trace has `reference_sha256` only when its caller passed the
  reference. All five are null when the definition can't be hashed (a file in a Harbor
  task's build folder can't be read, say). Each environment has `name`, its title, and
  `recorded_names`, the names records use for it: its `id`, then the id's last part,
  which a trace records as its `environment`. So `osworld/4de54231` named "Fill a ramp"
  lists `osworld/4de54231` and `4de54231`, and a trace that says `4de54231` is read as a
  trace of "Fill a ramp". The last part is left out when another environment has that
  name too, as its id or as its last part: a trace with it could be of either.
  `GET /api/environments/{id}` takes every name the loader does for a registered
  environment (the last part alone, say) and answers each with that environment's own
  `id`, title and metadata.
- **Runs:** score a pasted solution or the reference against one environment or a small
  eval, on any provider (`local`, `docker`, `apple`, `daytona`, `modal`, `e2b`). Runs
  execute in the background; the run page shows per-case results and a diff against the
  reference. A run without a verdict keeps no score and is left out of the list and of
  `GET /api/runs/stats`, whose `mean_score` and `pass_rate` cover judged runs (null when
  none was judged); its `no_verdict_count` is always 0, kept for clients that read it.
  With `?group_by=provider` its answer also has `providers`: the same totals for each
  provider that has a matching run, by name, each row what `?provider=NAME` gives as
  `current`. `providers` is null without the option. The route answers 422 for a query
  parameter it does not know or one given twice, so a mistyped option is never ignored.
  `POST /api/runs` with `{"environments": ["oss_python_fixes/range_equality"], "mode": "local"}`
  queues one run per environment and answers 202 with the runs, which share a `group_id`. Give
  `"solution"` to score that source in place of each reference, and read a run with
  `GET /api/runs/{id}`. A run's result and error are stored redacted, as a trace's result
  and error are (see [Credentials in traces](traces.md#credentials-in-traces)): a value
  that looks like a credential is `[REDACTED]`, and so is an error type DeepGym does not
  define, which the lists, stats and comparisons then count under that mark. An empty error
  type, which can hold nothing, is not redacted, and reads `verifier_error` there. A result
  whose metrics nest too deeply to redact is stored without them. The server's log shows a
  failed run's error as it is stored. Runs an older version stored keep what it stored. The
  solution is kept whole, as a trace keeps the code it graded, so the run page's Run again
  runs the same code. The lists, stats, groups and comparisons leave out the runs of the
  starter examples, as the environment list leaves the examples out; `GET /api/runs/{id}`
  still reads one.
  `GET /api/runs/groups` lists the run groups, newest first, so that two can be picked
  to compare: each with its `group_id`, `created_at` (when it was started), `run_count`
  and `environments` (each name once, sorted). It pages as `GET /api/runs` does, with
  `offset`, an optional `limit` and the `total` of groups. Unlike that route, it answers
  422 for any other query parameter or one given twice.
  `GET /api/runs/compare?a=<group_id>&b=<group_id>` compares two run groups environment
  by environment, as [`deepgym.compare`](compare.md) does; the key is the
  environment name. It answers 404 for a group with no runs, 409 while a group still has
  runs queued or running, and 422 when `a` or `b` is missing or given twice, or another
  query parameter is passed. Each run keeps the hash of the environment it ran, taken
  again when it starts, so a changed environment is flagged. A run whose environment
  changed while it ran keeps no hash, and neither do runs stored by an older version that
  kept none; both are listed as `unverified`. Starting a run whose
  environment can't be hashed (a file it names is unreadable, say) answers 400.
- **Episodes:** replay recorded trajectories step by step, with screenshots for
  computer-use tasks. Record one from your agent loop:

  ```python
  from deepgym.console import record_episode

  trajectory, result = dg.run_episode(env, agent)
  record_episode(trajectory, result, environment='todo_list')
  ```

  `record_episode(tr.trace)` stores a [trace](traces.md) the same way, and keeps it for
  `deepgym traces export`. A replay frame's `reward` is the step's reward in that trace,
  and null when no step verifier graded the trace: the session's 0.0 for such a step is a
  placeholder, not a reward. Older versions stored that 0.0, also for a trace imported
  without its step verifier's fingerprint; replaying an episode they recorded reads the
  rewards from the trace stored with it. An episode's `total_reward` is null too when no
  step verifier graded its steps, in `GET /api/episodes` and on the episode: the sum of
  those placeholders is not a reward. An episode recorded from a bare trajectory goes by
  the trajectory's `step_verified`. False, which a session sets for an environment with no
  step verifier, stores no step reward and gives no total. A trajectory that doesn't say
  (built by hand, or by an older version) keeps its rewards and its total as recorded.
  Older versions stored 0.0 as that total. The first time this version opens their
  database it reads, from the trace stored with each episode, which ones no step verifier
  graded. An episode they stored without a trace, or with a trace that no longer reads,
  keeps its total as recorded, and so does one they record there later.

  `GET /api/episodes/{id}` returns the frames, the result and, under `trace`, the trace
  the episode was recorded from. It is the copy stored with that episode, not the merge of
  every copy that `GET /api/traces/{trace_id}` returns, so it matches the frames. Each
  step has its `timestamp`, `duration_ms`, `messages`, `usage`, `cost_usd`, `reward` and
  `step_verifier` output. Each `screenshot` in it is the URL that serves it,
  `/api/traces/{trace_id}/steps/{n}/screenshot` (0 the initial observation, else what step
  `n` produced), and null where there is none. That route numbers by trace step and reads
  the merged trace, so it answers 409 while the trace's copies disagree or another trace's
  id matches but for case. The frames number another way, since a rejected action has no
  frame: a frame whose `has_screenshot` is true serves its own at
  `GET /api/episodes/{id}/frames/{n}/screenshot`, from this episode's copy. `trace` is null
  for an episode recorded from a bare trajectory, and for one whose stored trace doesn't
  parse, JSON that SQLite's `json_valid` refuses (such as `NaN`) included. `GET /api/episodes` lists episodes without their
  traces.
- **Jobs:** run an agent and model over environments in the background; each episode is
  recorded as a trace file (`/api/jobs`). In New job, select only imported Harbor
  tasks under single-turn to choose either one Bash reply or a live CLI agent.
  Harbor CLI jobs require E2B and keep the provider key on the host. Modal
  supports default Bash submissions only. See
  [Harbor CLI sessions](environments/importers.md#harbor-cli-sessions).
  An episode's `error` and the error type of its
  grade are stored redacted, as a run's are, and an error that came once its trace began
  is redacted with all the episode showed, as the trace holds it or would: a single-turn
  reply's error, a session agent's error as it stopped, and an error its session raised
  while it ran or as it closed. The server's log shows a failed episode's error as it is
  stored. Other warnings it logs on the way can still hold an error whole, such as one for
  a single-turn reply's grading run that raised or a sandbox that could not be deleted.
  A job has at most 100,000 episodes, its environments times its repeats, and a larger
  request is refused with 422. The server
  holds a job whole: every episode is queued when the job starts and is sent with each
  read of the job. Run a larger experiment as several jobs, one after another: the limit
  is per job, and the queued episodes of jobs waiting at once add up in memory. An
  episode's row has what its trace counted when
  it ended: `steps`, `usage` (input, output, cache read, cache write and reasoning
  tokens), `cost_usd` and `usage_complete`. The job, and each of its `environment_stats`
  rows, has the totals of the last three, added up as a trace adds its steps: an episode
  that reported no usage is left out, never counted as 0, and `usage` is null when none
  reported any. `usage_complete` is false when a finished episode's trace is missing the
  usage of a model call, or the episode kept no totals at all (a single-turn attempt
  failed outside its trace, the UI stopped while the episode ran, the totals could not be
  stored, or an older version stored it; its own `usage_complete` is then null). The
  tokens are then a lower bound and `cost_usd` is null, as it is when some usage has no
  cost. An episode that ended before its agent could ask a model anything, because its
  sandbox never started or the UI stopped while it was queued, used nothing: it has 0
  `steps`, no `usage` and `usage_complete` true, and the job's totals stay whole. A job
  sent without `prices` has no token prices, so `cost_usd` is then set only for an agent
  whose CLI reports its own cost (Claude Code). A job has no turn or spend limit unless
  you set one. `max_turns` and `max_cost_usd` each bound one episode, not the job: a job of 30
  episodes can spend 30 times its `max_cost_usd`, and more, since the reply in flight when
  an episode reaches the limit is still paid for. An episode that a limit stops is graded
  as it stands, and its `termination` says which limit (`turn_budget` or `cost_budget`).
  A spend limit is more than 0 and needs `prices`: the model's four token rates and where you read them,
  because no price is guessed from a model name. `prices` without a spend limit are taken
  too: each episode's usage is then priced with them in its trace. Claude Code is the
  exception: once the CLI ends and reports its own cost, the trace keeps that one.
  `GET /api/jobs/providers` lists the limits each agent takes under `limits`. An agent
  that asks the model once takes none, and `prices` price its one reply. Codex takes no
  spend limit, since it reports what it used only when its task ends. A job is refused
  with 422 when it sends a spend limit without prices, sets a limit its agent does not
  take, sends a rate that is not a number from 0 to 10,000 USD per million tokens, or has
  a key the server does not know, in `prices` too: a misspelled
  limit would otherwise be no limit. What counts as a turn differs by agent: see
  [Agent harnesses](agent-harnesses.md). The agents on a provider's API ask for the highest
  effort level that the model takes, and ask a model that has no levels without one, as
  [`deepgym screen`](screen.md) does without `--effort`. For a Claude model the job asks
  Anthropic once for its levels and its output limit. One without levels, such as Claude
  Haiku 4.5, may think for as long as that limit lets it. If the answer doesn't tell, as
  behind some gateways, the episodes ask for effort `max` and 128,000 output tokens.
  A job's totals (on its list row, on the job and
  for each environment) count `partial` beside `passed`: the judged episodes that did not
  pass and scored above 0. So `judged - passed - partial` failed with a score of 0.
  A job's episodes, counts, mean score, usage and cost are over the episodes the UI shows:
  queued, running and cancelled ones, and those judged on their own output. So the figures
  on a job's page add up, and `usage_complete` and the "at least" marks there speak of
  those episodes only. What an episode left out spent stays in its trace, and
  `deepgym traces export` writes every trace with its `usage` and `cost_usd`. A job with no
  episode shown is not listed and answers 404.
  `no_verdict` is always 0 and `no_verdict_reasons` empty, kept for clients that read them.
- **Task sets:** group environments, or import a local Harbor task folder as one, and rank
  what attempted them: agents and models, and the solutions scored on the Runs page
  (`/api/tasksets`). `GET /api/tasksets/{id}/tasks` totals each environment over every
  solver, the reference solution's runs included. `reference_score_bins` counts the
  judged ones of those runs apart, per score tenth, so `score_bins` less these is what
  models and pasted solutions scored. `GET /api/environments/{name}/leaderboard` ranks
  them for one environment, in the rows of `GET /api/tasksets/{id}/leaderboard`, pass@k included. A
  row of either says when its solver's latest attempt started, as `last_attempt_at`. The
  environment route answers for every name `GET /api/environments/{name}` loads, for the
  environment that route answers with, and with that route's 404 for any other: a name the
  loader takes for a registered environment (its id in any case, such as `SIGNUP_FORM`,
  its folder, or the path of its folder, such as `computer_use/signup_form`) is that
  environment. Any other name is a gym outside the registry, with the attempts that name
  it. A trace or a run that names its environment by a
  folder two registered environments share counts for neither, where a task set that
  holds only one of the two counts it. The route takes no query parameters (any is
  refused with 422). A path that ends in `/leaderboard` is always read as a leaderboard,
  so `GET /api/environments/{id}` can't read an environment whose own id ends in
  `/leaderboard`; its leaderboard is at `{id}/leaderboard`.
- **Traces:** every trace the server reads, with filters, a step by step inspector and
  per-trace QA checks (see [Traces](#traces) below).
- **Attempts:** `GET /api/attempts` lists every attempt at any environment in one answer:
  the traces, each an attempt by its agent and model, and the solution runs `/api/runs`
  lists, each by the reference solution or a pasted one. Each row has a `solver` (its
  `kind` is `model`, `reference` or `pasted`), a `status`, the `provider` it ran on, the
  verdict and score, a `title` for people (a trace's is its `/api/traces` row's; a
  solution run's is the registered environment's `name` where `environment` is one of its
  `recorded_names`, else `environment`), the `job` whose episode wrote a trace (its `id`
  and `name`, as on `/api/traces`; null for a solution run and a trace no job wrote), and
  the `trace_id` or `run_id` that opens it; its `id` is neither, only unique in the list. A
  solution run is `queued`, `running` or `completed`, and a trace `completed`: a run that
  failed and a trace not graded yet have no verdict, so they are not listed. Filter with
  `kind`, `environment`,
  `agent`, `model`, `verdict`, `status`, `provider` and `job_id` (repeat one to keep either
  value; `job_id` keeps the traces of those jobs) and `group_id`;
  `sort`, `offset` and `limit` work as on `/api/traces`. In newest first order, attempts
  that started at the same instant keep the order of their own list, the traces first;
  `oldest` is that order reversed. `counts` gives the attempts of each solver kind under
  every filter but `kind`, so each is the total that kind alone would list. `facets`,
  `conflicts`, `unreadable` and `unreadable_files` are as on `/api/traces`, with the
  solution runs counted in `facets`.
- **Sandboxes:** live `deepgym-*` containers from Docker and Apple `container`, with kill.
  Cloud sandboxes are not listed.
- **QA:** the reports `deepgym qa` writes to `~/.deepgym/qa/` (or `$DEEPGYM_QA_DIR`).
  `GET /api/qa/rules` answers `{"rules_version": N}`, the QA rules version of the running
  build. Each report in `GET /api/qa` carries the version it was written under as
  `rules_version`, null if it has none. A report whose version is not the build's was
  written under other rules; see [approvals](authoring/approvals.md) for what that means.
  A report with an `outage` at another time than its `created_at` outlived a run that only the
  sandbox provider [kept from deciding](authoring/qa-gate.md#statuses-exit-codes-and-reports):
  the pages show its verdict and say so beside it.
  `GET /api/qa` lists the reports of your gyms only: the one `deepgym build` saved of the
  gym it made, a registered gym's when the environment list shows it, and any other's when
  it tested a folder of yours or your traces or runs name the gym. `deepgym build` saves
  that report by the folder it tested, as `deepgym qa FOLDER` does.
  `GET /api/qa?environment=NAME` gives those of one name. If the list has none, it gives the
  ones the list leaves out, as for a library gym you checked but never ran. The Environments
  page, the QA page and the Overview count the same gyms, each by its newest report; a gym
  with none, one you ran but never checked too, is not checked on all three.

Pages explain the names records carry with the words of `GET /api/glossary`, which reads
the library's own constants, so the UI keeps no copy of them:

- `error_types`: for each `error_type`, `verdict` and `no_verdict`. Show `verdict` on a
  record whose `has_verdict` is true and `no_verdict` on one whose `has_verdict` is false.
  `verdict` is null for every error type but a model fault, since only a model fault comes
  with a verdict. A model fault without a verdict (the verifier exited 2) reads as a
  verifier error, as the per-trace `no_verdict` check says. A name not listed is one a
  verifier made up.
- `terminations`: why the agent stopped, for each `termination` a job episode can carry.
  These words never say whether the episode was graded.
- `checks`: what each QA check shows, the same words as the legend of `deepgym qa`.

## Storage and execution

Runs, episodes, labels and review queues are stored in `~/.deepgym/console.db`, and
datasets are built into `~/.deepgym/datasets` (`--datasets-dir` to choose another). Reference
solutions may run locally, but a pasted solution only runs on your machine with
`--allow-local-exec` (or `DEEPGYM_ALLOW_LOCAL_EXEC=true`); otherwise pick a sandbox
provider.

## Traces

The trace routes read traces from two places as one: the database, which keeps the trace
of each episode recorded from one (`record_episode(tr.trace)`), and the trace files
`dg.trace` writes to the traces directory (`~/.deepgym/traces` or `$DEEPGYM_TRACES_DIR`;
`deepgym console` reads the default one). A trace stored more than once, such as
mid-episode and again finished, in both places or in more than one trace file, is read as
one copy, the one that got furthest, as `deepgym traces export` reads them. The list and
the detail merge the copies the same way, so a trace is listed as its detail shows it, and
a scan, a dataset build and a review queue's trace item read that same copy. A stored
trace that doesn't read as one trace never fails the others: it is left out of the rows,
the total and the filter values, of a scan and of a dataset build, and the trace list,
scan and dataset build routes report every one, whatever was asked:

- `conflicts`: a trace id whose copies disagree (`copies_disagree`, as
  `deepgym.traces.merge_copies` refuses them), or whose id another trace's matches but for
  case (`case_collision`, which exports can't tell apart), with the `episodes` holding its
  copies (none when only trace files hold it), the `sources` its copies are in (`console`
  for the database, `file`) and a `detail`. This covers both places: a trace file that
  disagrees with the database's copy or with another file of the same trace, a trace file
  of an id whose database copies already disagree (the file never brings it back), and ids
  that differ only in case, whichever place each is in. No copy of such a trace is picked.
- `unreadable`: the episodes whose stored trace doesn't parse as a trace, including JSON
  that SQLite's `json_valid` refuses (such as `NaN`), which every route treats alike.
- `unreadable_files`: how many trace files were left out because they could not be read
  (the server log names each): a file with no summary, and a file read in full to merge
  it with the trace's other copies that doesn't read, or that holds another trace by
  then. The trace list reads the one file of a trace from its summary alone, so it still
  lists a trace whose steps don't parse. A scan and a dataset build read that file in full
  too; when it doesn't read they leave the trace out and count the file. A file counted
  here is not counted as a copy. The files of a trace already left out as a conflict are
  not read in full, so each counts as a conflicting copy whether it would read or not.

Routes:

- `GET /api/traces` lists the traces, newest first by start time unless `sort` is set, as
  `{"traces": [...], "total": N, "facets": {...}, "conflicts": [...], "unreadable": [...],
  "unreadable_files": N}`. Each has the summary columns of a Parquet export: `trace_id`,
  `env_name`, `env_variant`, `agent`, `model`, `provider`, `status`, `has_verdict`, `score`
  and `passed` (null without a verdict), `steps`, `usage`, `cost_usd`, `usage_complete` and
  `started_at`; the table columns `id`, `environment`, `verdict` (`pass`, `fail` or
  `no_verdict`), `error_type`, `error`, `duration_ms` and `finished_at`; `sources`,
  where its copies are (`console` for the database, `file`); `title`, for people: the
  registered environment's `name` where `environment` is one of its `recorded_names`, else
  the environment name given to the last console episode recorded from the trace
  (`record_episode(environment=...)`), else `environment`; and `job`, the `id` and `name`
  of the job whose episode was written to it (null when no job's was; the name is empty
  for a job given none). For the trace of a CLI agent's run (Claude Code, Codex), which
  records the whole session as one step, `steps` counts the run's turns (`cli_turns` on
  the detail), 0 when the run recorded no events. The list reads a CLI step's record only up
  to its observation, the CLI's raw output. When the record doesn't parse up to there, or
  its action doesn't validate, the trace is listed with its recorded steps instead (1 for
  one run) and no turns. When it is damaged only after that, the trace still lists its
  turns, though its detail doesn't open. A trace that one file alone
  holds has `usage`, `cost_usd` and `usage_complete` null in the list, since the list never
  parses its steps; its detail has them. A trace with more than one copy, in both places
  or in several files, is read from its files in full, so its row is its detail's, usage
  included. A file that doesn't read in full is left out of the merge: when that leaves
  only the database's copy, the row and the detail are that copy and `sources` is
  `["console"]`. `facets` holds every environment, agent and model across all traces,
  and under `verdicts` how many traces have each verdict (`pass`, `fail`, 0 for one no
  trace has; `no_verdict` is always 0). The filters never change the facets.
  `unreadable_files` counts trace files that could not be read. Filters: `environment`,
  `agent`, `model`, `verdict` and `status`, each repeatable to keep any of its values,
  `has_verdict`, and `job_id`, which keeps the traces of one job, with `offset` and `limit`
  (none by default). `sort` orders the matching
  traces before the page is cut: `newest` (the default), `oldest`, `score-high`,
  `score-low`, `steps` (most first) or `longest`. A tie keeps newest first. A trace with no
  score (nothing judged it) or no duration (still running) comes after those that have
  one, so it never ranks as a 0.
- `GET /api/traces/{trace_id}` merges every copy of that trace id (it reads the database
  rows and the trace files of it and of ids differing from it only in case) and returns
  the list row with `{"trace", "prior_grades", "labels", "episode_labels", "unreadable",
  "termination"}`: the whole trace with its `usage` and `cost_usd` totals; its earlier
  grades, oldest first; its current labels, its steps' included, as `/api/labels/current`
  returns them; the current labels on the episodes recorded from it, in `seq` order; the
  episodes holding a copy that doesn't parse, which is merged without them; and why the
  agent stopped, for the trace of a job episode (the episode's `termination`; null for any
  other trace, while that episode runs, and when it failed). The detail of a CLI agent's
  trace also has `cli_turns`: the run's turns in order, as the page lists them, each with
  its `kind` (`said`, `thought`, `call`, or `reply` for the final reply, which comes last)
  and the `text` the model wrote; a call has its `tool`, its `input` as recorded, its
  whole `output` (null when nothing came back), whether it `returned`, whether the CLI
  said it `failed`, and a command's `exit_code` where the CLI reported one (Claude Code
  reports only codes other than 0). The CLI's own events (session
  start, hooks, retries, rate limits) are not turns, nor are the items in which Codex names a
  call and nothing else (`tool_call`, `sub_agent_activity`). `cli_turns` is null for any other
  trace. Screenshots are inline base64;
  `?screenshots=url` puts in their place the URL of
  `GET /api/traces/{trace_id}/steps/{n}/screenshot`, which serves the PNG (0 the initial
  observation, n what step n produced). An episode numbers its replay frames, not the
  trace's steps: frame k shows step k's observation (the initial one for k = 0) and step
  k + 1's action, when no action was rejected. It answers 409 for an id the list reports
  in `conflicts`, 422 when only trace files hold it and none reads in full, and 404 when
  no copy of it parses or the list leaves it out. A trace not graded yet opens while a job
  episode is still written to it, so the job can be watched live, and the session of a
  headless build, which is never graded, opens from the build's page.
- `POST /api/traces/{trace_id}/qa` runs the per-trace checks (`deepgym.qa.trace_checks`)
  on the merged trace. It and the screenshot route answer 404, 409 and 422 as the detail
  does.
- A browser keeps a screenshot it fetched, from the trace route or from an episode's frame
  route. Both send `Cache-Control: private, max-age=31536000, immutable`, since DeepGym
  never changes a screenshot once it is recorded, and `Vary: X-DeepGym-Token`, so the copy
  is reused only with the token that fetched it. `deepgym console` makes a new token each
  time it starts, so a copy is reused for one run of the server. If you rewrite a trace file
  under the same id, restart the server to see its new screenshots. With a
  `DEEPGYM_CONSOLE_TOKEN` of your own the copies outlast a restart: clear the browser's
  cache too. A review queue's frame route sends neither header: who may read an item is
  decided on each request.

`/api/trace-files` and `/api/trace-files/{trace_id}/qa` serve the trace files alone, as
before; they are deprecated and go once the DeepGym UI reads `/api/traces`.

## Scans

`POST /api/scans` runs rule scanners over the traces the trace list shows, in the database
and the traces directory, as `deepgym traces scan` does:

```json
{
  "scanners": [{"kind": "protected_paths", "name": "tests", "globs": ["tests/**"]}],
  "trace_ids": ["trace0001"],
  "write_labels": true,
  "run_id": "nightly-2026-11-20"
}
```

- `scanners` is the JSON list `--config` takes: `pattern` and `protected_paths` scanners.
  The API doesn't run LLM scanners.
- `trace_ids` picks traces, each scanned once; left out, every trace that reads is
  scanned. Each is the copy its detail shows: a trace file that got further than the
  database's copy is the one scanned. An unknown id gets 404, one in `conflicts` 409, and
  one whose only copy is a trace file that doesn't read in full 422.
- Each scan runs in a new, isolated Python process (`python -I -c`, started in deepgym's
  package folder), so a regex that backtracks for a long time holds neither the server's
  event loop nor its other requests. It never runs your script's `__main__`, never imports
  from the server's working directory, the user site or `PYTHON*` variables (it is sent the
  server's absolute `sys.path` entries instead), and gets its job and returns its report
  as JSON. There is no time
  limit: a scan runs until it finishes or its client leaves. When the client disconnects,
  the process is killed and the request answers 499 (no client is left to read it); a
  request cancelled another way, such as by the server stopping, kills and reaps it too. A
  scan process that ends without a report it can read, such as one killed by the system,
  answers 500 with its exit code, and stores no labels. Starting the process adds a fraction of a
  second to each scan.
- It returns the `ScanReport` (200), with `conflicts`, `unreadable` and
  `unreadable_files` as above: its `run_id`, each scanner's source and version, the traces
  scanned, the findings and the scan errors. A trace a scanner failed on is in `errors`,
  and is not cleared.
- With `write_labels: true` it also stores a label per finding and per scan error
  (`finding_labels`) in one transaction: if the label store refuses one, none is stored and
  the request gets 409. They share the report's `run_id` as `group_id`, so
  `GET /api/labels?group_id=<run_id>` reads them back, and their ids are
  `<run_id>-<n>`. Give `run_id` yourself to retry safely: the same scan of the same traces
  under the same `run_id` stores nothing new, while one that found something else is
  refused with 409.
- Scan reports are not kept; the labels are the durable record. Keep the response if you
  need the report itself.
- Scanners that share a name or are named like a verdict (`passed`, `c1`, ...) get 422, and
  so do an invalid regex and any other `kind`.

## Datasets

Datasets are built into one directory chosen at launch: `~/.deepgym/datasets`, or
`deepgym console --datasets-dir PATH` (`create_app(datasets_dir=...)`), with `~` expanded
and the path resolved once at launch; an empty `--datasets-dir` is refused. A dataset is the
folder `<name>-<version>` in it. Requests name that folder, never a path: a name or version
holding `/`, `\` or `:`, a folder name starting with `.`, or one longer than 221 bytes in
UTF-8 (`deepgym.dataset.manifest.MAX_FOLDER_BYTES`: the 255 bytes file systems allow, less
what the build's staging folder adds) gets 422. No answer holds a path on the server:
paths are relative to the directory, which reads `<datasets>`.

- `POST /api/datasets/build` with `{"spec": {...}, "name": "notes", "version": "1",
  "formats": ["jsonl"]}` builds a dataset from every trace that reads as one, in the
  database and the traces directory, each as the trace list shows it, and every label
  record in the database, as `deepgym dataset build` does, and writes it to `notes-1`
  (201). `spec` is a `DatasetSpec`, and `formats` defaults to `["jsonl"]`. It returns
  `{"dataset": "notes-1", "sha256", "counts", "conflicts", "unreadable",
  "unreadable_files"}`: the SHA-256 of `manifest.json` to publish, and the counts (kept,
  per split, dropped per reason, overridden, unmatched labels, and `unread`: episodes
  recorded without a trace, merged copies, `conflicting_copy` for each copy of a trace in
  `conflicts`, and `unreadable_trace` for each stored trace that doesn't parse and each
  trace file in `unreadable_files`; a copy is an episode or a trace file that holds the
  trace), which the manifest records too. It gets 409 when the folder exists and isn't
  empty or another build created it meanwhile, the datasets directory can't be written,
  Parquet is asked for without pyarrow, no trace reads as one, or the build refuses the
  traces (no trace landed in train while some landed in val or test).
- `GET /api/datasets` lists the folders of the directory by name as
  `{"datasets": [...], "total": N}`, with `offset` and `limit` (none by default). Each has
  `dataset`, `sha256` (of its `manifest.json`), `manifest` as read, not verified, and
  `error`: why a folder has no manifest that reads (none, a symlink, one that isn't a
  manifest, or one that can't be read). Hidden folders, such as a build's staging folder,
  and symlinks are left out. A directory that can't be read gets 409.
- `POST /api/datasets/verify` with `{"dataset": "notes-1", "sha256": "..."}` checks the
  folder against its manifest, and the manifest against `sha256` (either case) when given,
  as `deepgym dataset verify` does. It returns `{"dataset", "valid", "sha256", "manifest",
  "problems"}`: a folder that doesn't match is `valid: false` with every problem listed
  (`DatasetMismatchError.problems`), not an error, and so is one whose manifest is missing,
  a symlink, not a manifest, or can't be read. Without `sha256`, `valid` only means the
  folder is self-consistent. A folder the directory doesn't hold, or a symlink, gets 404,
  and a datasets directory that can't be read 409.

## Builds

The build routes show what `deepgym build` recorded about each build, from
`~/.deepgym/builds/` (or `$DEEPGYM_BUILDS_DIR`).
[The build record](authoring/build-with-an-agent.md#the-build-record) says what a record
holds and what each status means.

- `GET /api/builds` lists the builds newest first as `{"builds", "total", "counts"}`.
  `?status=` keeps one status, and `offset` and `limit` page the list (every build without
  `limit`). `total` counts the builds that match the filter. `counts` has the number of
  builds in each status whatever the filter and the page, with every status as a key.
- `GET /api/builds/{id}` returns one build: what the list gives, and `command` (a line that
  starts the same build, without `--out`), `go_on_command`, `workspace`, `gym_path`, `exit_code`,
  `error`, `environment`, `session`, `files` and `gate`. A key with nothing to say is null.
  `go_on_command` is a line that
  [goes on with a build that ended early](authoring/build-with-an-agent.md#go-on-with-a-build-that-ended-early),
  or checks its gym if only that is missing.
  `gym_path` is the folder of the gym the gate checked. `environment` is what the
  Environments page opens a gym by, and is null for now: that page opens a registered
  name, and no registry holds this folder. `session` is null for an interactive build. For
  a headless one it is `{"trace_id", "events"}` with every stdout line so far, in order: a
  JSON object as it is, any other line as `{"stdout": line}`. `files` lists every file in
  the workspace as `{"path", "bytes"}`, without what the builder wrote there: the guide,
  `REQUEST.md`, `.deepgym-preview/` and `.tmp/`. A file is a regular file with one name: a
  symbolic link, a hard link and a pipe are left out, and no link is followed. `gate` is
  null until the gate has reported, then `{"status", "checks", "mode", "checked_at",
  "environment_sha256"}`. `checks` are the report's checks as `GET /api/qa` sends them,
  each with its `score`, so a page groups them by the same rule as the QA pages.
- `GET /api/builds/{id}/files/{path}` returns one file of the workspace whole, as `{"path",
  "bytes", "text"}`; `text` is null when the file isn't UTF-8. Only a file inside the
  workspace is served, by the same rule. A path with `..` in it, a symbolic link anywhere
  on the path, a hard link, a folder or a missing file gets 404. A file that is there but that the
  server may not read gets 422, which says so.
- `POST /api/builds/{id}/rerun` starts the same source, agent and mode again as a headless
  `deepgym build` in a process of its own, which goes on if the server stops. It answers
  202 with the new build once its record exists. The agent CLI runs on the sign-in of the
  user the server runs as. The new workspace is made beside the old one, named
  `deepgym-build-` and the first 8 characters of the new id. If the folder that held the
  old one is gone, it is made again. The gate's QA report goes where the server reads QA
  reports. What the command prints goes to `<id>.log` beside the records, and so does what
  the agent CLI prints on stderr. Nothing in that file is redacted. It answers 409 with
  the reason when the build can't be started: its source was stored with a part redacted,
  it uses `--mode local` and the server was started without `--allow-local-exec`, or
  `deepgym build` refused to start.

A build the folder has no record of gets 404.

Two limits. `files` leaves out what the server cannot read, and the server's log says so,
once for each kind of error: a folder it may not open, a name in a folder it may list but
not search, and everything below the depth it can walk. That depth is about 1,000 folders
on Python 3.10 and 3.11, and on any Python about as many folders as the server may have
files open. A file whose name has a line break in it is listed, and the file route answers
404 for it.

## Judge agreement

`GET /api/calibration/agreement` measures a judge's stored verdicts on runs against the
experts', from labels only: it calls no judge.

- Pick the runs one way: `run_ids` (comma-separated), `queue_id` (the queue's run items;
  other items are left out), or label filters: the `GET /api/labels` filters prefixed with
  `label_`, such as `label_author=ana&label_current=true`, matched against labels on runs.
  No selection, or more than one, gets 422; an unknown queue 404.
- `judge_author` (required) and `judge_source` (`judge` by default, or `verifier`) say whose
  stored verdicts are the judge's. A run's own verifier result lives in the run
  (its `score` and `passed`), not in labels: `judge_source=verifier` reads only verifier
  labels someone stored, such as through `POST /api/labels`.
- `rubric_sha256` leaves out verdicts recorded against another rubric hash, the experts'
  and the judge's; those recording none are kept. Without it, verdicts against different
  rubrics are pooled: `rubric_hashes` and `judge_rubric_hashes` show whether they are.
  `judge_rubric_version` keeps only the judge's verdicts recorded with that
  `rubric_version` (a judge prompt version, say); those recording another or none are left
  out.
- The experts' side is `labeled_answers`: the experts' majority on each verdict. Each judge
  call, the judge's verdicts on a run sharing a `group_id`, is one judged run: it passes
  when its `passed` is true, and a check is MET when the judge marked it true.
- It returns the numbers a `CalibrationReport` computes from those: `overall`, `blind` and
  `assisted` (the judge's pass against the experts', with TPR, TNR, agreement, precision,
  F1 and kappa), `check_agreement` per check and `check_summary`, `self_consistency` and
  `check_consistency` over repeated calls, `blind_baseline` and `assisted_baseline`,
  `tied_answers`, `check_ids`, and `answers`, each run kept with the experts' labels and the
  judge's calls. `expert_only_checks` lists the check ids the experts gave that the judge
  never did, which count in no judge number. `judged_calls`, `no_passed_calls` and
  `no_judge_runs` count the calls used, the calls left out and the runs left out.
- `skipped` lists every run, expert, verdict and judge call left out, in the order of the
  runs, with the reasons `labeled_answers` gives and, for the judge, `rubric_mismatch`
  (another rubric hash or version), `no_passed` (a call without `passed`), `no_judge` (no
  call with `passed` on the run, which is left out) and `missing_checks` (a call that gave
  some check ids but not every one the judge gave on these runs: its check verdicts are left
  out, its `passed` kept).
- `rubric_hashes` and `no_rubric_hash` count the rubric hashes on the experts' verdicts
  used; `judge_rubric_hashes`, `judge_no_rubric_hash`, `judge_rubric_versions` and
  `judge_no_rubric_version` count the hashes and versions on the judge's.

An unknown or repeated query parameter is refused with 422 on every route above, with a
sentence as `detail`.

Any other request that fails validation gets 422 with a list of errors under `detail`,
each with a `type`, a `loc`, a `msg` and the refused `input`. When an input can't be
written as JSON (it holds `NaN` or an infinity, as `1e400` reads, or it is nested too
deep), every error of that answer comes without `input`.

A request that a DeepGym error ends gets 500 with the error's text as `detail`, its
credentials redacted. The page shows it, and the server's log gets it in one line, with the
error's class. `GET /api/environments`, `/api/qa`, `/api/traces` and `/api/attempts`, and an
environment or a trace by its id, answer this way while a `registry.json` in the DeepGym
folder does not read: the text names the file, what is wrong with it and what to do. The
lists and totals of runs go on with the other registries.

## Security

The DeepGym UI has no login, so other websites can't drive it:

- Every `/api` call needs the per-launch token the server writes into its pages, sent as
  `X-DeepGym-Token`.
- Writes from other origins are refused, and so are write bodies that aren't JSON.
- Bound to `127.0.0.1` or `localhost` (the default), it only answers requests addressed to
  localhost. Bound to any other host, it doesn't check the Host header.
- No page can be shown in a frame, by another site or by this one. Every HTML page (a file
  named `.html` or `.htm`) and `/docs` are sent with
  `Content-Security-Policy: frame-ancestors 'none'` and `X-Frame-Options: DENY`, so a site
  can't draw the UI under its own buttons and steer your clicks. A tool that shows pages
  inside a frame, such as an editor's preview pane or a notebook `IFrame`, can't show the
  UI either: open it in a browser tab.
- No page of the UI shows the home folder or the login name of the account the server runs
  as, read from that account's own entry, not from `HOME`: a record often holds them (an
  agent's `pwd`, the owner column of `ls -la`, a traceback). Without an entry (Windows, or a
  user id a container makes up), both come from the environment variables `USERPROFILE` or
  `HOME`, and `USERNAME` or `USER`. A path that starts with the home folder shows as `~`, and
  the login name standing as its own word shows as `<user>` in any letter case, since a login
  is most often its owner's name; a longer word that holds it, such as `annual` for `ann`,
  stays as it is. A login that is also an everyday word is hidden wherever that word stands
  alone, the UI's own labels included. Only the screen changes: the API answers with the
  records as stored, and a copy button copies the text as it was recorded. Every UI page
  names both in `<meta name="deepgym-home" content="...">` and
  `<meta name="deepgym-user" content="...">`, and leaves out a login that many machines
  share, in any letter case (`root`, `user`, and `agent`, the sandbox user of Harbor
  tasks), a home folder at the root of a file system (`/`, `C:\`) and a name that is not
  UTF-8. The API reference at `/docs` names neither: its Try it out shows records as
  stored.

## API reference

`/docs` lists the API routes and lets you try calls; they carry the launch token. The page
works with no network: Swagger UI ships in the package, with its Apache-2.0 license next
to it in `deepgym/console/swagger_ui/`. The page loads no file from another site.

Screenshots the UI showed stay in the browser's cache, on disk in that browser profile,
after the server stops. A screen can show a secret: on a shared account use a private
window, or clear the browser's cache.

## Building the UI

The UI lives in `console-ui/` (Next.js static export, built with bun). `pip install deepgym`
already includes the built UI. From a clone, install bun first (a separate tool that pip does
not install), then build the UI once with `cd console-ui && bun install && bun run build`.
`bun install` downloads packages from the npm registry, so it needs network access.

## Serving your own UI build

To run a different static export against the same API, pass its folder, or set
`DEEPGYM_CONSOLE_UI_DIR` to it:

```bash
deepgym console --ui-dir ./my-ui/out
```

The folder must hold an `index.html`; if it doesn't exist or has none, `deepgym console`
refuses to start rather than serve the bundled UI. It is served the way the bundled UI is: every
HTML page gets `<meta name="deepgym-token" content="...">` before its first `</head>`, after
the account's tags (see [Security](#security)), is
never cached and can't be shown in a frame (so your pages can't frame each other), and
other files are served as they are. Your pages read the token from that
tag and send it as `X-DeepGym-Token` on every `/api` call; the rules under
[Security](#security) apply unchanged. From Python, pass `create_app(static_dir=...)`.

Point it only at a folder you trust and that only you can write to. Everything in it is
served as it is on disk, without the token, to anything that can reach the port (dotfiles
too; symlinks out of the folder are refused). Any page or script in it runs on the
server's origin, can read the token and can call the whole API, which with
`--allow-local-exec` runs code on this machine.
