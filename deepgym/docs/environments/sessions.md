# Multi-turn sessions

This page covers live multi-turn sessions: one sandbox kept alive for a whole episode,
actions applied step by step, and a final verifier that scores the state the agent left.
It covers the Python API, writing a multi-turn environment, step rewards, and running
sessions over HTTP.

## The session API

```python
from deepgym import Action, DeepGym, MultiTurnEnvironment

env = MultiTurnEnvironment(
    task='Write the word hello into notes.txt, then send done.',
    final_verifier_code=(
        'import json, pathlib\n'
        'p = pathlib.Path("notes.txt")\n'
        'ok = p.is_file() and p.read_text().strip() == "hello"\n'
        'print(json.dumps({"score": float(ok), "passed": ok}))\n'
    ),
)

dg = DeepGym(mode='docker')   # or 'apple', 'modal', 'e2b', 'daytona'; 'local' isn't isolated
with dg.session(env) as session:
    obs = session.start()
    obs, reward, done = session.step(Action(action_type='bash', content='echo hello > notes.txt'))
    obs, reward, done = session.step(Action(action_type='done'))
    result = session.score()
print(result.score, result.has_verdict)
```

- `start()` writes the environment's files, runs its setup, and returns the first
  observation. `step(action)` returns the new observation, the step reward and whether
  the episode is done. `score()` runs the final verifier.
- Or in one call: `trajectory, result = dg.run_episode(env, agent)`, where `agent` maps an
  observation to the next action.
- Shell actions are `code` (Python), `bash` and `write_file` (`path` relative to the work
  directory), plus `done`. Commands run under bash and report `exit_code` in the
  observation's metadata. They start in the work directory. If that is no longer there, a
  `bash` command runs in an empty one, and its output says so first.
- The episode ends on `done`, or when an action's output has a line `DONE` (or a JSON
  line with `"done": true`). With `step(action, only_done_ends=True)`, as DeepGym's own agents
  call it, no output ends it. An environment that sets `max_steps` also ends it after that
  many steps; by default there is no step limit. An episode the limit ended is still
  graded on the state it reached, with `truncated` set on the result and its trace. Each
  action has `timeout_per_step` seconds (default 30); setup has `setup_timeout`
  (default 120). A command that takes longer is stopped: the observation is what it had printed,
  then `[timed out after 30s]`, and a line `DONE` in it does not end the episode. Python holds
  back what it prints, so a script shows it only under `python -u`. Of more than 100,000
  characters, as a loop without an end prints them, the observation has the first and the last
  50,000, cut between lines, and says how many are left out.
- `trajectory` holds every (observation, action) pair and the step rewards. Without a
  step verifier each step's reward is a placeholder 0.0, and `trajectory.step_verified`
  is False to say so.
- One session runs one episode; open a new one per episode. Concurrent calls on a session
  queue up.

Computer-use environments use the same API with GUI actions; see
[computer use](computer-use.md). To keep an episode as training data, record it with
[`dg.trace()`](../traces.md).

## Harbor sessions

For a [Harbor task](importers.md#harbor-cli-sessions), use a CLI agent on E2B
with `dg.run_episode(task, agent)`. To submit one Bash script, use
`dg.run(task, script)` on E2B or in default mode on Modal. Modal's sandbox
cannot create the PID and network namespaces required for strict mode and
lacks a kernel setting required to protect the CLI. DeepGym refuses both cases
before opening the sandbox.

Modal has no offline, unprivileged Bash mode. Use E2B strict mode for training.
**Modal can score a correct answer 0.** For a shared task with no output paths, the
fresh Modal grader receives only the work directory and `/logs/artifacts`. If tests need
another file, use E2B for a full snapshot. Tests that need a running service [start it
themselves](importers.md#tests-that-need-a-service) in `test.sh`: on E2B the grader
stops a non-root agent's processes first.

### Strict mode

**Use `strict=True` for training on public tasks.** With internet access an agent can
fetch public solutions. Scores from online and offline runs are not comparable.

| Setting | Default | `DeepGym(mode="e2b", strict=True)` |
|---|---|---|
| Agent account | `[agent].user`, otherwise the image's `USER`, falling back to root | Unprivileged `dgagent` |
| Public internet | Follows the task's network policy | Off, including provider search and URL inputs |
| Process context | `vm`, with access to the VM's service manager | `isolated`, with private PID and mount namespaces |

If a request names an existing hosted container or another provider resource by ID,
that resource uses its own network settings, which the relay cannot see.

In default mode, use only trusted tasks and agents. A root agent can change programs
and libraries the grader runs. DeepGym stops the supervised CLI and its descendants,
but services started by the VM's service manager can keep running into grading. This
includes grading in a fresh sandbox restored from an E2B snapshot. There the grader
stops every process of the agent's user before it stages the tests, unless that user is
root, and only root can read the tests. Keep provider credentials on the host.

Strict mode prevents the agent from replacing root-owned system programs and stops
its entire process namespace before grading. Strict CLI runs require
`host_relay=True` and refuse `allow_model_credentials=True`. The CLI can call its
model through the relay. When the task denies public internet or strict mode is
on, the relay accepts only the CLI tool types `function`, `custom`, `namespace`
and `tool_search`, plus custom tools without a type. It checks nested tools
and additions during a conversation. Other types get HTTP 403 naming the
type until explicitly supported. This includes web search, web fetch, MCP,
shell and code interpreter tools, regardless of their network settings.

The relay refuses `mcp_servers`, affirmative MCP approvals and sources of type
`url`. String values in fields named `url` or ending in `_url` or `_uri` must
start with `data:`. This covers media, files, citations and results. The
relay skips provider-written `output_text.annotations`, parameter schemas
and model-written tool inputs, arguments, actions and patch operations.
File IDs and ordinary text can still pass.
Harbor imports cannot opt into `cli_web_search`. Strict mode rejects that
setting on other environments before allocating a sandbox.

The grader has its own [network policy](importers.md#harbor-images-and-network)
and may execute submitted code, so use trusted tests. For console jobs, start the
server with `DEEPGYM_HARBOR_STRICT=1` to select the same mode. The setting accepts
boolean values such as `true` and `false`, `on` and `off`, or `1` and `0`, ignoring
case. DeepGym refuses an unknown value before it can start an agent.

In both modes the CLI gets the earlier of the task's `[agent].timeout_sec` and
the time remaining under `Budget.max_seconds`. An omitted limit adds no deadline.
At the deadline DeepGym grades the current state, sets `truncated=True` and
reports `time_budget`. The recorded conditions name the limit that stopped the
run in `time_limit` (`agent.timeout_sec` or `Budget.max_seconds`).

The trade-off is task compatibility. In a 20-task E2B sample, six references missed
under strict conditions. Five encountered permission or installation failures. One
missed a timing threshold and passed five later repeats.

Check `session.trajectory.harbor`, `trace.provenance.harbor` or the entry's `harbor`
object in a dataset manifest. Each records `agent_user`, `agent_network` (public
internet) and `process_context`. For snapshot grading, `snapshot_mode` is `full`,
which includes memory and disk. The grade includes these settings in `metrics`.
For Bash on Docker, Apple containers and Daytona, `isolated` means the agent
actually ran in private PID and mount namespaces. With only the provider's
sandbox boundary, `process_context` is `sandbox`. Both use the unprivileged
account and keep the agent offline.

When Harbor records a sandbox failure, `metrics['failure_phase']` identifies
the operation (`agent`, `collect` for the task's [collect hooks](importers.md#collect-hooks),
`archive`, `snapshot`, `grader`, `grader_setup` or `reward`).
`metrics['failure_kind']` names the cause, such as `OSError` or `HTTP 503`.
Check `has_verdict` to distinguish a judged zero from a provider outage.

## Backends and isolation

Every provider runs sessions. Outside the Harbor VM mode above, sandbox agents run as an unprivileged
`dgagent` user in a loopback-only network namespace. Verifiers run offline as a separate
`dgverifier` user, with `python -I`, from a file only that user can read, so the agent
can't read, swap or hijack them, and leftover agent processes can't read or forge the
score.

`mode='local'` runs the agent's actions on your machine without isolation; use it only
for agents you trust.

## Writing a multi-turn environment

`deepgym new NAME --kind multi-turn` scaffolds a working one (see
[authoring](../authoring/new-check-qa.md)). The fields:

| Field | What it is |
|---|---|
| `task` | The prompt the agent sees. |
| `files` | Files written into the work directory before setup: text, or bytes for a file that isn't text, such as a SQLite database. Each is named by its path in the work directory; an absolute path, or one with `..`, is refused. A local file's `Path` is read in when the environment is made, a relative one from the folder the process runs in, so name a file beside your code as `Path(__file__).with_name(...)`; in JSON a file of bytes is `{"base64": ...}`. In an environment folder, a file that isn't UTF-8 text, or holds a NUL byte, is kept as bytes. |
| `setup_script`, `setup_code` | Bash, then Python, run after the files are written; the setup output is the first observation. A setup step that exits non-zero raises `SandboxError`. |
| `step_verifier_code` | Optional; runs after every step and returns its reward. |
| `final_verifier_code` | Scores the final state. |
| `stop_agent_before_grading` | Kills every process the agent left running before the final verifier, so none can change what it grades or starve it. For a Linux env graded only on files the agent wrote: `deepgym.session_env.as_session_env` sets it. Leave it off when the verifier grades a service the agent started. In a sandbox it also limits the agent's commands to 512 processes and threads at once (measured on E2B only; see `deepgym.session.AGENT_TASKS`), and a sandbox whose own limit is lower is refused when the session starts. Windows envs can't set it. |
| `max_steps`, `timeout_per_step`, `setup_timeout` | Limits. |
| `allowed_actions` | The action types the agent may use; anything else raises `ActionError`. |
| `image` | The image the sandbox boots from. |

A name that the class has no field for, such as `timeout`, is ignored. Python warns once, at the
line that makes the environment, and for usual names it says what to use instead.
`Environment(...)` warns too.

Verifiers print protocol JSON, with or without a `__main__` block. In a single-turn
environment, a verifier needs that block to print it, or it returns its result (see [verifier
shapes](../authoring/verifiers.md#verifier-shapes)). A score only counts if the verifier exits
cleanly (0, or 1 for a failed run), and a score printed before a crash is never kept. A
verifier that crashes, or that a signal kills, before it opens a file in the agent's work
directory or starts the agent's code has no verdict; after that it was handling the agent's
work, so it gives a 0 (`solution_error`). A final verifier
that can't be put in place or started, or can't start the agent's code, because the disk
is full (too little space or inodes) is the agent's judged 0 (`policy_sandbox_failure`)
once the agent has acted, since the agent shares that disk; before, it has no verdict.
At E2B, where each sandbox has a disk of its own, so is a final verifier that itself fails for lack
of space, if the disk had room after the setup, was full when grading began, and the agent sent an
action in between. The result's `output` says how much was left. Right work gets this 0 too if the
verifier needs more room than that. In local mode and in containers, where sessions share a disk,
and with every other provider, such a failure has no verdict.
Only stdout counts,
so a JSON line on stderr can't replace the verdict; stderr is kept in `RunResult.stderr`.

The final verifier starts in the agent's work directory, so it finds the agent's files by their
relative paths, as in `Path('notes.txt')`. Let the task ask for files there, not in the home
folder. If the directory is no longer there, the verifier starts in an empty one. In a sandbox, `~`
is a folder of the verifier's own, and `DEEPGYM_AGENT_HOME` holds the path of the agent's home
folder. In local mode that isn't set: `~` is your own home folder there, for the agent and for the
verifier, and what the agent writes into it stays.

Session verifiers that grade the agent's code load it with `load_solution` too, so it runs
isolated from the verifier: locally in the same sandbox as single runs, and in sandbox
images with sudo (Daytona's default has it) as a third user, `dgsolver`, with its groups
cleared, no-new-privs and an empty capability bounding set. Images without sudo, such as
the default `python:3.12-slim`, have no `deepgym_solution` in sessions, and neither do
Docker sessions: Docker runs them with no-new-privileges, which blocks sudo.

## Grading the agent's reply

A final verifier finds the agent's final reply in the file named by `DEEPGYM_FINAL_REPLY`:
what the agent said when it finished, apart from anything it did in the sandbox. Use it for
a task whose answer is the reply itself.

```python
import json, os, pathlib

reply = pathlib.Path(os.environ['DEEPGYM_FINAL_REPLY']).read_text(encoding='utf-8')
ok = reply.strip() == 'Schmidt'
print(json.dumps({'score': float(ok), 'passed': ok}))
```

- Say in the task how the reply has to look, as in "Reply with the last name only", and compare the
  whole reply. With `'Schmidt' in reply`, a reply that lists several names would pass, too.
- The agent harnesses hand over their final reply (see
  [agents](../agent-harnesses.md)): the last message of a Claude Code or Codex run, or the
  closing text of an API agent. An episode driven through `step()` gives its reply as the
  `content` of its `done` action, which also works in `reference_actions.json` and over
  HTTP. `session.reply(text)` sets it directly; with `recorded=`, `Session.final_reply`
  and a trace keep that copy in its place. The last reply given counts. The API tool and
  computer-use agents hand over theirs whole. Claude Code and Codex hand over theirs with
  only the run's own secrets redacted (the key, the workspace id, a host relay's
  credentials), so a value in it that only looks like a credential reaches the verifier
  as the model wrote it, and record it redacted against all their run printed (see
  [Credentials in traces](../traces.md#credentials-in-traces)). A Claude Code or Codex run
  that fails in the sandbox (its supervision or its cleanup) after replying never reaches
  the final verifier: `score()` returns the result that failure fixed, the agent's
  judged 0 (`policy_sandbox_failure`) or no verdict for a provider or network failure
  (but for a poll the sandbox provider garbled, and one that holds up the polls of a run
  with no deadline for two minutes while the host is awake: see
  [agent harnesses](../agent-harnesses.md)), whatever the reply said.
- The file is always there, and empty when the agent gave no reply. So an agent that does
  nothing fails a task that needs an answer, as long as the verifier grades the reply: a
  check that only compares the sandbox with how setup left it passes an agent that did
  nothing.
- The file is UTF-8 text, kept out of the agent's work directory. In a sandbox it is in the
  verifier's folder, which the agent can't enter.
- Reading it counts as reading the agent's output, also when the agent replied without
  acting: a verifier that then crashes, hangs or prints no verdict scores 0, as in the next
  section.
- A reply is not an action in the sandbox. When the agent replied and took no action, a
  sandbox that dies under the final verifier, or a verifier timeout whose output was lost,
  has no verdict: the agent never touched the sandbox, so neither is its doing. A `done`
  action counts as an action, also when it carries the reply.
- A [trace](../traces.md#what-a-trace-holds) keeps the reply as `trace.final_reply`, with
  tool credentials and values that look like credentials redacted, so the task can be
  graded again from the trace unless the reply held such a value.
- A step verifier does not get it.

## Step rewards and verdicts

- A step verifier gets the step's output in the file named by `STEP_OUTPUT_PATH` and the
  step number in `STEP_NUMBER`, and prints a float or protocol JSON. `session.step_verdict`
  holds its last output and exit code.
- A step that fails after its action may have run ends the episode: `step()` raises, the
  action stays on the trajectory with no step reward (so `step_rewards` is one shorter
  than `steps`), and `score()` returns the result that failure fixed instead of running
  the final verifier. Only a failure that is ours for certain has no verdict
  (`deepgym.session.failure_result`): a provider, network or auth failure (under a
  [desktop](computer-use.md#desktop-failures) action or screenshot once the agent's first
  action is sent, one that something in the sandbox could cause scores 0 as
  `desktop_action_failure`: on E2B a display command that fails or doesn't finish in time,
  or a screenshot that prints no whole PNG, and on Daytona or Windows a computer-use call
  that fails or doesn't finish in time), a step
  verifier that couldn't run or failed (bad output, exit 2, an `error_type` that isn't the
  model's fault, or a timeout before it read the agent's output), or the provider retiring
  the sandbox at the end of its lifetime, unless the agent's own actions took at least half
  the session's time. A failed step verifier reports `verifier_error`, `timeout` if it ran
  out of time, or `invalid_score` for a NaN or out-of-range score. Anything else follows
  from the agent's actions (its sandbox died, a write failed, even with a disk or I/O error,
  since the agent can fill the disk or plant a link, its files blocked the step's output)
  and scores 0 with `error_type='policy_sandbox_failure'`.
- A step or final verifier that times out after reading the agent's output (it opened a
  file, listed a folder or started a program in the work directory or on a file there, or
  started the agent's code) is a judged 0 with `error_type='solution_timeout'`; for a step
  verifier that is the step's reward, and the episode goes on. One that is killed, or
  gives no verdict, after reading it is a judged 0 with `solution_error` (unless the
  agent's code failed to launch), and so is a timeout whose output was lost. For one that is
  killed, `metrics['verifier_exit_code']` holds its exit code. A program that Python's `platform`,
  `uuid` or `ctypes.util` or the `distro` package starts to learn about the system, as some API
  clients have them do, doesn't count as reading.
- In local mode a verifier can ask a model. Let it ask something short before it opens the agent's
  work or reply: if the model's server is down then, the run has no verdict. Once it has read
  either, the same failure is a judged 0. In a sandbox a verifier has no network. If only the
  agent's reply counts, give `session.final_reply` to the [rubric judge](../training/rubric-judge.md)
  instead, in any mode: it runs outside the sandbox, and if its model is down, the run has no
  verdict.
- A rejected action (not allowed, a `write_file` to a path that no file can have, or the
  agent's own files in its way) raises `ActionError` and the episode goes on.
- `run_episode` returns the result a failed step fixed instead of raising.
- A sandbox that dies under the final verifier scores 0 (`policy_sandbox_failure`) once the
  agent has acted.
- A run whose container stopped before the agent's first action has no verdict, since the image's
  own program [can end it](../sandboxes.md#docker-and-apple-container).
- With `stop_agent_before_grading`, a stop that fails (a process of the agent's is still
  running 10 minutes after it) is the agent's judged 0 once it has acted, unless the
  provider or the network failed; before, it has no verdict.
- An environment with no `final_verifier_code` has no verdict: `score()` returns
  `error_type='no_verifier'`, so trainers mask the episode.

See [the reward contract](../training/reward-contract.md).

## Sessions over HTTP

`deepgym serve` exposes sessions to trainers in any language:

```
POST   /v1/sessions                {"environment": "todo_list", "variant": 3}  -> session_id, observation
POST   /v1/sessions/{id}/step      {"action_type": "type", "content": "Pay rent"}
POST   /v1/sessions/{id}/score     -> RunResult
DELETE /v1/sessions/{id}
```

- `environment` can also be an inline `MultiTurnEnvironment` spec; the API refuses one
  that sets an `image` or a `snapshot`. A starting file of bytes goes in its `files` as
  `{"base64": ...}`; a string there is always the file's text.
- At most 100 sessions run at once (429 above). Sessions idle for 30 minutes are closed
  by a sweep that runs every 60 seconds, and the server tries to close every session on
  shutdown.
- If deleting a session's sandbox fails, `DELETE` answers 502 and the session keeps its
  id and slot, so the delete can be retried; the sweep retries it too, up to 10 attempts.
  After that its sandbox id is logged as an error, the slot is freed, and `/health`
  counts it in `leaked_sandboxes`.

Server setup and the other endpoints are in the [API server](../api-server.md) docs.
