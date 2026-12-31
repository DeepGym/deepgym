# Examples

Worked examples, starting with real tasks: bug fixes from an open-source library's history,
Harbor datasets, desktops and coding-agent CLIs. Then come sessions and traces, writing your
own gyms, scoring batches and each trainer integration.

## Score a repo-level patch

The `oss_python_fixes` gyms are bug reports from the history of an open-source Python
library (more-itertools), each with the source files its fix touches. The model answers
with a unified diff, graded on cases from the project's tests and the bug report: the ones
the upstream fix made pass, and the ones that passed before it. They run locally as is:

```python
from deepgym import DeepGym, load_environment

env = load_environment('oss_python_fixes/range_equality')
result = DeepGym(mode='local').run(env, model_output=env.reference_solution)
print(result.score)   # 1.0: the upstream fix
```

SWE-bench Pro tasks apply the model's diff to a whole repository and run its tests, so
they need a sandbox provider. This example needs `deepgym[daytona]`, `DAYTONA_API_KEY`, and
the values of your task in place of these:

```python
dg = DeepGym(mode='daytona')   # clones the repo, so the sandbox needs network
env = load_environment('swebench_pro')

result = dg.run(
    env,
    model_output='''```diff\n... unified diff ...\n```''',
    repo='owner/repo',
    base_commit='abc123',
    test_patch='diff --git ...',
    test_commands=['pytest -q tests/test_bug.py', 'pytest -q tests/test_smoke.py'],
)
```

The hidden tests are restored after the diff, and a diff that touches tests or test
infrastructure scores 0 with `error_type='test_infra_tampering'`. More in
[importers][importers].

## Import Harbor tasks

Harbor task folders (`instruction.md`, `task.toml`, `tests/test.sh`, an image or
Dockerfile) run as environments whose answer is a bash script. List and parse the first five
tasks of a dataset on the Hub:

```bash
deepgym harbor import harborframework/terminal-bench-2.0 --limit 5
```

Export a gym as a Harbor task, import it back as `mine/range_equality`, and run the QA gate on
it. The last command needs Docker running. In it, the reference `solve.sh` passes and a no-op
fails, and the verdict is `INCONCLUSIVE` until the task has [a shortcut of its own that earns
nothing][harbor-qa]:

```bash
deepgym harbor export oss_python_fixes/range_equality --out ./harbor-tasks
deepgym harbor import ./harbor-tasks --register mine
deepgym qa mine/range_equality --mode docker
```

The script runs as an unprivileged user with no network, and a fresh sandbox from the same
image grades a copy of its work directory, so nothing the agent leaves in its sandbox is in
the tests or the reward folder. More in [importers][importers-harbor].

## Drive a desktop with a computer-use agent

Computer-use tasks boot a locked-down desktop on E2B or Daytona and score what the agent
changed. For this example install `deepgym[daytona,anthropic]` and set
`DAYTONA_API_KEY` and `ANTHROPIC_API_KEY`.

```python
from deepgym import DeepGym, load_environment
from deepgym.agents import AnthropicComputerAgent

dg = DeepGym(mode='daytona')
env = load_environment('settings_tabs', variant=3)

result, grade = dg.run_episode(env, AnthropicComputerAgent(model='claude-opus-5-5'))
print(grade.score, result.termination_reason, result.turns)
```

The run has no turn, time or USD limit unless you pass `budget=Budget(...)` (from
`deepgym.agents`); the environment's own `max_steps` still ends the episode.
`OpenAIComputerAgent` works the same way. Your own agent can be any callable that maps an
observation (`obs.screenshot` is a base64 PNG) to an `Action`: clicks, typing, keys,
scrolls and drags in screenshot pixels. More in [computer use][computer-use].

## Run Claude Code or Codex in the sandbox

`ClaudeCodeAgent` drives the Claude Code CLI (`claude -p`), not the Claude Agent SDK. The
CLI runs headless inside the session's sandbox as an unprivileged user, and DeepGym scores
the state it leaves. This example needs `deepgym[daytona]`, `DAYTONA_API_KEY`,
`ANTHROPIC_API_KEY`, a snapshot of yours that has the CLI, and the code of your verifier in
`verifier`:

```python
from deepgym import DeepGym, MultiTurnEnvironment
from deepgym.agents import ClaudeCodeAgent

env = MultiTurnEnvironment(
    task='Fix the failing test in the repo, then stop.',
    snapshot='my-snapshot-with-claude-code',   # the CLI must be installed in the image
    allowed_actions=frozenset({'cli', 'done'}),
    cli_provider_egress=True,                   # lets the provider proxy reach its API
    final_verifier_code=verifier,
)
agent = ClaudeCodeAgent(model='claude-opus-5-5', allow_model_credentials=True)
result, grade = DeepGym(mode='daytona').run_episode(env, agent)
```

The agent's network reaches only the provider's API host, through a proxy outside its
namespace, and every process it started is stopped before grading. The provider key is
readable by the model, which is why `allow_model_credentials` must be set. `CodexAgent`
works the same way. No turn, time or USD limit applies unless you pass
`budget=Budget(...)`, and both CLIs start at their top reasoning effort.
Supported CLI versions live in one place
(`deepgym.agents.SUPPORTED_CLIS`), and `cli_install_command()` gives the install line for
your image. More in [agents][agents].

## Run a multi-turn session

One sandbox stays alive for the whole episode. This minimal session runs locally as is:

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

dg = DeepGym(mode='local')   # local sessions aren't isolated: use a sandbox for real agents
with dg.session(env) as session:
    obs = session.start()
    obs, reward, done = session.step(Action(action_type='bash', content='echo hello > notes.txt'))
    obs, reward, done = session.step(Action(action_type='done'))
    result = session.score()
print(result.score)   # 1.0
```

Agents act with `code`, `bash`, `write_file` and `done`; an optional step verifier rewards
each step. `dg.run_episode(env, agent)` runs a whole episode in one call. More in
[sessions][sessions].

## Record and export traces

Record an episode as training data while it runs, then export it (continues the session
example):

```python
from deepgym.traces import AgentMeta, TraceMessage

agent = AgentMeta(name='react-shell', model='Qwen/Qwen3-8B', sampling={'temperature': 0.7})
with dg.trace(env, agent) as tr:
    obs = tr.start()
    reply = [TraceMessage(role='assistant', content='echo hello > notes.txt')]
    tr.step(Action(action_type='bash', content='echo hello > notes.txt'), reply)
    tr.step(Action(action_type='done'))
    tr.score()
```

The second of these commands needs `deepgym[traces]`:

```bash
deepgym traces export --format jsonl --out traces.jsonl
deepgym traces export --format parquet --rows rl --out rl.parquet
deepgym traces export --format atif --out atif/ --only-valid
```

The first writes whole traces, the second rows for verl and TRL, and the third ATIF documents.
Each event is written to `~/.deepgym/traces/` as it happens, so a crash keeps the steps
taken so far. A trace without a verdict is flagged, or left out with `--only-valid`.
More in [traces][traces].

## Write an environment

```bash
deepgym new my_gym --kind function
deepgym check ./my_gym
```

The other kinds are `script`, `repo-patch` and `multi-turn`. Edit `task.md`, the reference,
`expected()` in `verifier.py` and `variants.py`, then run these. The third needs Docker running:

```bash
deepgym check ./my_gym
deepgym qa ./my_gym
deepgym qa ./my_gym --mutants --mode docker --approve --by "Jane Doe"
deepgym register ./my_gym
```

`deepgym new` writes a working example that passes every check, so you start green and
change one thing at a time. `deepgym qa` tries the reference several times, an empty answer, a
stub and reward hacks. `--mutants` fails a verifier that passes any small mutation
of the reference (locally a code mutant runs under `sandbox-exec` on macOS or `bwrap` on Linux;
elsewhere use `docker`, `modal` or `e2b`, and for a `multi-turn` gym that grades code always
`e2b`). `--approve` writes a read-only `approval.json` with the QA report and a hash of every
file, and `deepgym check` fails once the folder changes. `deepgym register` links
the folder as `local/my_gym`, the name the training examples below load. More in
[authoring][authoring], [the QA gate][qa-gate] and [approvals][approvals].

## Write a verifier

The smallest environment in code: a task, and a verifier that loads the answer and checks
it.

```python
from deepgym import DeepGym, Environment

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
result = DeepGym(mode='local').run(env, model_output=answer)
print(result.score)   # 1.0
```

`load_solution` runs the answer in a separate, isolated process and only plain data comes
back, so in a sandbox, or locally under `sandbox-exec` or `bwrap`, it can't read the
expected answers, print a fake score or patch the verifier. More in [verifiers][verifiers].

## Score a batch for GRPO

Score a group of completions in parallel and keep runs without a verdict out of the group
statistics:

```python
from deepgym import DeepGym, load_environment

dg = DeepGym(mode='local')
env = load_environment('oss_python_fixes/range_equality')

completions = [env.reference_solution, '']   # the upstream fix and an empty answer
batch = dg.run_batch(env, completions, max_parallel=8)

rewards = [r.score if r.has_verdict else None for r in batch.results]   # [1.0, 0.0]
print(batch.avg_score, batch.judged_count, batch.no_verdict_count)      # 0.5 2 0
```

`batch.avg_score` and `batch.passed` count a run without a verdict as a failed 0;
`judged_mean_score` and `judged_pass_rate` leave it out. `RewardFunction(env)` wraps the
same thing for any framework. More in [the reward contract][reward-contract].

## Train with TRL

This example needs `trl`, a GPU, Docker running, and `my_gym` registered as
[above](#write-an-environment):

```python
from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

from deepgym import DeepGym, load_environment
from deepgym.integrations.trl import make_trl_reward_fn

env = load_environment('local/my_gym')   # registered with deepgym register
reward_fn = make_trl_reward_fn(env, DeepGym(mode='docker'))

trainer = GRPOTrainer(
    model='Qwen/Qwen2.5-0.5B-Instruct',
    reward_funcs=[reward_fn],
    args=GRPOConfig(output_dir='grpo-my-gym'),
    train_dataset=Dataset.from_list([{'prompt': env.task}] * 64),
)
trainer.train()
```

The reward function runs the [code picked from each
completion](training/reward-contract.md#which-code-runs), plain text or conversation, and
returns `None` for a completion whose sandbox or verifier failed. TRL
1.6+ leaves a completion out of the group's baseline when every reward function returned
`None` for it. More in [TRL][trl].

## Train with verl

verl loads DeepGym's reward function from the package, and each dataset row names its
environment. To write the rows you need pandas and pyarrow, but not verl:

```python
import pandas as pd
from deepgym.integrations.verl import verl_rows

names = ['local/my_gym']   # each gym that you registered with deepgym register
pd.DataFrame(verl_rows(names) * 64).to_parquet('train.parquet')
```

```yaml
reward:
  custom_reward_function:
    path: pkg://deepgym.integrations.verl
    name: compute_score
    reward_kwargs: {mode: docker}   # or daytona, modal, e2b, apple, auto, local
```

A run without a verdict raises `NoVerdictError`, which verl's v1 trainer turns into a
dropped sample. For the legacy trainer and for multi-turn agents, DeepGym ships agent
loops; see [verl][verl].

## Serve rewards to OpenRLHF

This example needs `deepgym[server]` and Docker running. Save it as `app.py`. Its last two lines
say how to start it and what to give OpenRLHF:

```python
from fastapi import FastAPI
from deepgym import DeepGym, load_environment
from deepgym.integrations.openrlhf import create_openrlhf_router

app = FastAPI()
app.include_router(create_openrlhf_router(
    load_environment('local/my_gym'), DeepGym(mode='docker'), infra_failure_score='nan'
))
# uvicorn app:app --port 8000
# OpenRLHF: --remote_rm_url http://localhost:8000/reward/score --algo.dynamic_filtering_enable
```

OpenRLHF can't skip a sample, so `infra_failure_score` decides what a sample DeepGym
couldn't grade gets: `'nan'` (dynamic filtering then drops its group) or `'zero'`. More in
[OpenRLHF][openrlhf].

## Evaluate with lm-evaluation-harness

This example needs `deepgym[lm_eval]`, `lm_eval[hf]` and a GPU. Without one, add `device='cpu'` to
`simple_evaluate`:

```python
import lm_eval
from deepgym import load_environment
from deepgym.integrations.lm_eval import make_lm_eval_task

# max_gen_toks: your model's maximum output (Qwen2.5 generates up to 8K tokens).
tasks = [
    make_lm_eval_task(load_environment(n), n, max_gen_toks=8192)
    for n in ['local/my_gym']   # each gym that you registered with deepgym register
]
results = lm_eval.simple_evaluate(
    model='hf', model_args='pretrained=Qwen/Qwen2.5-0.5B-Instruct', tasks=tasks
)
```

Each environment is one task with one document: `deepgym_score` and `deepgym_pass` are
NaN without a verdict, and `deepgym_verdict` says whether it got one. Average across tasks
skipping NaN. More in [lm-eval][lm-eval].

[reward-contract]: training/reward-contract.md
[trl]: training/trl.md
[verl]: training/verl.md
[openrlhf]: training/openrlhf.md
[lm-eval]: training/lm-eval.md
[sessions]: environments/sessions.md
[computer-use]: environments/computer-use.md
[agents]: agent-harnesses.md
[traces]: traces.md
[authoring]: authoring/new-check-qa.md
[qa-gate]: authoring/qa-gate.md
[approvals]: authoring/approvals.md
[verifiers]: authoring/verifiers.md
[importers]: environments/importers.md
[importers-harbor]: environments/importers.md#harbor-tasks
[harbor-qa]: environments/importers.md#have-a-harbor-task-pass-qa
