# TRL

This page covers DeepGym's reward functions for TRL's `GRPOTrainer`: setup, what runs,
how failed runs are kept out of training, and the DAPO and mixed-benchmark variants.

## Reward function

```python
from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

from deepgym import DeepGym, load_environment
from deepgym.integrations.trl import make_trl_reward_fn

env = load_environment('local/my_gym')   # a gym folder registered with deepgym register
reward_fn = make_trl_reward_fn(env, DeepGym(mode='docker'))   # or daytona, modal, e2b

trainer = GRPOTrainer(
    model='Qwen/Qwen2.5-0.5B-Instruct',
    reward_funcs=[reward_fn],
    args=GRPOConfig(output_dir='grpo-my-gym'),
    train_dataset=Dataset.from_list([{'prompt': env.task}] * 64),
)
trainer.train()
```

- It runs the last fenced code block of each completion that defines every function the
  verifier calls, else the last that defines one of them, else the last fenced code block,
  or all of it if there is none. For a task that takes a patch, it is the last block that
  holds a diff, or all of it if only its text does
  ([which code runs](reward-contract.md#which-code-runs)).
  Completions can be plain text or conversations (lists of message dicts, including
  tool-calling turns); for a conversation, the last assistant turn is the answer.
- A completion whose sandbox or verifier failed gets `None`, not 0.0. When every reward
  function returns `None` for a completion, TRL 1.6+ leaves it out of its group's
  baseline and gives it no advantage, so an outage neither penalizes it nor shifts its
  siblings' advantages. It takes every one of them: a format reward added beside this one
  returns a number for that completion, so TRL keeps it in the baseline. Older TRL treats
  the `None` as 0.0. See [the reward contract](reward-contract.md).
- When more than 5 completions in a block of 100 get `None`, it logs a warning: a
  provider outage, or a policy that found a failure that gets masked. In local mode on Linux, the
  kernel can also have [run out of namespaces](../sandboxes.md#right-answers-that-score-0-after-some-minutes).
  The count is shared by every TRL, Axolotl and DAPO reward function in the process.
- `max_parallel` (default 32) caps the sandbox runs at once.
- `component='correctness'` returns one reward component instead of the score (a result
  without it falls back to its score), for one reward function per component.
- `make_trl_async_reward_fn(env)` is the async version.
- The snippet repeats one task to show the wiring. For several environments behind one
  reward function, see [Mixed benchmarks](#mixed-benchmarks).

Without a client, the reward function uses `DeepGym(mode='auto')`: Daytona when
`DAYTONA_API_KEY` is set, otherwise local. If the key is set but `deepgym[daytona]` isn't
installed, it runs locally with only a warning. Pass a client to pick the provider, such
as `DeepGym(mode='daytona')`.

In training the completions come from a policy you don't trust, so run them in a sandbox
provider: `docker`, `apple`, `daytona`, `modal` or `e2b`. Not every task runs on every
provider; see [sandboxes](../sandboxes.md).

## Watch the run

A DeepGym function in the trainer's `reward_funcs` adds these metrics to TRL's logs:

| Metric | Meaning |
|---|---|
| `deepgym/pass_rate` | Share of completions the verifier passed. A reward that rises without it is partial credit. |
| `deepgym/no_verdict` | Share of completions that got no verdict. |
| `deepgym/no_spread` | Share of prompts whose completions all earned the same reward, so they [taught nothing](reward-contract.md#prompts-that-teach-nothing). Logged in training only, when DeepGym's is the only reward function and every process holds a whole prompt. |

With several DeepGym functions in one trainer, the first two are averages over them. A function
of your own that calls DeepGym's adds none.

TRL's own `frac_reward_zero_std` is the share of prompts that taught nothing, for the sum of
all your reward functions. With `scale_rewards='batch'` it only tells whether the whole batch
earned one reward: 1 if so, else 0. TRL also logs `completions/mean_length` and
`completions/clipped_ratio`, the share of completions cut off at `max_completion_length`.
Those are graded as they stand.

## DAPO

`make_dapo_reward_fn` is the TRL reward function under another name, and
`make_dapo_shaped_reward_fn` takes `component=`:

```python
from deepgym.integrations.dapo import make_dapo_reward_fn

reward_fn = make_dapo_reward_fn(env)
scores = reward_fn(completions=['def solve(x): return x'])
```

The [same code](reward-contract.md#which-code-runs) runs, and a completion that got no
verdict scores `None`, so leave it out of the loss and of its group's statistics. For
verl-based DAPO recipes, see [verl](verl.md#dapo).

## Mixed benchmarks

`MixedEnvironment` puts several environments behind one reward function:

```python
from deepgym import MixedEnvironment, load_environment
from deepgym.integrations.trl import make_trl_reward_fn

mixed = MixedEnvironment(environments=[
    (load_environment('swebench_pro'), 0.6),
    (load_environment('terminal_bench_2'), 0.2),
    (load_environment('local/my_gym'), 0.2),
])
tasks = mixed.sample_batch(64)   # environments drawn by weight, for building a dataset

reward_fn = make_trl_reward_fn(mixed)
```

The weights only decide what `sample_batch` draws. When scoring, each completion goes to
the environment its own metadata names: `env_name` (or `environment_name`), `benchmark`
or `task_type`, or the benchmark's task fields such as `instance_id` or `task_id`. TRL
passes the dataset's columns to the reward function, so give each row an `env_name`
column. A completion that matches no environment raises `ValueError`.

SWE-bench Pro and Terminal-Bench 2.0 need a sandbox with network, such as Daytona.

See [importers](../environments/importers.md) for the benchmark environments.
