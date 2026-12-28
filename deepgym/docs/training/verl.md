# verl

This page covers training with verl on DeepGym environments: the reward function verl
loads from the package, the agent loops that keep failed runs out of training, multi-turn
agent RL on live sandboxes, DAPO recipes, and how DeepGym and verl split the work.

## Reward function

verl loads DeepGym's reward function from the package. Each dataset row names its
environment, so one run can mix environments:

```python
import pandas as pd
from deepgym.integrations.verl import verl_rows

names = ['local/my_gym', 'local/my_other_gym']   # registered with deepgym register
pd.DataFrame(verl_rows(names) * 64).to_parquet('train.parquet')
```

```yaml
reward:
  custom_reward_function:
    path: pkg://deepgym.integrations.verl
    name: compute_score
    reward_kwargs: {mode: daytona}   # or auto, local, modal, e2b, docker, apple
```

- Before you start, run `deepgym check local/my_gym --mode daytona` on the training machine,
  with the `mode` of your config. verl passes it to DeepGym only with the first answer, after
  the model is loaded. If the mode can't work there, the v1 trainer drops every answer and
  says why only in its log. Its synchronous trainer then stops with
  `Sync replay buffer selected terminal groups with no materializable trajectories`.
- `verl_rows` writes verl's standard fields (`data_source`, `prompt`, `ability`,
  `reward_model`, `extra_info`); repeat rows to train on an environment more often.
- `compute_score` runs the [code picked from each
  response](reward-contract.md#which-code-runs) (end-of-turn tokens such as `<|im_end|>`
  are dropped first) and logs `score`, `passed`, `error`, `sandbox_failure` and
  `invalid_actions`. Single-turn scores report `invalid_actions: 0.0`. When mixing
  custom reward dictionaries with DeepGym scores in one batch, give every row all
  five keys. verl uses the first row's keys to batch the rest.
- For one fixed environment in your own module, use `make_verl_compute_score(env)`. For a
  custom training loop, `make_verl_reward_fn(env)` scores a batch and returns `None` for
  a run without a verdict.

## Failed runs

A verl reward function can't mark a sample as unscored, so when the sandbox or verifier
fails, DeepGym's raises `NoVerdictError` instead of returning a 0. verl's v1 trainer
(`trainer.use_v1`, the default since verl 0.9) scores inside the sample's agent-loop
session, so the raise drops the sample: verl records its prompt group as failed and
computes the group's GRPO mean and std from the other samples (the async trainers replace
the whole group). verl's legacy trainer can't mask a sample a reward function scored, so
there the raise stops training, and the error says so.

With the legacy trainer, let DeepGym's single-turn agent loop score the rows (the
generated DAPO config already does), so the sample is masked instead:

```yaml
# actor_rollout_ref.rollout.agent.agent_loop_config_path
- name: deepgym_single_turn
  _target_: deepgym.integrations.verl_mask.DeepGymSingleTurnAgentLoop
  mode: daytona   # used without reward.custom_reward_function: auto, local, modal, ...
```

Then set `actor_rollout_ref.rollout.agent.default_agent_loop=deepgym_single_turn`. The
rows are the same `verl_rows`.

- The loop calls the reward function above (`reward.custom_reward_function`, as verl
  would; DeepGym's `compute_score` if none is set), and verl skips its own reward step
  because the score is already set.
- Under the legacy trainer the loop zeroes a failed sample's response mask and logs
  `error` 1.0. That sample gets no gradient and adds no tokens to the loss, but its 0
  still counts toward its group's mean and std. Under v1 the loop drops the sample like
  the reward function does.
- A patch that is malformed, doesn't apply or touches test infrastructure is the model's
  fault, so it scores 0 and is trained on.

A policy that learns to trigger failures escapes their penalty either way, so keep
watching `error` and the failed samples; the loop logs a warning when more than 5
samples in a block of 100 are kept out. See [the reward contract](reward-contract.md).

## Multi-turn agents

For multi-turn agent RL, use DeepGym's agent loop and session tool. verl's stock
`ToolAgentLoop` creates and releases a tool around every call, so the `deepgym_agent` loop
keeps one sandbox per rollout, sets `reward_score` from the final verifier, and deletes
the sandbox. Screenshots come back as images.

```yaml
# agent_loop_config_path
- name: deepgym_train
  _target_: deepgym.integrations.verl_tool.DeepGymAgentLoop
  end_on_invalid_action: true
- name: deepgym_validation
  _target_: deepgym.integrations.verl_tool.DeepGymAgentLoop
  end_on_invalid_action: false
```

```yaml
# multi_turn.tool_config_path
tools:
  - class_name: deepgym.integrations.verl_tool.DeepGymSessionTool
    config: {type: native, environment: signup_form, mode: daytona}
```

- Add `reward: passed` to an entry to pay 1.0 only when the final verifier passes and
  0.0 otherwise, so partial credit, such as a stub that passes some tests, earns nothing.
  `reward_extra_info.score` keeps the verifier's own score. The default is that score.
- The loop setting applies to validation too. For the configuration above, set
  `agent_name: deepgym_train` on training rows and `agent_name: deepgym_validation`
  on validation rows. The validation loop lets the model recover and still records
  invalid actions. The built-in `deepgym_agent` entry is lenient by default.
- The first call opens the session. In a shell environment it then applies the call's
  action and returns its output, after anything the session's setup printed. On a
  desktop it returns the first screen without acting, so prompt the model to begin
  with a screenshot. A lenient loop can open the session even when the first action is
  invalid and counts it in `invalid_actions`. Strict mode requires an explicit
  `action_type` on every call.
- Pick the environment and variant per row with
  `extra_info.tools_kwargs.computer.create_kwargs: {environment: todo_list, variant: 3}`.
- A function-style Python env with no support files, test case file or env vars runs as a
  shell episode: the agent writes `solution.py` in its work directory, and the env's own
  verifier grades it there (`deepgym.session_env.as_session_env`). The env's time limit
  bounds each command and the final verifier. Every process the agent left running is
  killed before that verifier runs, so none can change the answer or starve the verifier,
  and a disk the agent filled is its 0. The image needs sudo, which Docker blocks in any
  image: without it the verifier can't load the answer (`deepgym_solution` is missing in
  sessions), so every episode gets no verdict and is kept out of training, and the loop
  warns for every 100 samples in which more than 5% got none.
  [`examples/verl_grpo`](../../examples/verl_grpo/README.md) sets up GRPO on these envs
  for one GPU: the rows, both configs and a launch script.
- verl cuts tool output to 256 characters by default; raise
  `actor_rollout_ref.rollout.multi_turn.max_tool_response_length` for shell output.
- `mode: local` runs the model's commands on the training host; use a sandbox mode for
  real training.
- Written against verl 0.9.1. CI runs the loop against a stand-in for verl's; it was also
  run on Daytona sandboxes through verl 0.9.1's own `ToolAgentLoop._call_tool`.

Only failures that are ours for certain get no verdict and are kept out of training the
same way (`error` 1.0): a sandbox that fails to start, a provider, network or auth
failure (but for some on a
[Windows desktop](../environments/computer-use.md#windows-desktops) once the agent has
acted), a provider lifetime that ran out, and a step or final verifier that couldn't
run or timed out before it read the agent's output (`deepgym.session.failure_result`);
an expiry only if the policy's own actions didn't take most of the time. Everything else
is scored:

- By default the model can correct a rejected action. Set `end_on_invalid_action: true`
  in the agent loop config to stop generating after the first rejection and train on
  a judged 0. This skips the final verifier even when earlier actions solved the task.
  A disallowed opening action earns zero before sandbox startup. If one parallel
  call is rejected and another hits a provider error in the same turn, the rejection
  still gives the episode a judged zero.
- `reward_extra_info.sandbox_failure` is 1.0 for a 0 that a failed step or a failed sandbox
  led to, not the verifier, and the log has a line with the error behind it (`DeepGym scored 0
  for a failed step or sandbox`). The agent can bring such an error about, so it is scored.
  Your machine can too: if many rollouts have it, read those lines.
- `reward_extra_info.invalid_actions` counts invalid calls delivered to the loop,
  including unknown tool names, malformed actions and disallowed actions. In
  verl 0.9.1 the `gpt-oss` parser forwards invalid JSON arguments, so the loop
  counts them. The Hermes and Qwen parsers can discard malformed calls before
  dispatch. If every call in a turn is discarded, verl treats the turn as a final
  answer. Even in strict mode it adds no invalid action and gets no rejection penalty.
- Any other failed action (a failed write, a sandbox the policy killed) comes back as an
  error and ends the episode with a 0, `error_type` `policy_sandbox_failure`, as does a
  final verifier that can't run in a sandbox the policy killed or hung. On a desktop once
  the agent's first action is sent, a failure under an action or a screenshot that something
  in the sandbox could cause (on E2B a display command that fails or doesn't finish in
  time, on Daytona or Windows a computer-use call that does) is a 0 too
  (`desktop_action_failure`); the provider's own failures are not.
  On a Windows desktop once the agent has acted, so is one under the capture of its work or
  the grader taking or unpacking it (`capture_provider_failure`). Neither holds when
  Daytona records an eviction.
- A verifier that times out after reading the agent's output scores 0 with
  `solution_timeout`.
- A rollout where the model never calls the tool scores 0.

One known case still turns the policy's doing into a missing verdict: a policy that uses
up the sandbox's memory during a step can make the provider fail, and that episode gets no
verdict. This was not tried live. Watch the missing-verdict share the loop reports below.

For every block of 100 episodes, the loop reports missing verdicts by initial prompt
length in tokens. An outage can make a long episode look short if length is measured
in completed turns. The prompt is available before the outage, although a short
prompt can still require a long trajectory. The overall and length warnings follow
[the reward contract](reward-contract.md).

## DAPO

For verl-based DAPO recipes, generate a reward module and a minimal config snippet:

```python
from deepgym.integrations.dapo import (
    generate_dapo_reward_module,
    generate_dapo_verl_config,
)

reward_module = generate_dapo_reward_module('local/my_gym')
config_yaml = generate_dapo_verl_config(
    train_files='data/train.parquet',
    reward_module_path='reward_module.py',
)
```

The config scores through the `deepgym_single_turn` agent loop above, listed in a file
that ships with deepgym, so a sample without a verdict is dropped or masked rather than
trained on as a 0. verl's reward manager, and with it DAPO's overlong penalty, doesn't run
on samples the loop scored. For DAPO with TRL, see [TRL](trl.md#dapo).

## DeepGym and verl

verl trains the model. DeepGym gives it tasks and scores the answers. Use them together:
verl loads DeepGym's reward function with one config line (see
[Reward function](#reward-function)).

| | verl | DeepGym |
|---|---|---|
| What it is | RL training framework | RL environments and verifiable rewards |
| Does the training | Yes: rollouts on vLLM/SGLang, updates on FSDP/Megatron, PPO, GRPO, DAPO and more | No, it plugs into verl, TRL, OpenRLHF or your own loop |
| Tasks | You bring the dataset and write the reward function | Gyms you make with `deepgym new` or `deepgym build`, built-in gyms, and importers for SWE-bench Pro, CyberGym and Harbor datasets such as Terminal-Bench 2.0 |
| Running model code | Your reward function, or a remote code sandbox service | Daytona, Modal, E2B, Docker, Apple container, or locally under sandbox-exec/bwrap (without them, local runs refuse unless `DEEPGYM_ALLOW_UNSANDBOXED=1`) |
| Reward hacking | Up to your reward function | The solution runs apart from the verifier with no network, so it can't read the expected answers or print a fake score; `deepgym qa` checks that empty and stub solutions and reward-hack ones earn nothing before you train |
| Multi-turn agents | Agent loop and tool interface | One live sandbox per episode (shell or desktop), with a verl agent loop and session tool |
| Computer use | Not built in | Desktop tasks, scored on the state the agent leaves behind |
| Failed runs | A reward function returns a score; it can't mark a sample as unscored | A run whose sandbox or verifier failed has no verdict: verl's v1 trainer drops the sample, and DeepGym's agent loops drop or mask it |
| Managing it | Training logs (wandb, TensorBoard) | The DeepGym UI (`deepgym console`): environments, runs, episode replay, sandboxes, QA reports |
