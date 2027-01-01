# GRPO with verl on DeepGym coding environments

This example sets up GRPO training of Qwen3.5-0.8B in verl 0.9.1 on DeepGym coding
environments, such as the MBPP import. Each episode is a shell session in its own sandbox: the model
writes `solution.py` and tests it with tool calls, then calls `done`, and the
environment's hidden tests grade the file. The episode earns 1.0 when every test passes,
else 0.0.

## What it shows, and what it doesn't

- Shown: `tests/test_examples_verl_grpo.py` writes rows with `make_data.py`, loads both
  YAML files and runs episodes with each agent loop through DeepGym's agent loop and
  session tool, against a stand-in for verl and on the local backend. The reference
  answer earns 1.0 under both loops, and an answer that passes only some tests earns 0.
  An invalid first action ends a training episode with 0, while validation recovers.
- Not shown: a run in verl itself, on a GPU or on a sandbox provider. The settings follow
  verl 0.9.1's options but were not measured, so nothing here shows that they fit in
  memory, how long a step takes, or that training raises the pass rate. E2B's default
  template has sudo: a live run on E2B on 2026-12-15 found it (see below).

## Files

- `make_data.py` writes the training and validation rows.
- `agent_loops.yaml` sets the two agent loops: training ends an episode at its first
  invalid action with a judged 0, and validation lets the model recover.
- `tools.yaml` sets the session tool, its sandbox provider (`mode`) and the three
  actions it offers: `bash`, `write_file` and `done`.
- `run.sh` starts training on one GPU.

## Run it

The settings are meant for one GPU with 80 GB, such as an A100 or H100, and you need a
sandbox provider key. The tool config uses E2B, so set `E2B_API_KEY`. For another
provider, change `mode` in `tools.yaml`. The sandbox image needs sudo, which Docker blocks in
any image: the hidden tests run the model's code as a separate user, and without sudo every
episode gets no verdict and is kept out of training.

1. Install verl 0.9.1 from its lockfile, then deepgym 0.8.33 or later from PyPI in the same
   environment. The next steps run files from a checkout of this repository
   (`/path/to/deepgym` below is its `deepgym` folder):

   ```bash
   git clone --branch v0.9.1 https://github.com/verl-project/verl
   cd verl
   uv sync --frozen --all-packages --extra vllm --extra fsdp
   source .venv/bin/activate
   uv pip install 'deepgym[e2b]>=0.8.33'
   ```

2. Import the MBPP environments, then write the rows from the verl checkout:

   ```bash
   python /path/to/deepgym/scripts/import_mbpp.py
   python /path/to/deepgym/examples/verl_grpo/make_data.py
   ```

   The importer takes MBPP's test split, task ids 11 to 510 but 367, at a fixed revision of
   the dataset. `make_data.py` trains on those up to 490 and validates on 491 to 510. For your
   own split, pass `--train` and `--val` names: at least 8 training names (one batch), and
   none in both, which it refuses.

3. Train:

   ```bash
   bash /path/to/deepgym/examples/verl_grpo/run.sh trainer.total_training_steps=100
   ```

   `run.sh` downloads Qwen3.5-0.8B at a fixed revision first. To train another model, set
   `MODEL_PATH` to its Hugging Face name or a local folder.

## What the settings do

- Each step draws 8 tasks and runs 8 episodes of each, so up to 64 sandboxes are open at
  once. If your provider plan allows fewer, lower `data.train_batch_size` or
  `actor_rollout_ref.rollout.n`. Validation runs each validation task once, before
  training and every 10 steps.
- An episode has no turn limit. `data.max_response_length` (16,384 tokens) bounds its
  tokens after the prompt, the model's and the tools' together, so the backward pass fits
  in memory. An episode that reaches it is scored on what it wrote. verl's
  `response_length/clip_ratio` counts only responses exactly that long, where the model's
  own output hit the bound. It misses an episode that ended because a tool's output would
  have reached the bound, since that output is left out and the response stays shorter.
- Tool output is kept up to 65,536 characters. verl's default keeps 256.
- On E2B (measured 2026-12-15), the model's commands may run at most 512 processes and
  threads at once; other providers differ (see the changelog). Before the hidden tests
  run, every process the model left in its sandbox is killed and what it left in shared
  memory is removed, and a disk the model filled scores 0. An episode whose
  sandbox or verifier failed for reasons outside the model's control gets no verdict and
  stays out of training. See [verl training](../../docs/training/verl.md).
