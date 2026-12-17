#!/usr/bin/env bash
# GRPO with verl 0.9.1 on DeepGym coding environments run as shell episodes, on one GPU.
# Run it with the Python environment that has verl and deepgym (see README.md). Extra
# key=value arguments override any setting below, e.g. trainer.total_training_steps=20.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
# Without the key every episode gets no verdict, so the run would train on nothing.
grep -Eq "^[[:space:]]*mode:[[:space:]]*[\"']?e2b[\"']?[[:space:]]*(#.*)?\$" "$HERE/tools.yaml" &&
    : "${E2B_API_KEY:?is not set, and tools.yaml runs every episode on E2B}"
# verl takes no model revision, so the run downloads the model at a fixed one and trains
# from that folder. Set MODEL_PATH to train another model.
MODEL_REVISION=2fc06364715b967f1860aea9cf38778875588b17
MODEL_PATH=${MODEL_PATH:-$(python3 -c 'import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], revision=sys.argv[2]))' Qwen/Qwen3.5-0.8B "$MODEL_REVISION")}
TRAIN_FILE=${TRAIN_FILE:-$PWD/train.parquet}
VAL_FILE=${VAL_FILE:-$PWD/val.parquet}
CHECKPOINTS=${CHECKPOINTS:-$PWD/checkpoints}

ALGORITHM=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
)

# 8 tasks a step, 8 episodes each: up to 64 sandboxes open at once.
DATA=(
    data.train_files="$TRAIN_FILE"
    data.val_files="$VAL_FILE"
    data.train_batch_size=8
    data.max_prompt_length=4096
    # Bounds an episode's tokens after the prompt, model and tool output together, so the
    # backward pass fits in memory. An episode that reaches it is still scored on what it
    # wrote. verl's response_length/clip_ratio counts only responses exactly this long,
    # not episodes ended because a tool's output would have reached it.
    data.max_response_length=16384
    +data.apply_chat_template_kwargs.enable_thinking=False
)

MODEL=(
    actor_rollout_ref.model.path="$MODEL_PATH"
    # As in verl's own Qwen3.5 scripts.
    actor_rollout_ref.model.use_remove_padding=False
    actor_rollout_ref.model.enable_gradient_checkpointing=True
)

ACTOR=(
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.freeze_vision_tower=True
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.optim.lr_warmup_steps=10
    actor_rollout_ref.actor.ppo_mini_batch_size=8
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=0.001
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.loss_agg_mode=token-mean
    actor_rollout_ref.actor.grad_clip=1.0
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
    actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=True
    actor_rollout_ref.ref.strategy=fsdp2
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.entropy_from_logits_with_chunking=True
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.n=8
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.top_p=1.0
    actor_rollout_ref.rollout.top_k=20
    actor_rollout_ref.rollout.multi_turn.enable=True
    # Qwen3.5 writes its tool calls as XML.
    actor_rollout_ref.rollout.multi_turn.format=qwen3_coder
    # verl's default keeps 256 characters of a command's output.
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length=65536
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$HERE/tools.yaml"
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$HERE/agent_loops.yaml"
    actor_rollout_ref.rollout.agent.default_agent_loop=deepgym_train
)

TRAINER=(
    trainer.n_gpus_per_node=1
    trainer.nnodes=1
    'trainer.logger=[console]'
    trainer.project_name=deepgym_verl_grpo
    trainer.experiment_name=qwen3.5-0.8b
    trainer.default_local_dir="$CHECKPOINTS"
    trainer.val_before_train=True
    trainer.test_freq=10
    trainer.save_freq=10
)

python3 -m verl.trainer.main_ppo \
    "${ALGORITHM[@]}" "${DATA[@]}" "${MODEL[@]}" "${ACTOR[@]}" "${ROLLOUT[@]}" "${TRAINER[@]}" \
    "$@"
