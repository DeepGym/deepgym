"""Write verl's multi-turn rows for DeepGym coding environments.

    python make_data.py
    python make_data.py --train mbpp/MBPP_11 mbpp/MBPP_12 ... --val mbpp/MBPP_500 ...

Both write train.parquet and val.parquet in the current directory, the first for the MBPP
split below. Each row is one episode: a system prompt and the environment's task as a shell
session (``deepgym.session_env.as_session_env``), the agent loop that runs it
(``agent_name``, see agent_loops.yaml) and the environment the session tool opens
(``extra_info.tools_kwargs.computer.create_kwargs``). Repeat a training name to draw it
more often. verl needs at least one batch of training rows (``data.train_batch_size``).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

from deepgym.registry import load_environment
from deepgym.session_env import as_session_env

SYSTEM_PROMPT = (
    'You solve Python programming tasks in a Linux sandbox through the `computer` tool. '
    'Each call does one action: `bash` runs the shell command in `content`, `write_file` '
    'writes `content` to the file at `path`, and `done` ends the episode. Your working '
    'directory starts empty. Write your solution to `solution.py`, test it if you like, '
    'then call `done`. Hidden tests grade `solution.py` after you call `done`.'
)

# scripts/import_mbpp.py imports MBPP's test split, task ids 11 to 510 but 367. The last 20
# validate, and the other 479 train: 59 steps of 8 tasks an epoch.
MBPP_TRAIN = tuple(f'mbpp/MBPP_{task_id}' for task_id in range(11, 491) if task_id != 367)
MBPP_VALIDATION = tuple(f'mbpp/MBPP_{task_id}' for task_id in range(491, 511))


def session_rows(
    names: Sequence[str], agent_name: str, system_prompt: str = SYSTEM_PROMPT
) -> list[dict[str, Any]]:
    """One verl row per environment name, in order.

    Raises:
        ValueError: If a name is unknown, or its environment cannot run as a session.
    """
    return [
        {
            'data_source': name,
            'agent_name': agent_name,
            'prompt': [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': as_session_env(load_environment(name)).task},
            ],
            'ability': 'coding',
            'reward_model': {'style': 'rule', 'ground_truth': ''},
            'extra_info': {
                'index': index,
                'tools_kwargs': {'computer': {'create_kwargs': {'environment': name}}},
            },
        }
        for index, name in enumerate(names)
    ]


def split_rows(
    train: Sequence[str], validation: Sequence[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Rows for the training loop and rows for the validation loop.

    Raises:
        ValueError: If a name is in both splits, so validation would score tasks the model
            trained on; or as :func:`session_rows`.
    """
    shared = sorted(set(train) & set(validation))
    if shared:
        raise ValueError(f'In both the training and the validation split: {shared}')
    return session_rows(train, 'deepgym_train'), session_rows(validation, 'deepgym_validation')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--train', nargs='+', default=MBPP_TRAIN, help='training env names')
    parser.add_argument('--val', nargs='+', default=MBPP_VALIDATION, help='validation env names')
    args = parser.parse_args()

    import pandas as pd

    train, validation = split_rows(args.train, args.val)
    pd.DataFrame(train).to_parquet('train.parquet')
    pd.DataFrame(validation).to_parquet('val.parquet')


if __name__ == '__main__':
    main()
