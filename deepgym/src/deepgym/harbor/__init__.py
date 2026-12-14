"""Harbor tasks (https://harborframework.com) in DeepGym, and DeepGym environments as Harbor tasks.

A Harbor task is a folder: instruction.md, task.toml, tests/test.sh, an image or
environment/Dockerfile, and often solution/solve.sh. DeepGym runs one as a
:class:`HarborEnvironment` whose model output is a bash script. The script runs as an
unprivileged user, offline by default. The grade comes from tests/test.sh in a fresh sandbox
that receives the task's declared artifacts or, for legacy tasks, the work directory.

Modules:
    task: HarborTask, one validated task folder.
    loader: load_tasks from a folder, a git repository or a Hugging Face dataset;
        check_tasks and register_tasks to import them.
    agent: the agent phase in its own sandbox.
    grading: grading in a fresh sandbox, and reading the reward.
    environment: HarborEnvironment, which ties them together.
    export: export_environment, a DeepGym environment as a Harbor task folder.
    export_set: export_set, many environments into one folder listed in manifest.json.
"""

from deepgym.harbor.environment import HarborEnvironment
from deepgym.harbor.export import export_environment
from deepgym.harbor.loader import (
    TaskCheck,
    check_tasks,
    dataset_root,
    load_tasks,
    register_tasks,
    task_dirs,
)
from deepgym.harbor.task import HarborTask

__all__ = [
    'HarborEnvironment',
    'HarborTask',
    'TaskCheck',
    'check_tasks',
    'dataset_root',
    'export_environment',
    'load_tasks',
    'register_tasks',
    'task_dirs',
]
