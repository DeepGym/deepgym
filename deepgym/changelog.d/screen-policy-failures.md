### Added

- `deepgym screen` tells a policy stop from a wrong answer. Each model's counts in a task record gain `policy_failures`, the zeros the model earned by stopping, per reason (`refusal`, `safety_check`, `output_limit` or `error`), and `truncated`, the attempts cut off with or without a verdict. The task's line shows both when they are not zero, and the summary record adds them up over every task and model. The pass rate, variance and band do not change: these zeros still count.
