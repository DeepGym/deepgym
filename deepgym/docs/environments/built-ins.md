# Built-in environments

This page lists the environments that ship with the package and shows how to load
them, run them as suites, and read their source.

```python
from deepgym import list_environments, load_environment

env = load_environment('coin_change')
for entry in list_environments():
    print(entry['path'], entry.get('type', 'coding'), entry['difficulty'])
```

## Coding

| Family | Environments |
|---|---|
| Array and string | `reverse_string`, `palindrome_check`, `anagram_check`, `max_subarray`, `rotate_array`, `remove_duplicates`, `valid_parentheses` |
| Hash map | `group_anagrams`, `longest_consecutive`, `top_k_frequent` |
| Dynamic programming | `climbing_stairs`, `coin_change`, `longest_common_subsequence`, `house_robber` |
| Graph and tree | `binary_search`, `merge_intervals`, `level_order_traversal` |
| Practical | `fizzbuzz`, `roman_to_integer`, `matrix_spiral` |
| Filesystem and CLI scripting | `file_organizer`, `cli_task` |
| Python bug fixes | 6 historical issues from more-itertools. See [Python bug fixes](oss-python-fixes.md). |

## jq command repair

The `jq-repair` suite tests one historical command-line repair using the real jq
executable and held-out bus records from the report. See [jq command repair](jq-repair.md).

## Computer use (5)

Multi-turn desktop tasks on E2B or Daytona, each with 8 seeded variants: `signup_form`,
`todo_list`, `settings_tabs`, `expense_sheet`, `file_manager`. See
[computer use](computer-use.md).

## Tool use (2)

`api_request`, `data_pipeline`.

## Cyber (2)

`cyber/cve_2021_44228_log_triage` (Log4Shell log triage) and
`cyber/web_path_traversal_toy` (a synthetic CTF-style path traversal). Both use local
synthetic targets only and run in any mode, `local` included; see
[CyberBench](../cyberbench.md) for the rules new cyber tasks follow.

## Scoring

The jq tasks award the fraction of held-out cases passed.
Python bug fixes earn the fraction of hidden fail-to-pass cases passed, and 0 if a required case fails.
The other built-ins score 1.0 when every case passes and 0.0 otherwise. The
share of cases passed is in `metrics['pass_fraction']` and each case is in `cases`, for
trainers that shape rewards. The cyber tasks also keep their weighted rubric in
`reward_components`.

`coin_change` shows why. It has 25 cases, and an answer that always returns -1 passes 3 of
them, so partial credit would pay it 0.12. After `pip install deepgym`, this runs locally
with no account or API key (Linux needs `bubblewrap` installed):

```python
from deepgym import DeepGym, load_environment

dg = DeepGym(mode='local')
env = load_environment('coin_change')

solution = '''
def coin_change(coins, amount):
    dp = [float('inf')] * (amount + 1)
    dp[0] = 0
    for coin in coins:
        for x in range(coin, amount + 1):
            dp[x] = min(dp[x], dp[x - coin] + 1)
    return dp[amount] if dp[amount] != float('inf') else -1
'''
wrong = 'def coin_change(coins, amount):\n    return -1\n'

batch = dg.run_batch(env, [solution, wrong])
for r in batch.results:
    print(r.score, r.passed, r.has_verdict, r.metrics)
# 1.0 True True {'pass_fraction': 1.0}
# 0.0 False True {'pass_fraction': 0.12}
```

## Suites

`load_suite(name)` and `deepgym eval --suite NAME` take a difficulty (`easy`, `medium`,
`hard`), a type (`coding`, `computer-use`, `tool-use`), `all`, or a family name such as
`dynamic-programming` or `oss_python_fixes`. The `coding` suite also holds the jq and
cyber tasks. Computer-use environments need an agent, so they only appear in
the `computer-use` suite, which `deepgym eval` can't run.

```bash
# one solution file per environment, named after it: solutions/coin_change.py, ...
deepgym eval --suite dynamic-programming --solutions-dir solutions/
```

## Where they live

Each built-in is a folder in `src/deepgym/envs/` with `task.md`, `verifier.py` and
`metadata.json`, listed in the built-in registry or its pack's `registry.json`.
Single-turn tasks add a reference solution in the task language, such as a diff for
the Python bug fixes. Computer-use tasks add `setup.sh`, `variants.json` and a
`reference_actions.json` with one scripted episode per variant, and all but `file_manager`
an `app/` folder.

The test suite runs every single-turn built-in through the
[QA gate](../authoring/qa-gate.md): the reference scores 1.0 on every run, and empty, stub
and reward-hack answers earn nothing. The computer-use built-ins are checked with
`deepgym qa --mode daytona` or `deepgym qa --mode e2b`. To add an environment, see
[authoring](../authoring/new-check-qa.md).
