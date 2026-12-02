# Repair a jq command

The `jq-repair` suite contains one command-line repair from the jq issue tracker.
The prompt shows the reporter's attempted filter, three bus records and the expected
output. Submit a filter that sorts the services by next-bus arrival.

Install jq 1.7 or later in the sandbox. On macOS, `brew install jq` supplies the
executable. Run a filter saved in `answer.jq` locally:

```python
from pathlib import Path
from deepgym import DeepGym, load_environment

env = load_environment("jq_repair/jq_784")
result = DeepGym(mode="local").run(env, Path("answer.jq").read_text())
print(result.score, result.metrics, result.cases)
```

`deepgym list` shows the registered paths. To replay the bundled controls, run
`deepgym qa --mode local jq_784`. To grade a directory of answer files named
`jq_784.jq`, use `deepgym eval --suite jq-repair --solutions-dir answers/`.

| Issue | Repair | Level | Required / hidden cases |
|---|---|---|---|
| [784](https://github.com/jqlang/jq/issues/784) | Sort Singapore bus services by next-bus arrival. | L2 | 2 / 1 |

## Scoring

DeepGym runs the submission with `jq -c -f` inside the solution sandbox. A case passes
when jq exits successfully and emits the expected JSON values in order. Object key
order and whitespace do not affect the score. A missing or unsupported jq executable
gives no verdict.

The full report input is a required case. If any required case fails, the score is
zero. Otherwise, the score is the fraction of hidden cases passed. Solving only the
published example earns zero. `metrics.pass_fraction` measures hidden-case accuracy
and `metrics.required_failed` counts failed prerequisites. Case diagnostics indicate
whether the filter emitted JSON without returning those values or its stderr.

## Case sources

The three visible records and eight hidden records are copied byte-for-byte from
the pinned attachment. Seed 4 gives
the hidden source indices `[4, 9, 8, 7, 10, 3, 5, 6]`. Both the displayed subset
and the original report are required. The fixture and its provenance are public
in the package. The prompt contains only the displayed subset.

## Mutation checks and rebuild

The original attempt runs as a `must_fail` regression. The copied example output
and wrong-but-plausible filters run as designated `must_zero` controls. The build
also mutates selection, iteration, extrema, predicates, truncation, recursion and
sort keys wherever the reference uses those operations. A task cannot ship if a
control or mutant passes **any individual hidden case**, even if it fails the report.
The pack's `build_log.json` records per-program hidden matches, failed prerequisites
and scores.

Five recipes have no real-record split that separates known wrong filters. The
builder checks their rejection witnesses against all nonempty proper subsets of
the report's records. For #781 it also checks every ordering of each subset.

| Issue | Why a wrong filter can pass |
|---|---|
| [781](https://github.com/jqlang/jq/issues/781) | On a singleton, maximum category equals first. On longer arrays, dropping the last record leaves the first intact. |
| [949](https://github.com/jqlang/jq/issues/949) | `AWS_ACCOUNT` and the ARN predicate select the same statements in the report. |
| [1449](https://github.com/jqlang/jq/issues/1449) | No explicitly typed field has children, so top-down compaction gives the same result as bottom-up traversal. |
| [1559](https://github.com/jqlang/jq/issues/1559) | All nominations belong to one award, so selecting the first award matches iterating all awards. |
| [2323](https://github.com/jqlang/jq/issues/2323) | All tags belong to one reservation, so selecting the first reservation matches iterating all reservations. |

Their source recipes remain in `scripts/jq_repair_sources.json` and their controls
in `scripts/jq_repair_rejections/`. The build log records a reason for every drop.

The installed tasks run offline. From the repository's `deepgym/` directory,
`python scripts/build_jq_repairs.py --check` reconstructs the pack with jq 1.7.1,
curl and an authenticated GitHub CLI. Source posts and attachments must remain
available with the recorded hashes. Omit `--check` to write the files. Frontier
difficulty is unmeasured for this L2 task.
