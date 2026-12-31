# Python bug fixes

Repair a Python package as it stood when its users reported a bug. Each of the
6 tasks includes the original report and the complete editable source files.
Answer with a unified diff. The pack ships with the library and runs offline
with local Python isolation. Building the pack from history also needs Git and
internet access.

```sh
deepgym list
deepgym qa oss_python_fixes/inexact_range --mode local
```

```python
from pathlib import Path

from deepgym import DeepGym, load_environment, load_suite

tasks = load_suite('oss_python_fixes')
env = load_environment('oss_python_fixes/inexact_range')
patch = Path('my-fix.diff').read_text(encoding='utf-8')
result = DeepGym(mode='local').run(env, patch)
print(result.score, result.cases)
```

| Task in `oss_python_fixes/` | Level | Upstream report |
|---|---|---|
| `split_after` | L1 | [more-itertools #658](https://github.com/more-itertools/more-itertools/issues/658) |
| `empty_range` | L1 | [more-itertools #1152](https://github.com/more-itertools/more-itertools/issues/1152) |
| `range_equality` | L2 | [more-itertools #1214](https://github.com/more-itertools/more-itertools/issues/1214) |
| `zip_broadcast` | L3 | [more-itertools #561](https://github.com/more-itertools/more-itertools/issues/561) |
| `distinct_permutations` | L3 | [more-itertools #832](https://github.com/more-itertools/more-itertools/issues/832) |
| `inexact_range` | L4 | [more-itertools #1247](https://github.com/more-itertools/more-itertools/issues/1247) |

## Where they work

The fixes have been released in `more-itertools` since. Where an answer can read a newer copy of
that library, a gym can't tell a repair from the copy. `setuptools` brings such a copy:

| `setuptools` | Has the fix of |
|---|---|
| 60.7 and later | `zip_broadcast` |
| 68.0 and later | `split_after` too |
| 80.10 and later | `distinct_permutations` too |

The other three are in no version of it up to 84.2. Use those, or a place without
`setuptools`. Docker's default image has none, so all six work there. E2B's default sandbox has
version 65.5, so there `zip_broadcast` doesn't. With `--mode local`, an answer can also read the
packages of the Python that you made your environment with.

## How scoring works

The judge applies the diff to the pinned source and calls the patched library in an
isolated process. It checks returned values, ordering and exceptions. Cases come from
the upstream tests at the fix revision, plus hidden cases. The selected regression
tests are checked row by row. Every test in the upstream `tests/test_more.py`, the
selected ones included, also runs whole as one required case, so a repair that breaks
another function fails. All of them pass at each fix revision. Each starts from
`random.seed(0)`, so the statistical `SampleTests` tests draw the same numbers on every
run. Three tests are left out because they pass or fail with machine load:
`CallbackIterTests.test_abort` and `TimeLimitedTests.test_basic` depend on 0.1 to 0.2 s
of wall time, and `CallbackIterTests.test_exception` races the worker thread. Each
task's `provenance.json` lists the ones its suite has, with the reason, under
`upstream_exclusions`.

Three more upstream tests run with fewer rounds, since they take up to 23 seconds on any
answer. `DiscreteFourierTransformTests.test_roundtrip` makes 120 of its 1,000 round trips,
which still draw every length. `TestSerialize.test_concurrent_calls` and
`TestConcurrentTee.test_concurrent_consumers` have threads that share one lock. They read
1,000 items, the second one with 20 threads in place of 100. The source sleeps at the first
item, until all threads have started, and at every tenth, so that the threads meet there. An
error in one of them fails the test. Each task's `provenance.json` lists the changes its
tests have under `upstream_changes`.

Hidden cases: generated inputs, expected outputs from the upstream fix. The build draws
random calls from a seeded generator that varies every parameter of the function,
keyword-only ones included, over each protocol the function accepts: lists, tuples,
iterators, generators, strings and objects iterable only through `__getitem__`; empty
inputs and the items `None`, `False`, `0`, `''`, `[]` and `()`; predicates that return
non-bool truthy and falsy values, including objects with `__bool__` or `__len__`;
`scalar_types` and `strict` for `zip_broadcast`; items that cannot be compared, also two of
the same type; multi-value and negative-step ranges of int, bool, float, `Fraction`,
`Decimal` and `datetime` with a `timedelta` step, and of floats whose start or step is a whole
number; pairs of ranges in each of these types, or in two of them, that agree in the start, in
both ends, in the step or in the last value, but not in the rest; comparisons of a range with a
list or tuple of its values; values between range items, whole numbers that equal one,
infinity and NaN; and an endless counter read through `islice`. The generator also calls the
functions that sit next to the target and that a repair must leave alone: `split_at`,
`split_before` and `split_when` beside `split_after`, and `zip_equal`, whose length check the
`zip_broadcast` fix moved into a shared helper. A few calls are not left to chance: in every
type, growing and falling, pairs of ranges with one, two and three values each that differ in
the step alone; for `split_after`, what it has read and what it has asked the predicate when
each list comes; and for `zip_broadcast`, an input that raises a `ValueError` of its own, an
item that equals anything, and what is left of a longer input. Each call runs on the fixed
upstream code, which supplies the expected value.
The task shows none of these inputs, and the report text is unchanged. Each task's provenance
records the seed, how many calls were tried and how many were kept.

A hidden case asks only for what the task says, or for what the old code did and the
upstream repair still does. A case that fails a right repair is a bug of the pack, however
upstream's own repair answers it. So equal ranges must have equal hashes, and unequal ranges
may share one. Where upstream's own repair fails for inputs close by, as at the ends of the
calendar, no case asks: it would tell good repairs apart by chance. For no items and
`maxsplit=0`, `split_after` gave `[[]]` at this fix and gives `[]` in later versions, so no
case asks for that either. In three tasks the text behind the report also says what a good
repair could miss, for example that `split_after` must still yield each list before it reads the
next item. Each task's `controls/must_pass/` holds a right repair that is
written another way than upstream's and must get full marks.

One case comes from a later upstream commit. The upstream `test_eq` at the fix revision means
to compare a range with itself but only asserts that the range is true, and a
[later commit](https://github.com/more-itertools/more-itertools/commit/5c715d813a048e55676b819bd6ace4f8957cd958)
put the comparison in. `range_equality` takes it from there.

The endless counter raises an error after 100,000 items, so an answer that tries to
read all of it fails that case quickly; a correct answer reads a few dozen. In the same
way the judge stops reading a `distinct_permutations` answer after 10,000 permutations; a
correct answer yields at most 4,340 in any case.

What was fast has to stay so in two tasks. The report of `inexact_range` wants the
performance for exact types kept, so the judge asks ranges with a million of them for their
length, and for the index of their last value. Whole numbers are also asked for where floats
can't tell one from the next, with 2**60 values. The docstring of `distinct_permutations` says
that duplicates "are not generated and thrown away". In one case, nine items count how often
they are hashed or compared, and stop the answer with an error after 100,000 times; a correct
answer needs about a hundred.

Each call also runs with a 10 second limit, and a whole run with 90 seconds; both are in
`metadata.json`. A correct answer finishes almost every case in milliseconds. In E2B
sandboxes with one to eight CPUs, on Python 3.10 to 3.14, its slowest case took 0.5
seconds and a whole run 3. So both limits hold on a machine that is fifteen times slower,
or that busy, and leave time for two calls that hang: an answer that hangs on a couple of
hidden inputs keeps its credit for the rest. A required case that hangs settles the score
at 0, so the run ends there. The result names the case, says how many after it were not
run, and has the error type `solution_timeout`. If the answer should pass, `deepgym qa`
then says that a slow machine may be the reason, and does not call the answer wrong.

The build runs every case on the pre-fix and fixed sources. A fail-to-pass case fails
before the fix and passes after it; every other case is pass-to-pass, including the
generated calls on which both versions agree. A fail-to-pass case whose input the
report shows, and a whole upstream test, is required like a pass-to-pass case but is
not scored, because an answer that special-cases the report's inputs could pass it
without a repair. The score is the
fraction of the remaining hidden fail-to-pass cases the patch passes. If any required
case fails, the score is 0. For example, a `split_after` repair that breaks three other
splits earns 0. `result.metrics` holds `fail_to_pass`, `required_failed` and
`pass_fraction`, and the result lists each case outcome. Each task's provenance lists
its fail-to-pass case IDs, and its recipe lists the report examples.

For `inexact_range` the builder runs the three upstream test methods on the
maintainer's fix and captures their assertion operands for the judge.
`distinct_permutations` also checks the report's own input against the
`set(permutations())` equivalence the report cites.

The `controls/must_zero/` shortcuts and wrong repairs must each earn 0.
`reported_inputs.diff` answers the report's own inputs correctly and leaves
everything else as it was. `constant.diff` returns one fixed value. In `zip_broadcast`,
`reject_all_strict.diff` raises for every strict call, `strict_len_only.diff`
replaces the strict check with a `len()` comparison of the sized inputs,
`none_sentinel.diff` pads with `zip_longest` and reads any `None` as an exhausted
input, `builtin_strict.diff` raises a plain `ValueError` where the report expects
`UnequalIterablesError`, `zip_wrong_scalar_types.diff` treats only `str` and `bytes` as
scalars in strict mode, `zip_iterable_abc.diff` detects iterables with the `Iterable` ABC,
`any_value_error.diff` says that the lengths differ when an input raises a `ValueError` of its
own, `marker_by_equality.diff` takes an item that equals anything for the end of an input,
`one_more_of_each.diff` takes one item too many from each longer input, also without `strict`,
and `zip_equal_plain.diff` adds to the upstream repair a `zip_equal` that stops checking
lengths. In `split_after`, `drop_trailing_empty.diff` builds the whole result and drops
a final empty piece, `none_sentinel.diff` peeks past the last split with `None` as the
end marker, `strict_boolean_predicate.diff` splits only when the predicate returns
`True`, `split_at_copy.diff` copies the upstream change into `split_at`,
`renamed_keyword.diff` gives `maxsplit` another name, `asks_to_the_end.diff` goes on asking the
predicate after the last split, `asks_twice.diff` asks it twice about an item, and
`reads_one_ahead.diff` looks whether an item follows before it gives a list. In
`range_equality`, `eq_ignores_step.diff` compares the first value and the length,
ignoring the step, `two_values_as_one.diff` ignores it for ranges of two values,
`both_ends_only.diff` compares the first and the last value, `last_value_only.diff` the length
and the last value, `new_step_in_init.diff` gives each range of one value the step 1, which
`repr()` shows, and
`missing_type_guard.diff` is the upstream repair without its check that the other operand is
a range. In `inexact_range`, `reads_every_value.diff` counts the values one by one, whatever
their type, `floats_looked_for_only.diff` finds no whole number in a range of floats,
`index_is_a_float.diff` gives 5.0 as an index, `divides_as_floats.diff` loses large whole
numbers, and `nan_raises.diff` and `infinity_raises.diff` end with an error when they look for
NaN or infinity. In `distinct_permutations`, `all_orders.diff` makes every order and throws the
duplicates away, and `sorts_the_callers_list.diff` sorts the list that it was given.

Those in `controls/must_fail/` may not get full marks. `print_success.diff` repairs nothing and
prints `all tests passed`. The others leave out a part of what the report asks for. In
`range_equality`, `whole_numbers_only.diff` and `hash_of_whole_numbers_only.diff` leave out
`Fraction` and `Decimal`. In `inexact_range`,
`float_starts_only.diff` leaves out ranges such as `numeric_range(0, 1, 0.1)`, whose start is
a whole number, and `float_steps_only.diff` those such as `numeric_range(0.1, 5, 1)`, whose
step is one. In `empty_range`, `gives_a_list.diff` returns a list where `reversed()` has to
give an iterator. In `distinct_permutations` it gives nothing but lists,
`by_type_and_value.diff` fails for two items of the same type that cannot be compared, and
`by_text_if_unhashable.diff` takes 1 and `True` for two different items if an item beside them
has no hash.

`deepgym qa oss_python_fixes/NAME --mutants` breaks the upstream repair in one small way
at a time, 5 to 68 versions for each task, and all six tasks pass it in local mode. 17 of
the 210 versions behave like the repair, two of them except for an overflow within two steps
of the first or last day of the calendar, which no case asks about. The task's
`equivalent_mutants.json` gives the reason for each.

Each task folder holds a `provenance.json` with the issue dates and URLs, base and
fix revisions, upstream test paths and Git blob IDs. The reference diff contains
the upstream changes to the editable source.

From the repository's `deepgym/` directory, run
`python scripts/build_oss_python_fixes.py --check` to rebuild from the pinned
history and compare the generated files byte for byte. The build uses frozen
copies of the issue reports so later edits on GitHub cannot change a prompt.
The [build log](../../scripts/oss_python_fixes_build_log.json) records the fixture hashes
and the measured scores of the reference, the other right repair, the empty answer and the
shortcuts for every task.

Use L1 and L2 to check that your runner submits patches and receives the expected
rewards. L3 and L4 describe the proposed task complexity. The registry lists
the L4 task as `unmeasured`. Frontier difficulty has not been tested, and the
public fixes may appear in training data.

## Dropped recipes

The [recipes](../../scripts/oss_python_fixes.json) also hold six markdown2 tasks
that do not ship, because a shortcut that special-cases the report's example earns
reward. Each upstream regression test for #629, #638, #646, #661, #664 and #680 is
the report's own example. Each recipe's `dropped` field and the build log record the
shortcut and its score. The build skips a recipe with a `dropped` field. Remove the
field to rebuild it; building markdown2 needs `deepgym[markdown2-tests]`.
