"""``deepgym compare A B``: what it reads, the sentence it begins with, and the numbers below."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from deepgym.cli import main
from deepgym.compare import Attempt, CompareReport, attempts_from_traces, compare
from deepgym.compare_files import with_names_of
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.screen import ScreenAttempt
from deepgym.traces import Trace, export_traces, write_trace
from tests.test_compare import _result, _trace

Said = Callable[..., tuple[int, str, str]]
Counts = Mapping[str, tuple[int, int]]
"""For each task: how many attempts solved it, of how many."""


@pytest.fixture
def said(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> Said:
    """Run ``deepgym`` with the arguments given: its exit code, stdout and stderr."""
    monkeypatch.chdir(tmp_path)

    def run(*args: str) -> tuple[int, str, str]:
        monkeypatch.setattr(sys, 'argv', ['deepgym', *args])
        try:
            main()
            code = 0
        except SystemExit as exc:
            code = exc.code
        return code, *capsys.readouterr()

    return run


def _screen(
    name: str,
    tasks: Counts,
    *,
    lacking: int = 0,
    cut: int = 0,
    effort: str | None = 'max',
    login: str | None = None,
    **header: object,
) -> str:
    """Write the report of a screen of *name* as `<name>.jsonl`, each task with *lacking* more
    attempts that got no verdict. The model's output limit cut off the last *cut* of each task.
    The attempts with a verdict asked for *effort*, or name none. *login* is why a login has no
    known cost."""
    start = {'type': 'header', 'protocol': 'reward-spread', 'primary_model': name,
             'models': {name: 'openai-completion'}, 'provider': 'docker',
             'deepgym_version': '0.8.22', 'sampling': {'effort': 'maximum'}}  # fmt: skip
    rows = [start | header]
    for task, (solved, attempts) in tasks.items():
        scores = [1.0] * solved + [0.0] * (attempts - solved) + [None] * lacking
        judged = [
            {'score': score, 'passed': None if score is None else score == 1,
             'reason': 'provider_error' if score is None else None,
             'truncated': number >= len(scores) - cut,
             'effort': None if score is None else effort, 'unknown_cost_reason': login}
            for number, score in enumerate(scores)
        ]  # fmt: skip
        rows.append({'type': 'task', 'task_id': task, 'environment_sha256': f'hash of {task}',
                     'attempts': judged})  # fmt: skip
    rows.append({'type': 'summary', 'attempts': 0})
    Path(f'{name}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return f'{name}.jsonl'


def _tasks(*counts: tuple[int, int]) -> Counts:
    return {f't{number}': count for number, count in enumerate(counts)}


def _single(solved: int, tasks: int) -> Counts:
    """*tasks* with one attempt each, of which the first *solved* passed."""
    return _tasks(*[(int(number < solved), 1) for number in range(tasks)])


def test_two_screens_of_the_same_tasks(
    said: Said, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """From the command that writes the reports to the one that compares them."""
    monkeypatch.setattr('deepgym.registry._get_cache_dir', lambda: tmp_path / 'cache')
    solves = {'small': 1, 'large': 2}

    def fake_runner(*_: object, **__: object) -> Callable[..., ScreenAttempt]:
        def attempt(env: Environment, model: str, number: int) -> ScreenAttempt:
            won = number <= solves[model]
            trace_id = f'{env.name}-{model}-{number}'
            return ScreenAttempt(trace_id=trace_id, score=float(won), passed=won)

        return attempt

    monkeypatch.setattr('deepgym.screen_runner.make_runner', fake_runner)
    names = ('coin_change', 'two_sum', 'climbing_stairs')
    local = ('--mode', 'local', '--allow-local-exec', '--skip-start-state', '--attempts', '4')
    for model in solves:
        code, _, err = said('screen', *names, *local, '--model', model, '--out', f'{model}.jsonl')
        assert code == 0, err

    assert said('compare', 'small.jsonl', 'large.jsonl') == (0, """\
large solved more than small on these 3 tasks (6 of 12 attempts against 3 of 12), but that may be \
chance.

A  small  pass rate 25.0%, 12 attempts  (small.jsonl)
B  large  pass rate 50.0%, 12 attempts  (large.jsonl)

Could that be chance?
  It may. Two equally good models would differ at least this much in 42 of 100 such comparisons \
(p = 0.423).
What about other tasks like these?
  Not certain. Over all such tasks, large can be anything from 25.6 points worse to 55.6 points \
better on average (95% interval). Here it is 25.0 points better.
Tasks are paired by their name, or by their content if only the name differs.
""", '')  # fmt: skip


@pytest.mark.parametrize(
    ('a', 'b', 'sentence'),
    [
        (
            _single(3, 8),
            _single(7, 8),
            'new solved more than old on these 8 tasks (7 of 8 against 3 of 8), '
            'but that may be chance.',
        ),
        (
            _single(18, 20),
            _single(4, 20),
            'old solved more than new on these 20 tasks (18 of 20 against 4 of 20), '
            "and that's unlikely to be chance.",
        ),
        (
            _single(2, 4),
            _single(2, 4),
            'old and new did equally well on these 4 tasks (2 of 4 each).',
        ),
        (
            _tasks((1, 2), (1, 2), (1, 2)),
            _tasks((2, 4), (2, 4), (2, 4)),
            'old and new did equally well on these 3 tasks (3 of 6 attempts and 6 of 12).',
        ),
        # The average over the tasks, not 9 of 14 against 5 of 9.
        (
            _tasks((3, 3), (1, 3), (1, 3)),
            _tasks((3, 3), (6, 10), (0, 1)),
            'old solved more than new on these 3 tasks (55.6% against 53.3%), '
            'but that may be chance.',
        ),
        # However sure it is about these: they say little about the next task.
        (
            _tasks((5, 8), (8, 8), (0, 8)),
            _tasks((0, 8), (3, 8), (0, 8)),
            'old solved more than new on these 3 tasks (13 of 24 attempts against 3 of 24). '
            "That's unlikely to be chance, but 3 tasks are too few to say the same of others.",
        ),
        (
            _tasks((0, 8)),
            _tasks((8, 8)),
            'new solved more than old on this task (8 of 8 attempts against 0 of 8). '
            "That's unlikely to be chance, but one task is too few to say the same of others.",
        ),
        (
            _single(1, 2),
            _single(2, 2),
            'new solved more than old on these 2 tasks (2 of 2 against 1 of 2), '
            'but that may be chance, and 2 tasks are too few to say anything of others.',
        ),
        (
            _tasks((8, 8), (3, 8)),
            _tasks((8, 8), (3, 8)),
            'old and new did equally well on these 2 tasks (11 of 16 attempts each), '
            'but 2 tasks are too few to say the same of others.',
        ),
    ],
)
def test_it_begins_with_one_sentence_to_pass_on(
    a: Counts, b: Counts, sentence: str, said: Said
) -> None:
    code, out, err = said('compare', _screen('old', a), _screen('new', b))
    assert (code, out.split('\n')[0], err) == (0, sentence, '')
    # Between equals there is no difference to explain.
    assert ('Could that be chance?' in out) == ('equally well' not in sentence)
    assert ('Here it is' in out) == ('equally well' not in sentence)
    assert 'What about other tasks like these?' in out


def test_it_names_nobody_better_if_the_rate_and_the_test_disagree(said: Said) -> None:
    """The test weighs a task by its attempts. By the average over the tasks A is ahead."""
    a = _tasks((40, 100), (1, 1), (1, 1))
    b = _tasks((65, 100), (0, 1), (0, 1))
    code, out, _ = said('compare', _screen('old', a), _screen('new', b))
    assert code == 0 and out.startswith(
        'On these 3 tasks, new is ahead if each attempt counts the same, but not if each task '
        'does, so neither is clearly better.\n'
    )
    assert '  Unlikely.' in out and 'old can be anything from' in out
    assert 'Here it is 58.3 points better.' in out


def test_the_numbers_are_those_of_the_report(said: Said) -> None:
    """The example in `docs/compare.md`: 12 tasks gained and 6 lost out of 100."""
    a = _tasks(*[(0, 1)] * 12, *[(1, 1)] * 6, *[(1, 1)] * 82)
    b = _tasks(*[(1, 1)] * 12, *[(0, 1)] * 6, *[(1, 1)] * 82)
    files = _screen('old', a), _screen('new', b)
    _, out, _ = said('compare', *files)
    assert 'new can be anything from 2.4 points worse to 14.2 points better on average' in out
    assert 'Here it is 6.0 points better.' in out
    assert '  It may. ' in out and 'in 24 of 100 such comparisons (p = 0.238).' in out
    _, out, _ = said('compare', *files[::-1])  # The same of the other side.
    assert 'new can be anything from 2.4 points worse to 14.2 points better on average' in out

    code, out, err = said('compare', *files, '--json')
    report = CompareReport.model_validate_json(out)
    assert (code, err, report.compared) == (0, '', 100)
    assert (report.gains[1].mean, report.significance.p_value) == pytest.approx(
        (0.06, 0.2379), 1e-3
    )


def test_a_gain_that_holds_for_other_tasks_is_said_to(said: Said) -> None:
    files = _screen('old', _single(0, 12)), _screen('new', _single(12, 12))
    _, out, _ = said('compare', *files)
    assert '  Unlikely. ' in out and 'at least this much in fewer than 1 of 100 such' in out
    assert '  Likely better there too. Over all such tasks, new is 62.6 to 100.0 points' in out
    _, out, _ = said('compare', *files[::-1])
    assert '  Likely better there too. Over all such tasks, new is 62.6 to 100.0 points' in out


def test_it_is_not_certain_of_others_where_it_may_be_chance_here(said: Said) -> None:
    """The interval can just miss the zero while the p-value stays above its bound."""
    a, b = (_tasks(*[(solved, 8)] * 16) for solved in (3, 4))
    _, out, _ = said('compare', _screen('old', a), _screen('new', b))
    assert out.split('\n')[0].endswith(', but that may be chance.')
    assert '  Not certain. Over all such tasks, new is 0.1 to 22.1 points better' in out


def test_nothing_is_compared_between_different_gyms(said: Said) -> None:
    files = _screen('old', {'mine/a': (1, 2)}), _screen('new', {'mine/b': (1, 2), 'mine/c': (0, 2)})
    code, out, err = said('compare', *files)
    assert (code, err) == (2, '')
    assert (
        out
        == """\
Nothing was compared: no task has a verdict on both sides for the same gym.

A  old  2 attempts  (old.jsonl)
B  new  4 attempts  (new.jsonl)
Left out, only in A: mine/a
Left out, only in B: mine/b, mine/c
"""
    )
    code, out, _ = said('compare', *files, '--json')
    assert (code, CompareReport.model_validate_json(out).only_b) == (2, ('mine/b', 'mine/c'))


def test_it_says_what_was_not_run_alike(said: Said) -> None:
    """The gain can come from there: the agent, the sandbox or the version."""
    alike = _screen('old', _single(1, 3)), _screen('new', _single(3, 3))
    assert 'Not run alike' not in said('compare', *alike)[1]
    unlike = {'models': {'other': 'claude-code'}, 'provider': 'e2b', 'deepgym_version': '0.9.0'}
    unlike['sampling'] = {'effort': 'high'}
    other = _screen('other', _single(3, 3), effort='high', **unlike)
    _, out, _ = said('compare', alike[0], other)
    assert (
        'Not run alike, which can make a difference too: agent (openai-completion and '
        'claude-code), effort (max and high), sandbox (docker and e2b), '
        'DeepGym (0.8.22 and 0.9.0)\n'
    ) in out


def test_one_model_at_two_efforts_goes_by_both(said: Said) -> None:
    """By what its attempts asked for: the most is `max` for one model and `ultra` for another."""
    for name, solved in ('ultra', 0), ('max', 4):
        Path(_screen('a', _tasks((solved, 4)), effort=name)).rename(f'{name}.jsonl')
    _, out, _ = said('compare', 'ultra.jsonl', 'max.jsonl')
    assert out.startswith('a at effort max solved more than a at effort ultra on this task (4 of ')
    assert 'effort (ultra and max)\n' in out
    of_another = _screen('b', _tasks((4, 4)), effort='max', provider='e2b')
    _, out, _ = said('compare', 'ultra.jsonl', of_another)  # Each at the most that it has.
    assert out.startswith('b solved more than a on this task')
    assert 'make a difference too: sandbox (docker and e2b)\n' in out


def test_an_effort_that_nothing_names(said: Said) -> None:
    """Claude Code with a login in a sandbox gets `max` and doesn't say so. With a key, and as with
    another agent, the model has no levels then. Without a verdict, and of a trace, nothing is
    known."""
    high = {'effort': 'high', 'sampling': {'effort': 'high'}}
    claude_code = {'models': {'opus': 'claude-code'}}
    login = {'effort': None, 'login': 'a login has no price', **claude_code}
    Path(_screen('opus', _tasks((4, 4)), **login)).rename('login.jsonl')
    Path(_screen('opus', _tasks((0, 4)), **login | high)).rename('high.jsonl')
    _, out, _ = said('compare', 'high.jsonl', 'login.jsonl')
    assert out.startswith('opus at effort max solved more than opus at effort high on this task')
    assert 'effort (high and max)\n' in out
    plain = _screen('plain', _tasks((0, 4)), effort=None)
    _, out, _ = said('compare', plain, _screen('large', _tasks((4, 4)), **high))
    assert out.startswith('large at effort high solved more than plain on this task')
    assert 'effort (no levels and high)\n' in out
    assert 'effort' not in said('compare', plain, 'login.jsonl')[1]  # Each at the most it has.
    with_a_key = _screen('opus', _tasks((4, 4)), effort='xhigh', **claude_code)
    assert 'effort' not in said('compare', with_a_key, 'login.jsonl')[1]  # So is each here.
    haiku = _screen('haiku', _tasks((4, 4)), effort=None, models={'haiku': 'claude-code'})
    _, out, _ = said('compare', 'high.jsonl', haiku)
    assert out.startswith('haiku solved more than opus at effort high on this task')
    assert 'effort (high and no levels)\n' in out
    codex = _screen('astra', _tasks((4, 4)), **login | {'models': {'astra': 'codex'}})
    assert 'effort' not in said('compare', 'high.jsonl', codex)[1]
    write_trace(_traces('a', 1.0)[0], Path('trace.jsonl'))
    for other in (_screen('down', {'t0': (0, 0)}, lacking=2), 'trace.jsonl'):
        for sides in ('high.jsonl', other), (other, 'high.jsonl'):
            _, out, err = said('compare', *sides)
            assert 'Nothing was compared' in out and 'effort' not in out, err


def test_it_says_what_it_leaves_out(said: Said) -> None:
    """A gym that changed, one without a verdict on a side, and single attempts without one."""
    a = _screen('old', {'same': (1, 2), 'edited': (0, 2), 'down': (0, 0)}, lacking=1)
    b = _screen('new', {'same': (2, 2), 'edited': (2, 2), 'down': (2, 2)})
    Path(b).write_text(Path(b).read_text().replace('hash of edited', 'another'))
    code, out, _ = said('compare', a, b)
    assert code == 0 and out.startswith('new solved more than old on this task')
    assert 'A  old  pass rate 50.0%, 2 attempts  (old.jsonl)' in out
    assert 'Left out, attempts without a verdict in A: 3 provider_error\n' in out
    assert (
        'Left out, not the same in A and B, since the gym or the rule for a pass changed: edited'
        in out
    )
    assert 'Left out, no verdict in A or none in B: down' in out


def test_a_pass_by_the_old_rule_is_not_compared_with_one_by_the_new(said: Said) -> None:
    """DeepGym up to 0.8.21 failed full marks if the verifier did not say `passed`."""
    a = _screen('old', _tasks((2, 2)), deepgym_version='0.8.21')
    Path(a).write_text(Path(a).read_text().replace('"passed": true', '"passed": false'))
    code, out, _ = said('compare', a, _screen('new', _tasks((2, 2))))
    assert code == 2 and 'the rule for a pass changed: t0' in out


def test_a_gym_is_the_same_in_another_folder(said: Said) -> None:
    """A screen names a folder by its path. What it holds tells, not where it lies."""
    a = _screen('old', {'/home/anna/gyms/cents': (1, 4), 'mine/both': (0, 4), 'gone': (1, 4)})
    b = _screen('new', {'/srv/cents': (3, 4), 'mine/both': (1, 4), 'other': (1, 4)}, cut=1)
    Path(b).write_text(Path(b).read_text().replace('hash of /srv/', 'hash of /home/anna/gyms/'))
    _, out, _ = said('compare', a, b)
    assert out.startswith(
        'new solved more than old on these 2 tasks (4 of 8 attempts against 1 of 8)'
    )
    assert 'only in A: gone\n' in out and 'only in B: other\n' in out
    assert out.endswith(' 2 of 8 attempts in B\n')


def test_a_copy_under_another_name_is_a_task_of_its_own(said: Said) -> None:
    """A name that both sides have comes first, also where several gyms hold the same."""
    a = _screen('old', {'gym': (1, 4), 'twin': (0, 4)})
    b = _screen('new', {'gym': (2, 4), 'twin': (1, 4), 'third': (4, 4)})
    for path in map(Path, (a, b)):
        path.write_text(re.sub(r'hash of \w+', 'one hash', path.read_text()))
    _, out, _ = said('compare', a, b)
    assert out.startswith(
        'new solved more than old on these 2 tasks (3 of 8 attempts against 1 of 8)'
    )
    assert 'only in B: third\n' in out


def test_attempts_that_a_limit_cut_off_are_told_from_wrong_answers(said: Said) -> None:
    """The model may know the answer. Those that passed all the same and those without a verdict
    are no part of it, nor is a task that only one side has."""
    a = _screen('small', {'t0': (0, 3), 't1': (0, 3), 'gone': (0, 3)}, cut=3)
    b = _screen('large', {'t0': (1, 3), 't1': (3, 3)}, cut=1)
    line = "Cut off by a limit, such as the model's output limit, and counted as not solved: "

    _, out, _ = said('compare', a, b)
    assert out.splitlines()[-1] == f'{line}6 of 6 attempts in A, 1 of 6 attempts in B'

    _, out, _ = said('compare', _screen('none', {'t0': (0, 3)}, lacking=1, cut=1), b)
    assert out.splitlines()[-1] == f'{line}1 of 3 attempts in B'

    _, out, _ = said('compare', _screen('none', {'t1': (0, 3)}), b)
    assert 'Cut off' not in out


@pytest.mark.parametrize(
    ('cut', 'score', 'some'), [(3, 0.0, False), (2, 0.0, True), (3, 0.5, True)]
)
def test_two_models_that_finished_no_answer_are_no_draw(
    cut: int, score: float, some: bool, said: Said
) -> None:
    a = _screen('small', {'t0': (0, 3), 'gone': (0, 3)}, cut=3)
    b = _screen('large', {'t0': (0, 3)}, cut=cut)
    Path(b).write_text(Path(b).read_text().replace('"score": 0.0', f'"score": {score}'))
    code, out, _ = said('compare', a, b)
    first = "small and large can't be told apart on this task: a limit cut off each attempt."
    assert (code, out.startswith(f'{first}\n')) == (0, not some)
    assert ('did equally well' in out) == ('What about other tasks' in out) == some
    assert out.splitlines()[-1].endswith(f': 3 of 3 attempts in A, {cut} of 3 attempts in B')
    assert ("large and small can't be told apart" in said('compare', b, a)[1]) != some


@pytest.mark.parametrize(
    ('a', 'b', 'tasks', 'needed'),
    [
        (3, 3, 1, '4 with each model'),
        (4, 4, 1, None),
        (2, 2, 2, '3 with each model at each task'),
        (3, 3, 2, None),
        (1, 1, 5, '2 with each model at each task'),
        (1, 1, 6, None),
        (39, 1, 1, '4 with each model'),  # a p-value of 0.05
        (1, 40, 1, None),
    ],
)
def test_it_says_when_no_result_could_be_sure(
    a: int, b: int, tasks: int, needed: str | None, said: Said
) -> None:
    none, every = _tasks(*[(0, a)] * tasks), _tasks(*[(b, b)] * tasks)
    one = _screen('small', {**none, 'edited': (0, 9)})
    Path(one).write_text(Path(one).read_text().replace('hash of edited', 'another'))
    _, out, _ = said('compare', one, _screen('large', {**every, 'edited': (9, 9)}))
    more = f'). With so few attempts the answer is always "It may": take at least {needed}.\n'
    few = needed is not None
    assert ('  It may. ' in out) == ('With so few' in out) == (more in out) == few


def test_a_gym_without_a_hash_is_paired_by_its_name_only() -> None:
    one, other = (
        Attempt(key=key, score=1.0, has_verdict=True, solved=True) for key in ('billing', 'chess')
    )
    assert with_names_of([one], [other]) == [other]


def _traces(model: str, *scores: float) -> list[Trace]:
    """One attempt with each score at the same gym."""
    env = MultiTurnEnvironment(name='todo_list', task='Add a todo.', final_verifier_code='print(1)')
    traces = [
        _trace(f'{model}-{number}', _result(score), env) for number, score in enumerate(scores)
    ]
    agent = traces[0].provenance.agent.model_copy(update={'model': model})
    return [
        trace.model_copy(
            update={'provenance': trace.provenance.model_copy(update={'agent': agent})}
        )
        for trace in traces
    ]


def test_traces_in_folders_and_in_exports(said: Said) -> None:
    sides = {'small': _traces('small', 0.0, 0.0, 1.0), 'large': _traces('large', 1.0, 1.0, 1.0)}
    for name, traces in sides.items():
        for trace in traces:
            write_trace(trace, Path(name, f'{trace.trace_id}.jsonl'))
        export_traces(traces, 'jsonl', Path(f'{name}.jsonl'))
    Path('small', 'screen.jsonl').write_text('{"type": "header"}\n')  # what else lies there
    report = compare(*map(attempts_from_traces, sides.values()))

    for a, b in (('small', 'large'), ('small.jsonl', 'large.jsonl'), ('small', 'large.jsonl')):
        assert json.loads(said('compare', a, b, '--json')[1]) == report.model_dump(mode='json')
    _, out, _ = said('compare', 'small', 'large')
    assert out.startswith(
        'large solved more than small on this task (3 of 3 attempts against 1 of 3)'
    )


def test_one_trace_is_a_run_of_one_attempt(said: Said) -> None:
    for name, score in (('small', 0.0), ('large', 1.0)):
        write_trace(_traces(name, score)[0], Path(f'{name}.jsonl'))
    _, out, _ = said('compare', 'small.jsonl', 'large.jsonl')
    assert out.startswith(
        'large solved more than small on this task (1 of 1 against 0 of 1), but that may be '
        'chance, and one task is too few to say anything of others.\n'
    )


def test_models_that_do_not_tell_the_two_apart_are_a_and_b(said: Said) -> None:
    Path('b').mkdir()
    a = _screen('same', _single(1, 3))
    b = Path('b', Path(a).rename('kept.jsonl').name)
    b.write_text(Path(_screen('same', _single(3, 3))).read_text())
    _, out, _ = said('compare', 'kept.jsonl', str(b))
    assert out.startswith('B solved more than A on these 3 tasks (3 of 3 against 1 of 3), but')
    assert 'A  same  pass rate 33.3%, 3 attempts  (kept.jsonl)' in out


def test_a_gate_is_refused(said: Said) -> None:
    """It stops at the first high reward, so 1 of 1 is what it says of a model that solves half."""
    gate = _screen('gated', _single(1, 3), protocol='rule17-screen')
    code, out, err = said('compare', _screen('old', _single(1, 3)), gate)
    assert (code, out) == (2, '')
    assert err.startswith('Error: gated.jsonl is from `deepgym screen --gate`')


@pytest.mark.parametrize(
    ('content', 'error'),
    [
        ('', 'is no report of `deepgym screen`'),
        ('{"trace_id": "t", "reward": 1.0}\n', 'is no report of `deepgym screen`'),  # an RL row
        ('PAR1\x00\x15', 'is no report of `deepgym screen`'),
        ('{"type": "header"}\n{"type": "task", "atte', 'line 2 is damaged'),
    ],
)
def test_another_file_is_refused(content: str, error: str, said: Said) -> None:
    Path('other').write_text(content)
    code, _, err = said('compare', 'other', _screen('new', _single(1, 3)))
    assert code == 2 and error in err


def test_two_reports_in_one_file_are_refused(said: Said) -> None:
    """They can be of two models."""
    a, b = _screen('old', _single(1, 3)), _screen('new', _single(3, 3))
    Path('both.jsonl').write_text(Path(a).read_text() + Path(b).read_text())
    code, _, err = said('compare', 'both.jsonl', b)
    assert (code, err) == (2, 'Error: both.jsonl holds more than one report\n')


def test_a_folder_without_traces_is_refused(said: Said) -> None:
    Path('runs').mkdir()
    _screen('new', _single(1, 3))
    code, _, err = said('compare', 'runs', 'new.jsonl')
    assert (code, err) == (2, 'Error: runs has no trace files in it\n')
