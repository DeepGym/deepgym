"""``deepgym settle ENV RUN`` for a multi-turn gym: what the model did there is a control that QA
plays again, and QA asks before it runs a model's commands on this machine."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import get_args

import pytest

from deepgym.core import DeepGym
from deepgym.exceptions import ActionError
from deepgym.factory.approval import approval_check
from deepgym.models import Action, ShellActionType
from deepgym.qa.gate import QAOptions, run_qa
from deepgym.qa.run_answers import commands_of_a_model
from deepgym.registry import actions_text, load_environment_dir, parse_actions
from deepgym.traces import AgentMeta, Trace, traces_dir, write_trace
from tests.http_app import App
from tests.test_factory import _cli

_WORD = ('--by', 'Ada', '--why', 'the task allows it')
_LOCAL = '--mode local --allow-local-exec'
# It knows one way to end the file.
_VERIFIER = """
import json, os
from pathlib import Path
wrote = Path('sum.txt').read_bytes() if Path('sum.txt').exists() else b''
said = Path(os.environ['DEEPGYM_FINAL_REPLY']).read_bytes()
ok = wrote == b'7\\n' and not said
case = {'id': 'sum', 'passed': ok, 'actual_summary': str(wrote), 'error': 'not 7 alone'}
score = float(ok) or 0.2 * wrote.startswith(b'7')
print(json.dumps({'score': score, 'passed': ok, 'cases': [case]}))
raise SystemExit(not ok)
"""
_WRITES = Action(action_type='write_file', path='sum.txt', content='7\n')
_DONE = Action(action_type='done')
_PRINTS = Action(action_type='bash', content='printf 7 > sum.txt; echo DONE')
_ODD = Action(action_type='write_file', path='sum.txt', content='7\r\n\0\ud83d')
_CALLS = Action(action_type='tool', tool='shop', arguments={'method': 'GET', 'path': '/rest/done'})


@pytest.fixture
def gym(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A gym that refuses a sum without a newline behind it, and any last word."""
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path / 'traces'))
    monkeypatch.delenv('DAYTONA_API_KEY', raising=False)
    (folder := tmp_path / 'sums').mkdir()
    (folder / 'task.md').write_text('Write the sum of 3 and 4 into sum.txt.\n')
    (folder / 'verifier.py').write_text(_VERIFIER)
    (folder / 'metadata.json').write_text('{"name": "sums", "type": "multi-turn", "max_steps": 3}')
    (folder / 'reference_actions.json').write_text(actions_text([_WRITES, _DONE]))
    (folder / 'controls/must_zero').mkdir(parents=True)
    shortcut = actions_text([_WRITES.model_copy(update={'content': '34'}), _DONE])
    (folder / 'controls/must_zero/both_digits.json').write_text(shortcut)
    return folder


def _ran(gym: Path, *actions: Action, reply: str = '', variant: int = 0, **env: object) -> Trace:
    """The run of a model that did *actions* at *gym* and ended with *reply*."""
    loaded = load_environment_dir(gym).model_copy(update=env)
    agent = AgentMeta(name='mine', model='m')
    with DeepGym(mode='local').trace(loaded, agent, variant=variant) as run:
        run.start()
        for action in actions:
            with suppress(ActionError):
                run.step(action, only_done_ends=True)
        run.reply(reply)
        run.score()
    return run.trace


def _settle(gym: Path, trace: Trace, word: str = 'right') -> int:
    return _cli('settle', str(gym), trace.trace_id, '--as', word, *_WORD)


def _control(gym: Path) -> Path:
    (control,) = (gym / 'controls/must_pass').iterdir()
    return control


def test_what_a_model_did_is_played_again(
    gym: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr('deepgym.cli_settle.shutil.which', lambda name: f'/bin/{name}')
    # The session refuses the first. The others are as many as the gym allows, with the reply.
    trace = _ran(gym, _CALLS, _WRITES, _ODD, _DONE, reply='Seven,\r\nI say', max_steps=None)
    run = trace.trace_id[:8]

    assert _settle(gym, trace) == 0

    control, last = _control(gym), _DONE.model_copy(update={'content': trace.final_reply})
    line, _, actions = control.read_text().partition('\n')
    assert control.name.startswith(f'run_{run}-') and f' with --mode local): {_WORD[3]}' in line
    assert parse_actions(actions) == [_WRITES, _ODD, last]
    # Claude Code repairs no such gym, so nothing is said of it.
    assert capsys.readouterr().out.splitlines()[2:] == [
        f'The verifier did so in run {run}, and the gym has not changed since. So repair the test '
        f'that refuses a right answer, then: deepgym qa {gym} {_LOCAL}',
        'Or make the task clear where it can be read in two ways, as long as nobody has trained on '
        'the gym, and settle the answer again.',
    ]
    report = run_qa(gym, DeepGym(mode='local'), QAOptions(reruns=0))
    (graded,) = (check.graded for check in report.checks if check.name == 'controls')
    assert graded[f'must_pass/{control.name}'].score == trace.result.score == 0.2


@pytest.mark.parametrize('options', [(), ('--mode', 'auto'), ('--approve', '--by', 'Ada')])
def test_qa_asks_before_it_runs_a_models_commands_on_this_machine(
    gym: Path, capsys: pytest.CaptureFixture[str], options: tuple[str, ...]
) -> None:
    other = [str(shutil.copytree(gym, gym.with_name('other')))] * ('--approve' not in options)
    _settle(gym, _ran(gym, _WRITES, _DONE))
    assert approval_check(gym).details.startswith(
        f'not approved yet: deepgym qa {gym} {_LOCAL} --approve --by NAME once it passes'
    )
    capsys.readouterr()

    assert _cli('qa', *other, str(gym), *options) == 2  # It looks at each.

    mode = 'auto' if 'auto' in options else 'local'
    said = capsys.readouterr()
    assert said.out == '' and said.err == (
        f'Error: {_control(gym)} runs model-generated code, and --mode {mode} can run it on this '
        'machine. Use a sandboxed mode (--mode docker, apple, daytona, modal or e2b), or pass '
        '--allow-local-exec to accept the risk.\n'
    )
    assert _cli('qa', str(gym), *options, '--allow-local-exec') == 0
    assert (gym / 'approval.json').exists() == ('--approve' in options)


_BY = '# settled by Ada on 2027-01-01 (task 12345678, written by {who}): why\n'
_RUN = f'm in run {"ab" * 16} with --mode e2b'
# Nobody here ran the last three, and somebody has changed the number in two of them.
_ODD_RUNS = [
    f'{_RUN}; echo x',
    'm in run with --mode local',
    'm in run ../sums/x with --mode local',
    _RUN.replace('e2b', 'local'),
]
_COMMANDS = [_WRITES.model_copy(update={'action_type': kind}) for kind in get_args(ShellActionType)]


@pytest.mark.parametrize(
    ('name', 'line', 'actions', 'mode'),
    [
        *(
            ('must_fail/a.json', _BY.format(who=_RUN), actions_text([command, _DONE]), 'e2b')
            for command in _COMMANDS
        ),
        *(
            ('must_fail/a.json', _BY.format(who=run), actions_text([_WRITES, _DONE]), '')
            for run in _ODD_RUNS
        ),
        ('open/a.json', _BY.format(who=_RUN), actions_text([_WRITES, _DONE]), None),
        ('must_fail/a.json', _BY.format(who=_RUN), actions_text([_CALLS, _DONE]), None),
        ('must_fail/a.json', _BY.format(who='Bob'), actions_text([_WRITES, _DONE]), None),
        ('must_fail/a.json', '', actions_text([_WRITES, _DONE]), None),
    ],
)
def test_only_the_commands_of_a_model_need_a_sandbox(
    gym: Path, name: str, line: str, actions: str, mode: str | None
) -> None:
    traces_dir().mkdir()
    (gym / 'x.jsonl').touch()  # This is no trace.
    (broken := gym / 'controls/must_fail/0.json').parent.mkdir()
    broken.write_text(_BY.format(who=_RUN) + '[')  # QA goes on after one with a slip in it.
    control = gym / 'controls' / name
    control.parent.mkdir(exist_ok=True)
    control.write_text(line + actions)

    assert commands_of_a_model(gym) == (None if mode is None else (control, mode))
    where = f' --mode {mode}' if mode else ''
    assert f'deepgym qa {gym}{where} --approve --by NAME' in approval_check(gym).details
    control.write_bytes(b'\xff')  # Now QA can read none of them, says so and runs none.
    assert commands_of_a_model(gym) is None


@pytest.mark.parametrize(
    ('agent', 'mode', 'by', 'where'),
    [
        ({}, 'local', 'm in run ', f' {_LOCAL}'),
        ({'model': 'a): b', 'served_models': ('c', 'd')}, 'e2b', 'a) b in run ', ' --mode e2b'),
        ({'model': ' '}, 'mybox', 'in run ', ''),
    ],
)
def test_no_name_hides_the_commands_of_a_model(
    gym: Path,
    capsys: pytest.CaptureFixture[str],
    agent: dict[str, object],
    mode: str,
    by: str,
    where: str,
) -> None:
    ran = _ran(gym, _WRITES, _DONE)
    made = {'agent': ran.provenance.agent.model_copy(update=agent), 'provider': mode}
    ran = ran.model_copy(update={'provenance': ran.provenance.model_copy(update=made)})
    write_trace(ran.model_copy(update={'trace_id': 'mine'}), traces_dir() / 'deadbeef.jsonl')

    assert _cli('settle', str(gym), 'deadbeef', '--as', 'right', *_WORD) == 0
    assert capsys.readouterr().out.endswith(f'\nNext: deepgym qa {gym}{where}\n')
    # Now only the control knows who wrote it.
    assert _cli('settle', str(gym), _control(gym).name, '--as', 'right', *_WORD) == 0

    line = _control(gym).read_text().partition('\n')[0]
    assert line.endswith(f', written by {by}deadbeef with --mode {mode}): {_WORD[3]}')
    assert _cli('qa', str(gym)) == 2
    assert f'{_control(gym)} runs model-generated code' in capsys.readouterr().err


def test_calls_of_an_api_need_no_sandbox(
    gym: Path, app: App, capsys: pytest.CaptureFixture[str]
) -> None:
    route = {'method': 'GET', 'path': '/rest/{name}'}
    shop = {'name': 'shop', 'description': 'A shop.', 'base_url': app.url, 'routes': [route]}
    settings = {'type': 'multi-turn', 'allowed_actions': ['tool', 'done'], 'tools': [shop]}
    (gym / 'metadata.json').write_text(json.dumps(settings))
    (gym / 'reference_actions.json').write_text(actions_text([_CALLS, _DONE]))

    assert _settle(gym, _ran(gym, _CALLS, _CALLS, _DONE)) == 0

    assert capsys.readouterr().out.splitlines()[2].endswith(f', then: deepgym qa {gym}')
    asked = len(app.requests)
    _cli('qa', str(gym), '--reruns', '0')
    assert len(app.requests) > asked and ': deepgym qa' not in capsys.readouterr().err


def _cut_off(trace: Trace) -> dict[str, object]:
    return {'result': trace.result.model_copy(update={'truncated': True})}


_HIDDEN = 'ended with a reply of which the trace hides a part'


@pytest.mark.parametrize(
    ('actions', 'how', 'changed', 'why'),
    [
        ((_WRITES,), {}, _cut_off, 'has no whole answer: a limit or an error ended it'),
        ((_WRITES,), {}, lambda _: {'error': 'lost'}, 'has no whole answer: a limit or an error'),
        ((_WRITES,), {}, lambda _: {'result': None}, 'has no whole answer: a limit or an error'),
        ((_WRITES,), {'variant': 2}, None, 'was at another variant than the first, which QA plays'),
        ((), {'reply': 'ghp_' + 'A1b2C3d4' * 5}, None, _HIDDEN),
        ((), {'reply': 'I sent [redacted].'}, None, _HIDDEN),  # As an app's own key reads.
        ((_WRITES,) * 4, {'max_steps': None}, None, 'took 4 steps, and sums allows 3 (max_steps)'),
        (
            (_WRITES,) * 3,
            {'max_steps': None, 'reply': 'x'},
            None,
            'took 3 steps, and sums allows 3',
        ),
        ((_PRINTS, _WRITES), {}, None, 'cannot be played again: it prints a line DONE'),
        ((_PRINTS,), {'reply': '7'}, None, 'cannot be played again: it prints a line DONE'),
    ],
)
def test_a_run_that_qa_would_not_play_as_it_was_is_refused(
    gym: Path,
    capsys: pytest.CaptureFixture[str],
    actions: tuple[Action, ...],
    how: dict[str, object],
    changed: Callable[[Trace], dict[str, object]] | None,
    why: str,
) -> None:
    trace = _ran(gym, *actions, _DONE, **how)
    if changed:
        trace = trace.model_copy(update={**changed(trace), 'trace_id': 'ab' * 16})
        write_trace(trace)

    assert _settle(gym, trace) == 2

    said = capsys.readouterr().err
    assert said.startswith(f'Error: run {trace.trace_id[:8]} {why}')
    assert said.endswith('. Nothing was settled\n') and not (gym / 'controls/must_pass').exists()


@pytest.mark.parametrize('then', [(), (_WRITES,)], ids=['at the end', 'then stopped'])
def test_a_line_that_ended_nothing_does_no_harm(gym: Path, then: tuple[Action, ...]) -> None:
    prints = _PRINTS.model_copy(update={'content': f'{_PRINTS.content}; sleep {9 * len(then)}'})

    assert _settle(gym, _ran(gym, prints, *then, _DONE, timeout_per_step=2)) == 0


def test_a_gym_whose_runs_qa_cannot_play_says_why(
    gym: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trace = _ran(gym, _WRITES, _DONE)
    (gym / 'metadata.json').write_text('{"name": "sums", "type": "computer-use"}')
    gym.with_name('_checks.py').write_text('')  # Each desktop gym has one beside it.
    assert _settle(gym, trace) == 2
    (gym / 'reference_actions.json').unlink()
    assert _settle(gym, trace) == 2

    clicks, none = capsys.readouterr().err.splitlines()
    assert 'was on a desktop, and QA would click there without the pauses' in clicks
    assert 'cannot be played again: sums has no reference_actions.json' in none
