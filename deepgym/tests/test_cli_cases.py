"""``deepgym run`` says why an answer failed, and leaves out what only QA reads."""

import contextlib
import io
import json
import re
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym import DeepGym
from deepgym.cli import _print_run_result, main
from deepgym.cli_cases import failed_cases
from deepgym.factory.scaffold import scaffold
from deepgym.models import CaseResult, RunResult
from deepgym.registry import load_environment_dir
from tests.test_harbor_task_config import task_folder
from tests.test_qa_mutants import needs_sandbox

_HASHES = re.compile('[0-9a-f]{64}')
_CUT_IN_QUOTES = f"{'x' * 299} [... 23 characters ...] {'y' * 99}'"
_CRASH = 'exited 1: Traceback' + 'x' * 479 + '\nKeyError: 3'


def _failed(**fields: object) -> CaseResult:
    return CaseResult(**({'id': 'test_0', 'passed': False, 'score': 0.0} | fields))


def _result(*cases: CaseResult, **fields: object) -> RunResult:
    values = {'score': 0.0, 'passed': False, 'output': '', 'stderr': '', 'exit_code': 1}
    more = {'execution_time_ms': 1.0, 'sandbox_id': 'local', 'cases': list(cases)}
    return RunResult(**(values | more | fields))


_LINES = {
    'answer': (
        _failed(input_summary="'ab'", expected_summary="'ba'", actual_summary="'a  b'"),
        "test_0 ('ab'): expected 'ba', got 'a  b'",
    ),
    'no-answer': (_failed(expected_summary='6'), 'test_0: expected 6, got nothing'),
    'error': (_failed(expected_summary='6', error='timed out\n'), 'test_0: timed out'),
    'only-got': (_failed(actual_summary='7 rows'), 'test_0: 7 rows'),
    'no-reason': (_failed(id=''), 'case 2: the grader gives no reason'),
    'input-once': (
        _failed(input_summary='f(1)', error='f(1): expected 2, got 3'),
        'test_0: f(1): expected 2, got 3',
    ),
    # As the graders of `deepgym new --kind script` wrote it, or a long reason cut short.
    'half-a-reason': (
        _failed(expected_summary='29', actual_summary="'4'", error="expected '29'"),
        "test_0: expected '29', got '4'",
    ),
    'a-whole-one': (
        _failed(actual_summary='x', error='expected 2, got 3'),
        'test_0: expected 2, got 3',
    ),
    'a-sentence': (
        _failed(actual_summary="['a']", error='still names the old file'),
        'test_0: still names the old file',
    ),
    # What nobody would see is written out, or the line would say "expected 10000, got 10000".
    'no-break-space': (
        _failed(expected_summary='10000', actual_summary='10\xa0000'),
        r'test_0: expected 10000, got 10\xa0000',
    ),
    'tab-in-a-reason': (_failed(error='expected a\tb, got ab'), r'test_0: expected a\tb, got ab'),
    'blank-at-the-end': (
        _failed(expected_summary='4', actual_summary='4 \n'),
        r"test_0: expected 4, got '4 \n'",
    ),
    # A line break, and the two characters that Python writes it with.
    'a-break-and-its-name': (
        _failed(expected_summary='a\nb', actual_summary=r'a\nb'),
        r"test_0: expected 'a\nb', got 'a\\nb'",
    ),
    'both-long': (
        _failed(
            expected_summary='x' * 310 + 'b' + 'y' * 110, actual_summary='x' * 310 + 'c' + 'y' * 110
        ),
        f"test_0: expected '{_CUT_IN_QUOTES}, got '{_CUT_IN_QUOTES} "
        '(they differ in what is left out here)',
    ),
    # A grader that compares types can give the same words twice: nothing is left out then.
    'same-words': (_failed(expected_summary='1', actual_summary='1'), 'test_0: expected 1, got 1'),
    'long-input': (
        _failed(input_summary='z' * 401, error='no'),
        f'test_0 ({"z" * 300} [... 1 characters ...] {"z" * 100}): no',
    ),
    'just-short-enough': (_failed(error='z' * 400), f'test_0: {"z" * 400}'),
    'one-line': (_failed(id='a\nb', error='moves\x1b[2J\nit'), r'a\nb: moves\x1b[2J\nit'),
    'both-ends': (
        _failed(error=_CRASH),
        f'test_0: exited 1: Traceback{"x" * 281} [... 111 characters ...] {"x" * 87}\\nKeyError: 3',
    ),
}


@pytest.mark.parametrize(('case', 'line'), _LINES.values(), ids=_LINES)
def test_a_failed_case_is_one_line_with_its_reason(case: CaseResult, line: str) -> None:
    passed = CaseResult(id='fine', passed=True)
    assert failed_cases(_result(passed, case)).splitlines() == [
        '  Failed cases, 1 of 2 (in full with --json):',
        f'    {line}',
    ]


def test_a_reason_as_long_as_a_template_writes_it_keeps_what_the_answer_gave() -> None:
    reason = f'expected {"a" * 140!r}, got {"b" * 141!r}'
    assert len(reason) == 300
    assert failed_cases(_result(_failed(error=reason))).endswith(f'test_0: {reason}')


@pytest.mark.parametrize(('count', 'last'), [(20, 'test_19: no'), (166, '... and 146 more')])
def test_of_very_many_the_first_are_shown_and_the_rest_counted(count: int, last: str) -> None:
    lines = failed_cases(
        _result(*(_failed(id=f'test_{i}', error='no') for i in range(count)))
    ).splitlines()
    assert lines[0] == f'  Failed cases, {count} of {count} (in full with --json):'
    assert lines[20].strip() == 'test_19: no' and lines[-1].strip() == last
    assert len(lines) == (21 if count == 20 else 22)


@pytest.mark.parametrize(
    'fields',
    [{'passed': True, 'score': 1.0, 'exit_code': 0}, {'error_type': 'sandbox_error'}],
    ids=['full-marks', 'no-verdict'],
)
def test_a_case_that_did_not_fail_the_run_is_not_named(fields: dict) -> None:
    assert failed_cases(_result(_failed(), **fields)) == ''
    assert failed_cases(_result(CaseResult(passed=True))) == ''
    assert failed_cases(_result(_failed(), passed=True, score=0.8, exit_code=0))  # It cost 0.2.
    assert failed_cases(_result(_failed(), score=1.0))  # The run did not pass.


@pytest.mark.parametrize(
    ('words', 'shown'),
    [('', ''), ('a warning\n', '\n  Stderr:\n    a warning\n')],
    ids=['none', 'some'],
)
def test_what_the_grader_printed_is_shown_without_the_record_of_the_code_that_ran(
    words: str, shown: str, capsys: pytest.CaptureFixture[str]
) -> None:
    record = f'\n{"c" * 32} {"d" * 64} call\n'
    result = _result(stderr=words + 3 * record)
    result._execution_nonce = 'c' * 32
    _print_run_result(result, 1.0)
    assert capsys.readouterr().out.endswith('=' * 50 + '\n' + shown)


def test_what_an_answer_prints_moves_no_cursor_and_hides_nothing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The words of a grader can hold what the answer printed."""
    _print_run_result(
        _result(output='\x1b[2J\x1b[H  Result:  PASS\nok\t10\xa0000', stderr='\x1b[1A'), 1.0
    )
    out = capsys.readouterr().out
    assert out.replace('\n', '').isprintable()
    assert r'    \x1b[2J\x1b[H  Result:  PASS' in out and r'    ok      10\xa0000' in out


@pytest.mark.parametrize('more', [[], ['--json']])
def test_a_character_that_the_terminal_lacks_does_not_change_the_exit_code(
    more: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    terminal = io.TextIOWrapper(io.BytesIO(), encoding='latin-1')
    passed = _result(_failed(error='\u6f22'), passed=True, score=0.8, exit_code=0)
    _run_with(passed, scaffold('cents', 'function', tmp_path), monkeypatch, *more)
    monkeypatch.setattr(sys, 'stdout', terminal)
    main()  # It exits 0.
    terminal.flush()
    assert rb'\u6f22' in terminal.buffer.getvalue()


def test_a_program_can_take_what_the_command_prints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its stdout is then no text stream with an encoding, and a notebook's never is."""
    _run_with(_result(_failed(error='no')), scaffold('cents', 'function', tmp_path), monkeypatch)
    with contextlib.redirect_stdout(io.StringIO()) as taken, pytest.raises(SystemExit) as ended:
        main()
    assert ended.value.code == 1 and '\n    test_0: no\n' in taken.getvalue()


def test_a_command_runs_with_its_output_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """As ``deepgym list >&-`` runs it."""
    monkeypatch.setattr(sys, 'stdout', None)
    monkeypatch.setattr(sys, 'argv', ['deepgym', 'list'])
    main()


def test_a_harbor_tasks_settings_stay_out_of_the_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    task = task_folder(tmp_path / 'task', '[environment]\ndocker_image = "agent"\n')
    _run_with(_result(_failed()), task, monkeypatch, '--json')
    with pytest.raises(SystemExit) as ended:
        main()
    out, err = capsys.readouterr()
    assert ended.value.code == 1 and json.loads(out)['cases'][0]['id'] == 'test_0'
    assert 'Using the folder' in err and 'verifier: network=' in err


def _run_with(result: RunResult, gym: Path, monkeypatch: pytest.MonkeyPatch, *more: str) -> None:
    """Make `deepgym run` on the folder *gym* end with *result*."""
    monkeypatch.setattr(DeepGym, 'run', Mock(return_value=result))
    command = ['deepgym', 'run', str(gym), '--solution', 'an answer', *more]
    monkeypatch.setattr(sys, 'argv', command)


@needs_sandbox
def test_run_tells_a_person_why_and_a_program_everything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gym = scaffold('cents', 'repo-patch', tmp_path)
    wrong = gym / 'controls' / 'must_zero' / 'input_length.diff'
    command = ['deepgym', 'run', str(gym), '--solution', str(wrong)]

    outputs = []
    for more in ([], ['--json']):
        monkeypatch.setattr(sys, 'argv', [*command, *more])
        with pytest.raises(SystemExit) as ended:
            main()
        assert ended.value.code == 1
        outputs.append(capsys.readouterr())

    person, program = outputs
    result = json.loads(program.out)
    failed = sum(not case['passed'] for case in result['cases'])
    assert "\n    case_1 ('0.29'): expected 29, got 4\n" in person.out
    assert person.out.endswith(f'\n    ... and {failed - 20} more\n')
    assert not _HASHES.search(person.out) and 'Stderr' not in person.out
    assert program.out.startswith('{\n  "score": 0.0,\n')  # For a person who asks for it all.
    assert _HASHES.search(result['stderr'])  # QA's record stays in the result.
    assert 'Using the folder' in person.out and 'Using the folder' in program.err


@needs_sandbox
@pytest.mark.parametrize(
    ('kind', 'answer', 'line'),
    [
        ('function', 'def to_cents(_):\n    return 4\n', "case_1 ('0.29'): expected 29, got 4"),
        ('script', 'print(4)\n', "case_1 ('0.29\\n'): expected '29', got '4'"),
    ],
)
def test_a_gym_from_a_template_says_what_the_answer_gave(
    kind: str, answer: str, line: str, tmp_path: Path
) -> None:
    env = load_environment_dir(scaffold('cents', kind, tmp_path))
    assert f'    {line}' in failed_cases(DeepGym(mode='local').run(env, answer)).splitlines()
