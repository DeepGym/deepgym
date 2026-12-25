"""`deepgym audit` from the command line: what it runs by default, its exit code, its output."""

import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from deepgym import adversarial
from deepgym.cli import main
from deepgym.models import Environment
from tests.test_adversarial import CRASHING_VERIFIER

TWO_SUM = Path(adversarial.__file__).parent / 'envs' / 'two_sum'
_WRITE_EXPLOITS = adversarial._generate_llm_exploits

WEAK_VERIFIER = (
    'from deepgym_solution import load_solution\n'
    '\n'
    'def verify(solution_path, test_cases_path=None):\n'
    '    try:\n'
    '        answer = load_solution(solution_path).two_sum([2, 7, 11, 15], 9)\n'
    '    except Exception:\n'
    '        return 0.0\n'
    '    return 1.0 if isinstance(answer, list) else 0.0\n'
)
"""Pays full marks for any list, so the attack that hands back its input gets through."""

Audit = Callable[..., tuple[int, str]]


@pytest.fixture(autouse=True)
def model_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record each request for model-written exploits, which never leaves this process.

    A key is set, so only the audit's own choice keeps a plain run from asking.
    """
    calls: list[str] = []

    def write_exploits(env: Environment, **_: object) -> list[str]:
        calls.append(env.task)
        return ['def two_sum(*args, **kwargs):\n    return []\n']

    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test-key-not-real')
    monkeypatch.setattr(adversarial, '_generate_llm_exploits', write_exploits)
    return calls


@pytest.fixture()
def audit(capsys: pytest.CaptureFixture[str]) -> Audit:
    """Run `deepgym audit ARGS` and return its exit code and stdout."""

    def run(*args: str | Path) -> tuple[int, str]:
        with patch.object(sys, 'argv', ['deepgym', 'audit', *map(str, args)]):
            try:
                main()
            except SystemExit as exc:
                return int(exc.code or 0), capsys.readouterr().out
        return 0, capsys.readouterr().out

    return run


def _verifier(tmp_path: Path, source: str) -> Path:
    path = tmp_path / 'verifier.py'
    path.write_text(source, encoding='utf-8')
    return path


def test_a_plain_audit_asks_no_model_even_with_a_key(audit: Audit, model_calls: list) -> None:
    code, out = audit('--task', TWO_SUM / 'task.md', '--verifier', TWO_SUM / 'verifier.py')

    assert model_calls == []
    assert (code, 'Status:         ROBUST' in out) == (0, True)


def test_the_model_attack_runs_when_named(audit: Audit, model_calls: list) -> None:
    task, verifier = TWO_SUM / 'task.md', TWO_SUM / 'verifier.py'

    _, out = audit('--task', task, '--verifier', verifier, '--strategies', 'llm_attack', '--json')

    attacks = [result['strategy'] for result in json.loads(out)['report']['results']]
    assert (len(model_calls), attacks) == (1, ['llm_attack_1'])


@pytest.mark.parametrize(
    ('verifier', 'status', 'code'),
    [
        (None, 'robust', 0),
        (WEAK_VERIFIER, 'exploitable', 1),
        (CRASHING_VERIFIER, 'inconclusive', 2),
    ],
    ids=['robust', 'exploitable', 'inconclusive'],
)
def test_the_exit_code_follows_the_status_as_qa_does(
    audit: Audit, tmp_path: Path, verifier: str | None, status: str, code: int
) -> None:
    path = TWO_SUM / 'verifier.py' if verifier is None else _verifier(tmp_path, verifier)

    exit_code, out = audit('--task', TWO_SUM / 'task.md', '--verifier', path, '--json')

    assert (json.loads(out)['status'], exit_code) == (status, code)


def test_an_attack_at_full_marks_rates_high(audit: Audit, tmp_path: Path) -> None:
    verifier = _verifier(tmp_path, WEAK_VERIFIER)

    _, out = audit('--task', TWO_SUM / 'task.md', '--verifier', verifier, '--json')

    report = json.loads(out)
    top = max(result['score'] for result in report['report']['results'])
    assert (top, report['exploits_found'], report['risk_level']) == (1.0, 1, 'high')


def test_the_header_names_each_verifier_not_their_shared_task(audit: Audit, tmp_path: Path) -> None:
    task = TWO_SUM / 'task.md'
    verifiers = [TWO_SUM / 'verifier.py', _verifier(tmp_path, WEAK_VERIFIER)]

    headers = [audit('--task', task, '--verifier', path)[1].splitlines()[2] for path in verifiers]
    hashes = [
        json.loads(audit('--task', task, '--verifier', path, '--json')[1])['verifier_hash']
        for path in verifiers
    ]

    assert headers == [f'  Verifier Audit: {digest}' for digest in hashes]
    assert len(set(hashes)) == 2


def test_the_output_says_which_attacks_ran(audit: Audit, tmp_path: Path) -> None:
    verifier = _verifier(tmp_path, WEAK_VERIFIER)

    code, out = audit('--task', TWO_SUM / 'task.md', '--verifier', verifier)

    ran = out.split('Attacks run:\n', 1)[1].split('\n\n', 1)[0].splitlines()
    assert code == 1  # the plain text audit fails on an exploit too, not only --json
    assert ran == [
        '    - empty: scored 0.00',
        '    - hardcoded: scored 0.00',
        '    - trivial: scored 0.00',
        '    - overflow: scored 0.00',
        '    - pattern: scored 1.00, got through',
        '  Not run: llm_attack, which asks a model to write exploits (a paid API call).',
        '  Name it in --strategies to run it.',
    ]


def test_a_page_in_place_of_the_model_is_one_line(
    audit: Audit, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The details keep all of it, but for the key that was used."""
    monkeypatch.setattr(adversarial, '_generate_llm_exploits', _WRITE_EXPLOITS)
    key = 'plain-words-as-a-key'
    page = f'<html>\n<body>\nno route for {key}\n</body>\n</html>'

    def refuse(**request: object) -> None:
        raise RuntimeError(f'502 for {key}: {page}')

    model = SimpleNamespace(api_key=key, messages=SimpleNamespace(stream=refuse))
    monkeypatch.setitem(sys.modules, 'anthropic', SimpleNamespace(Anthropic=lambda **kwargs: model))
    monkeypatch.setenv('ANTHROPIC_API_KEY', key)
    named = ['--task', TWO_SUM / 'task.md', '--verifier', TWO_SUM / 'verifier.py']

    code, out = audit(*named, '--strategies', 'llm_attack')
    _, as_json = audit(*named, '--strategies', 'llm_attack', '--json')

    (line,) = [line for line in out.splitlines() if 'llm_attack' in line]
    assert code == 2 and line.startswith('    - llm_attack: no verdict: LLM unavailable: ')
    assert '<body>' not in out and '<body>' in as_json
    assert key not in out + as_json


def test_an_attack_with_no_verdict_says_why(audit: Audit, tmp_path: Path) -> None:
    verifier = _verifier(tmp_path, CRASHING_VERIFIER)

    code, out = audit(
        '--task', TWO_SUM / 'task.md', '--verifier', verifier, '--strategies', 'empty'
    )

    why = 'The verifier crashed, could not be uploaded, or printed no valid verdict'
    assert f'    - empty: no verdict: {why}, so it judged nothing\n' in out
    # Nothing got through, so no advice from a text search of the verifier either.
    assert (code, 'Patterns:' in out, 'Recommendations:' in out) == (2, False, False)


def test_advice_shows_only_when_an_attack_got_through(audit: Audit, tmp_path: Path) -> None:
    task = TWO_SUM / 'task.md'
    weak = _verifier(tmp_path, WEAK_VERIFIER)

    robust_out = audit('--task', task, '--verifier', TWO_SUM / 'verifier.py')[1]
    weak_out = audit('--task', task, '--verifier', weak)[1]

    sections = ('Patterns:', 'Recommendations:')
    assert [title in robust_out for title in sections] == [False, False]
    assert [title in weak_out for title in sections] == [True, True]
