"""An approval is shared with people who buy or review a gym, so no text in it names a folder of the
computer QA ran on. The report saved here does: whoever reads that one needs the paths."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.factory.approval import (
    APPROVAL_FILE,
    Approval,
    approval_check,
    approve,
    content_hashes,
)
from deepgym.factory.scaffold import scaffold
from deepgym.qa import QACheck, QAReport
from deepgym.qa.local_paths import without_local_paths
from tests.test_qa_without_mutants import _approve

PATHS = [
    ('File "/Users/jane/My Gyms/x.py", line 3', 'File "...", line 3'),
    ('/home/jane/x.py:12: in f', '...:12: in f'),
    ('kept in /data/jane', 'kept in ...'),
    ('open file:///Users/jane/x.html', 'open ...'),
    ('sqlite:////Users/jane/x.db', '...'),
    (r'C:\Users\jane\x.py: gone', '...: gone'),
    (r"'C:\\Users\\Jane Doe\\x.py'", "'...'"),
    ('C:/Users/jane/x.py', '...'),
    (r'\\server\share\x.py', '...'),
    (r"'\\\\server\\share\\x.py'", "'...'"),
    ('~jane/x.py and ~/x.py', '... and ...'),
    ('gcc -I/Users/jane/include -c a.c', 'gcc -I... -c a.c'),
    ('PATH=/usr/bin:/Users/jane/bin', 'PATH=/usr/bin:...'),
    ('../../../private/var/folders/xy/T/x.py F', '... F'),
    ('\x1b[31m/Users/jane/x.py\x1b[0m', '\x1b[31m...\x1b[0m'),
    (r'/Users/jane/My\ Gyms/x.py: no', '...: no'),
    (r'"\/Users\/jane\/x"', '"..."'),
    ('cannot open ~/rates.json, nor /home/jane/rates.json: gone', 'cannot open ..., nor ...: gone'),
    ('"/Users/jane/it\'s/x y"', '"..."'),
    ('http://localhost:8000/open?file=/home/jane/x', 'http://localhost:8000/open?file=...'),
    # As repr and JSON write a line's end and a colour. What comes after them is no part of a path.
    (repr('ok\n/home/jane/x.py .. [100%]\nrepo/y.py'), repr('ok\n... .. [100%]\nrepo/y.py')),
    (repr('/home/jane/x.py\nrepo/y.py failed'), repr('...\nrepo/y.py failed')),
    (repr('a\t/home/jane/x'), repr('a\t...')),
    (repr('\x1b[31m/home/jane/x\x1b[0m'), repr('\x1b[31m...\x1b[0m')),
    (json.dumps('\x1b[K/home/jane/x'), json.dumps('\x1b[K...')),
    ("Command '['cc', '-I/home/jane/x', 'a.c']'", "Command '['cc', '-I...', 'a.c']'"),
]
NO_PATHS = """\
verifier.py:12: AssertionError
must_zero/float_sum.py scored 0, with an error in 1 of 3 cases, first 'case_2' (raised ValueError)
repo/x.py, ./x/y.py, ../repo/x.py, src/Users/View.cs and app/home/views.py
more_itertools/more.py, line 1366: `>=` for `>`, the same for every length
https://example.org/a/b, http://localhost:8000/Users/jane and https://example.org/~jane/x
s3://bucket/x/y, git@example.org:org/repo/x and //cdn.example.org/x/y
6/6 cases, ~5/6 of them, 1/2, and/or, n/a, x+/-1, a / b / c, on 2026/12/26
no / for 'str' and 'int', no //: for 'str'
/app/output.txt is missing, /tests/test_outputs.py::test_x PASSED
/repo/x.py, /code/x.py, /usr/src/app/x.js and /output/x.json
#!/usr/bin/env python3, 2>/dev/null
GET /api/v1/items 200, /v1/refunds, POST /orders/7/refund 500, in /tmp, /health
C:\\deepgym\\out.xlsx and 'C:\\\\deepgym\\\\out.xlsx'
GET /api/builds/{id}/files/{path}, repo/**/unit/x.py
<h1>Server Error</h1></html>, text/html; charset=utf-8
pattern \\\\bword\\\\b, \\d+/\\d+
""".splitlines()


@pytest.mark.parametrize(('text', 'clean'), PATHS)
def test_a_path_of_a_computer_goes(text: str, clean: str) -> None:
    assert without_local_paths(text) == clean


@pytest.mark.parametrize('text', NO_PATHS)
def test_files_of_the_gym_addresses_and_fractions_stay(text: str) -> None:
    assert without_local_paths(text) == text


def test_the_folders_of_this_run_go_wherever_they_lie() -> None:
    # The longest goes first, whatever the order: after the other one ` b/x.py` would be left.
    folders = [
        Path('/'),
        Path('/srv'),
        Path('/workspace/acme gyms'),
        Path('/workspace/acme gyms/a b'),
    ]
    text = '/workspace/acme gyms/a b/x.py:3 and /workspace/acme gyms/y, not /workspace/out.txt'
    assert without_local_paths(text, folders) == '...:3 and ..., not /workspace/out.txt'


@pytest.mark.parametrize('before', ['', 'file://', 'sqlite:///', 'git+file://', 'x', '--at='])
def test_a_folder_beside_the_gym_goes_too(before: str) -> None:
    gym = Path('/data/Jane Doe/My Gyms/Acme Corp (copy), Köln/rates')
    for folder in (gym, gym.parent, gym.parent / 'other', gym.parents[2]):
        text = f'{before}{folder}/x.html:3 like repo/x.py'
        assert re.fullmatch(r'\S*\.\.\.:3 like repo/x\.py', without_local_paths(text, [gym])), text
    assert without_local_paths('repo/data/x.py in /tmp', [gym]) == 'repo/data/x.py in /tmp'


@pytest.mark.parametrize(
    ('text', 'clean'),
    [
        ('//Users/jane doe/x', '...'),
        ('vscode://file/Users/jane doe/x.py:3', 'vscode://file...:3'),
        ('open?file=%2FUsers%2Fjane%20doe%2Fx', 'open?file=...'),
        ('a Users/jane doe/x.py', 'a ...'),  # as tar lists it
        (r'\/Users\/jane doe\/x', '...'),
        (r'/Users/jane\ doe/x', '...'),
        ('-isystem/Users/jane doe/x', '-isystem...'),
        ('"/Users/jane doe/a b.py"', '"..."'),
        ('in /Users/jane doe, and /Users/jane doe.', 'in ..., and ...'),
        ('/Users/jane does/x', '... does/x'),  # another folder: its name ends at the blank
    ],
)
def test_a_known_folder_goes_in_every_spelling(text: str, clean: str) -> None:
    assert without_local_paths(text, [Path('/Users/jane doe')]) == clean


GRADES_BY_FILE = """
_result = result
def result(*args):
    grade = _result(*args)
    said = f'ran\\n{__file__}:9'
    return {**grade, 'details': f'{grade["details"]}, by {__file__}:9 like repo/x.py: {said!r}'}
"""


def test_a_graders_own_path_reaches_the_saved_report_but_not_the_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym = scaffold('env', 'function', tmp_path)
    with (gym / 'verifier.py').open('a', encoding='utf-8') as verifier:
        verifier.write(GRADES_BY_FILE)

    _approve(gym, monkeypatch)

    (saved,) = (gym.parent / 'reports').glob('*.json')
    here, shared = (
        {check['name']: check['details'] for check in report['checks']}
        for report in (
            json.loads(saved.read_text(encoding='utf-8')),
            json.loads((gym / APPROVAL_FILE).read_text(encoding='utf-8'))['report'],
        )
    )
    for name in ('reference_passes', 'empty_fails', 'stub_fails'):
        assert '/verifier.py:9 like repo/x.py' in here[name]
        assert r", by ...:9 like repo/x.py: 'ran\n...:9'" in shared[name]
    assert here.keys() == shared.keys() and approval_check(gym).status == 'pass'


def _approved(gym: Path, said: str) -> str:
    """*said* in the details of a check, as the approval of *gym* has it."""
    names = ('reference_passes', 'deterministic')
    checks = [QACheck(name=name, status='pass', details=said) for name in names]
    path = approve(gym, QAReport.from_run('env', checks), 'Jane', content_hashes(gym), [])
    approval = Approval.model_validate_json(path.read_text(encoding='utf-8'))
    return approval.report.checks[0].details


def test_the_home_folder_and_the_one_qa_was_started_in_are_known(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym = scaffold('env', 'function', tmp_path)
    home, work = tmp_path / 'jane doe', tmp_path / 'acme work'
    work.mkdir()
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.chdir(work)
    # Without quotes the blank would end a path that is not known.
    assert _approved(gym, f'{home}/x.py:3 and {work}/y.py:4') == '...:3 and ...:4'


def test_an_approval_needs_neither_of_the_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym = scaffold('env', 'function', tmp_path)
    gone = tmp_path / 'gone'
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()

    def no_home() -> Path:
        raise RuntimeError('Could not determine home directory.')

    monkeypatch.setattr(Path, 'home', no_home)
    assert _approved(gym, f'by {gym}/x.py:3') == 'by ...:3'


def test_every_text_of_an_approval_is_looked_at_and_an_older_one_stays_valid(
    tmp_path: Path,
) -> None:
    gym = scaffold('env', 'function', tmp_path / 'my gyms')
    said = f'score 1.00 (1/1 cases\nin {gym}/x.py, /Users/jane/y.py and repo/z.py)'
    names = ('reference_passes', 'deterministic', 'stub_fails')
    checks = [QACheck(name=name, status='pass', details=said) for name in names]
    checks.append(QACheck(name='difficulty', status='pass', details='', reason=said))

    path = approve(gym, QAReport.from_run('env', checks), 'Jane', content_hashes(gym), [said])

    text = path.read_text(encoding='utf-8')
    approval = Approval.model_validate_json(text)
    clean = 'score 1.00 (1/1 cases\nin ..., ... and repo/z.py)'
    assert [check.details for check in approval.report.checks] == [clean, clean, clean, '']
    assert (approval.report.checks[3].reason, approval.lint.warnings) == (clean, [clean])
    path.chmod(0o644)
    path.write_text(text.replace('in ...,', f'in {gym}/x.py,'), encoding='utf-8')
    assert str(gym) in path.read_text(encoding='utf-8') and approval_check(gym).status == 'pass'


HOSTILE = """
from pathlib import Path
from deepgym.qa.local_paths import without_local_paths
many = 10**5
for unit in (
    '/', '/a', '/a/', "'/a/", '"/a/b', '`/a/ ', '../', '~', '~a', '~a/', 'C:', 'C:\\\\',
    '\\\\', '\\\\aa', 'a:', 'a:///', 'file:', 'file:/', '-I', ' -I/', '\x1b[', '\x1b[1m',
    '\x1b[1m/a/', '/*', '/**/a', '\\/', '\\/a', '/a\\ ', "'", 'a' * 30, '/home/user',
    '/opt/deepgym-', '/usr/local/lib', '\\\\n/a/', '\\\\x1b[1m', '%2F', '%2Fhome',
    '/home/a b', 'home/a ',
):
    for before, after in (('', ''), ("'/a/", ''), ('/a', '/'), ('\\\\\\\\\\\\\\\\', '!')):
        text = before + unit * (many // len(unit)) + after
        without_local_paths(text, [Path('/home/a b'), Path('/a b/c')])
print('read')
"""


def test_a_hostile_text_is_read_at_once() -> None:
    command = [sys.executable, '-c', HOSTILE]
    run = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert run.stdout == 'read\n', run.stderr
