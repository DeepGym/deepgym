"""What each command exits with: 0 if all is well, 1 if a gym or an answer is bad, and 2 if nothing
was judged, also because the command was called wrongly."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import sys
from pathlib import Path

import pytest

from deepgym.cli import main
from deepgym.factory.scaffold import scaffold
from deepgym.registry import register_benchmark
from tests.harbor_grade_support import (  # noqa: F401
    E2B,
    FIX,
    GRADER_SETUP,
    STALE,
    e2b_fixture,
    grade_command,
    stub_registry,
)
from tests.test_harbor import HELLO
from tests.test_harbor_plain_numbers import READ_REWARD

NO_GYM = 'is no gym: it has no task.md, nor the task.toml of a Harbor task. It holds '
NEITHER = 'is neither a folder here nor a registered environment'
LEFT_OUT = 'MBPP_367 is left out of the import of MBPP: '

_NOT_AS_ROOT = pytest.mark.skipif(os.geteuid() == 0, reason='root reads any file')

CALLS = {
    2: {
        # A name, a folder or a file that is not there, or a folder without a gym.
        'check nosuch': NEITHER,
        'check ./nosuch': NEITHER,
        'check notes': f'/here/notes {NO_GYM}a.txt, b/, .a\n',
        'check gyms': f'/here/gyms {NO_GYM}a gym: gyms/one\n',
        'check built': f'/here/built {NO_GYM}a gym: built/envs/one\n',
        'check notes/b': 'nor the task.toml of a Harbor task. It is empty',
        'qa nosuch': NEITHER,
        'qa gym notes': NO_GYM,
        'qa gone --reruns 0': "Environment 'gone/one' not found",
        'check gone': "Environment 'gone/one' not found",
        'check emptied': 'nor the task.toml of a Harbor task. It is empty',
        'check bare/emptied': 'nor the task.toml of a Harbor task. It is empty',
        'check bare': '?     bare/emptied',
        'qa bare --reruns 0': 'bare/emptied',
        'run nosuch --solution right.py': "'nosuch' not found",
        'run notes --solution right.py': NO_GYM,
        'run gym --solution nosuch.py': 'there is no file nosuch.py',
        'register nosuch': 'nosuch is not a directory',
        'register notes': NO_GYM,
        'register --remove nosuch': 'nosuch',
        'settle nosuch a.diff --as wrong --by me --why so': NEITHER,
        'screen nosuch --model m --mode docker': "'nosuch' not found",
        'screen notes --model m --mode docker': f'/here/notes {NO_GYM}a.txt, b/, .a\n',
        'screen --suite nosuch --model m --mode docker': "No environments match suite 'nosuch'",
        'compare nosuch nosuch': 'nosuch',
        'eval --suite nosuch --solutions-dir answers --mode local': "match suite 'nosuch'",
        'eval --suite easy --solutions-dir nosuch': 'nosuch is not a directory',
        'eval --suite easy --solutions-dir notes': 'no .py or .jq files found in notes',
        'run-batch --task t --verifier v.py --solutions-dir nosuch': 'there is no file v.py',
        'run-batch --task t --verifier right.py --solutions-dir nosuch': 'is not a directory',
        'audit --task t --verifier right.py --strategies nosuch': 'nosuch',
        'freeze nosuch': 'nosuch is no folder',
        'freeze nosuch --check': 'nosuch is no folder',
        'harbor import notes': 'no Harbor tasks (task.toml folders) in notes',
        'harbor export nosuch ./nosuch notes --out out': 'Not exported: nosuch: ',
        'harbor grade notes --patch right.py': 'notes',
        'benchmark-audit --env-dir nosuch': 'nosuch is not a directory',
        'benchmark-audit --env-dir notes': 'no environments found under notes',
        'traces export --format jsonl --traces nosuch --out out': 'not found: nosuch',
        'traces scan --config nosuch --traces notes': 'nosuch',
        'dataset build --spec nosuch --traces notes --out out --name n --version 1': 'nosuch',
        'dataset verify nosuch': 'nosuch is no dataset: it has no manifest.json',
        'build nosuch --agent claude --mode local --unsafe-local-qa': 'Invalid source',
        # A problem that the import of its benchmark leaves out.
        'check mbpp/MBPP_367': LEFT_OUT,
        'qa mbpp/MBPP_367': LEFT_OUT,
        'run mbpp/367 --solution right.py': LEFT_OUT,
        'screen MBPP_367 --model m --mode docker': LEFT_OUT,
        'harbor export mbpp/MBPP_367 --out out': LEFT_OUT,
        # An option, or a value for one, that cannot be.
        'qa': 'name at least one environment',
        'qa gym --reruns -1': '--reruns must be >= 0',
        'qa gym --approve': '--approve needs --by NAME',
        'qa gym --model m': 'pass --allow-local-exec',
        'screen gym --model m --mode local': 'pass --allow-local-exec',
        'screen gym --model m --mode docker --attempts 0': 'attempts',
        'register': 'Name the gym folders to register',
        'harbor import tasks --limit 0': '--limit must be >= 1',
        'harbor export --out out': 'name the environments to export',
        'harbor grade tasks/hello --patch right.py --concurrency 0': '--concurrency must be >= 1',
        'harbor grade tasks/hello': 'give a --patch',
        'build . --agent nobody': 'nobody',
        # What is to be written is there already.
        'new gym --kind function': 'gym',
        'qa gym --reruns 1 --approve --by me': 'approvals are never overwritten',
        'freeze frozen': 'is there already',
        'harbor export gym --out exported': 'gym already exists; remove it to export again',
        # A folder that takes no file.
        'harbor export gym --out locked_out': 'Not exported: gym: [Errno 13] Permission denied',
        'harbor export gym --out locked_out/new': 'Not exported: gym: [Errno 13] Permission denied',
    },
    1: {
        # A gym that cannot be read is bad, also where that is no check but an error.
        'check no_json': 'metadata.json is not valid JSON',
        'check no_text': 'no_text/task.md is not UTF-8 text',
        'check unfinished': 'verifier.py is missing',
        'check locked': 'metadata.json cannot be read: ',
        'check locked_files': "cannot be read: [Errno 13] Permission denied: 'locked_files/task",
        'check no_answer': 'no_answer/reference_solution.py is not UTF-8 text',
        'qa no_json --reruns 0': 'metadata.json is not valid JSON',
        'qa no_answer --reruns 0': 'no_answer/reference_solution.py is not UTF-8 text',
        'qa no_folder --reruns 0': 'metadata.json',
        'qa folder_code --reruns 0': 'Is a directory',
        'check long_name': 'FAIL',
        'qa unfinished gone --reruns 0': "Environment 'gone/one' not found",
        'qa no_json --answers answers': 'metadata.json is not valid JSON',
        'qa linked --approve --by me': 'approval needs a self-contained folder without symlinks',
        'harbor import mixed': 'FAIL  bad',
        'harbor export unfinished gym nosuch --out exported': 'Not exported: unfinished: ',
        'harbor export locked_files --out out': 'Not exported: locked_files: ',
        'harbor export locked_approval --out out': 'Not exported: locked_approval: ',
        'dataset verify changed': 'validation errors for DatasetManifest',
        'freeze frozen --check': 'a.txt',
    },
    0: {
        'list': '',
        'harbor import tasks': 'ok    hello',
        'harbor export gym --out out': 'out/gym',
    },
}


@pytest.fixture()
def place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry_cache: Path) -> Path:
    """A folder with a gym, some that are broken, and much that is none."""
    here = tmp_path / 'here'
    here.mkdir()
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'qa'))
    monkeypatch.chdir(here)
    gym = scaffold('gym', 'function', here)
    broken = 'no_json no_text no_answer no_folder locked locked_files unfinished linked'
    broken += ' folder_code long_name emptied locked_approval'
    for name in (*broken.split(), 'gyms/one', 'built/envs/one'):
        shutil.copytree(gym, here / name)
    (here / 'no_json/metadata.json').write_text('{')
    (here / 'no_text/task.md').write_bytes(b'\xff')
    (here / 'no_answer/reference_solution.py').write_bytes(b'\xff')
    (here / 'no_folder/metadata.json').unlink()
    (here / 'no_folder/metadata.json').mkdir()
    (here / 'folder_code/verifier.py').unlink()
    (here / 'folder_code/verifier.py').mkdir()
    named = json.loads((gym / 'metadata.json').read_text()) | {'support_files': ['x' * 5000]}
    (here / 'long_name/metadata.json').write_text(json.dumps(named))
    (here / 'locked/metadata.json').chmod(0)
    (here / 'locked_approval/approval.json').touch(mode=0)
    for name in ('task.md', 'verifier.py'):
        (here / 'locked_files' / name).chmod(0)
    (here / 'unfinished/verifier.py').unlink()
    (here / 'linked/notes').symlink_to(here / 'right.py')
    (here / 'gym/approval.json').write_text('{}')
    register_benchmark('gone', [here / 'gyms/one', gym], {'type': 'coding'})
    for name in ('one', 'gym'):
        (registry_cache / 'gone' / name).unlink()
    register_benchmark('bare', [here / 'gyms/one', here / 'emptied'], {'type': 'coding'})
    shutil.rmtree(here / 'emptied')
    (here / 'emptied').mkdir()
    (here / 'locked_out').mkdir(mode=0o555)
    for name in ('notes/b', 'answers', 'frozen', 'exported/gym', 'changed'):
        (here / name).mkdir(parents=True)
    (here / 'right.py').write_text('x = 1\n')
    (here / 'answers/nosuch.py').write_text('x = 1\n')
    (here / 'notes/a.txt').write_text('')
    (here / 'notes/.a').write_text('')
    (here / 'frozen/a.txt').write_text('')
    (here / 'frozen/frozen.sha256').write_text(f'{"0" * 64}  a.txt\n')
    (here / 'changed/manifest.json').write_text(json.dumps({'name': 'x'}))
    for folder, names in {'tasks': ['hello'], 'mixed': ['good', 'bad']}.items():
        for name in names:
            shutil.copytree(HELLO, here / folder / name)
    (here / 'mixed/bad/task.toml').write_text('[')
    return here


@pytest.mark.parametrize(
    ('call', 'code', 'said'),
    [
        pytest.param(call, code, said, id=call, marks=_NOT_AS_ROOT if 'locked' in call else ())
        for code, calls in CALLS.items()
        for call, said in calls.items()
    ],
)
def test_a_call_ends_with_the_code_that_says_what_happened(
    place: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    call: str,
    code: int,
    said: str,
) -> None:
    monkeypatch.setattr(sys, 'argv', ['deepgym', *shlex.split(call)])
    ended = 0
    try:
        main()
    except SystemExit as exc:
        ended = exc.code or 0
    out, err = capsys.readouterr()
    assert ended == code and said in out + err, out + err


@pytest.mark.parametrize(
    ('answers', 'reference', 'broken', 'code'),
    [
        ([FIX], '', '', 0),
        ([FIX], '', 'grader', 2),
        ([FIX, STALE], '', '', 1),
        ([FIX, STALE], '', 'grader', 1),  # What is bad counts for more than what is unknown.
        ([FIX], '--reference a.diff', 'grader', 2),
        ([FIX], '--reference a.diff', 'reward', 1),
        ([STALE], '--reference a.diff', '', 1),
        ([FIX], '', 'clean-up', 2),
        ([FIX], '--reference a.diff', 'reward, clean-up', 1),
    ],
)
def test_harbor_grade_tells_a_bad_answer_from_one_without_a_verdict(
    e2b: E2B,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    answers: list[bytes],
    reference: str,
    broken: str,
    code: int,
) -> None:
    if 'grader' in broken:
        e2b.codes = {GRADER_SETUP: 7}
    if 'reward' in broken:
        e2b.answers = ((READ_REWARD, 'reward.txt\n0\n'),)
    if 'clean-up' in broken:
        e2b.act = lambda box, _: setattr(box, 'delete_result', False)
    assert grade_command(monkeypatch, tmp_path, *answers, options=reference) == code
