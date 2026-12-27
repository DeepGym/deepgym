"""An approval from a deepgym that did not read a patch whole holds no longer, if the gym has such a
patch: up to 0.8.19 the lines behind a wrong count or a blank line were left out without a word."""

import json
from pathlib import Path

import pytest

from deepgym.factory import approval
from deepgym.factory.approval import approval_check, approve, content_hashes, read_approval
from deepgym.factory.scaffold import scaffold
from deepgym.qa.report import QACheck, QAReport
from deepgym.solution_runtime import apply_patch
from tests.test_factory import _cli

_HEAD = '--- a/amounts.py\n+++ b/amounts.py\n'
_FILE = ''.join(f'line {n}\n' for n in range(1, 14)) + '\nline 15\n'


def _hunk(line: int, count: int = 3) -> str:
    """A hunk of three lines that changes *line*; its header counts *count*."""
    return (
        f'@@ -{line - 1},{count} +{line - 1},{count} @@\n'
        f' line {line - 1}\n-line {line}\n+line {line} fixed\n line {line + 1}\n'
    )


_RIGHT = _HEAD + _hunk(3) + _hunk(12)
_FEW = _HEAD + _hunk(3, 2) + _hunk(12)
_LAST = _HEAD + _hunk(3) + _hunk(12, 2)
_MANY = _HEAD + _hunk(3, 4) + _hunk(12)
_BLANK = _HEAD + _hunk(3) + '\n' + _hunk(12)
_BLANK_FIRST = _HEAD + '\n' + _hunk(12)
_NO_SIGN = _HEAD + _hunk(3, 2) + 'line 5\n+new\n'
_NO_FILE = _HEAD + _hunk(3) + 'and\n' + _hunk(12)
_IN_DOUBT = _HEAD + _hunk(12, 9) + '\n+ item\n'
_NO_MATCH = _HEAD + _hunk(3, 2) + '-line 9\n'
_NO_FIT = _BLANK.replace('-line 12', '-line 0')
_PAST_END = _HEAD + _hunk(3) + '\n@@ -40,0 +40 @@\n+new\n'
_OUT_OF_ORDER = _HEAD + _hunk(12) + '\n@@ -2,0 +2 @@\n+new\n'
_NO_NUMBERS = _HEAD + _hunk(3) + '\n@@ ... @@\n-line 12\n'


def _approved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    made_with: str = '0.8.19',
    own_reader: bool = False,
    helper: str = '',
    **patches: str,
) -> Path:
    """A repo-patch gym that deepgym *made_with* approved, with these *patches*: its reference, or
    controls by their kind. With its *own_reader*, its verifier does not call apply_patch. A
    *helper* is the source of one more support file."""
    gym = scaffold('gym', 'repo-patch', tmp_path)
    if own_reader:
        source = (gym / 'verifier.py').read_text(encoding='utf-8')
        (gym / 'verifier.py').write_text(source.replace('apply_patch', 'recount'), encoding='utf-8')
    if helper:
        metadata = json.loads((gym / 'metadata.json').read_text(encoding='utf-8'))
        metadata['support_files'].append('helper.py')
        (gym / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
        (gym / 'helper.py').write_text(helper, encoding='utf-8')
    (gym / 'repo' / 'amounts.py').write_text(_FILE, encoding='utf-8')
    for old in gym.glob('controls/*/*.diff'):
        old.unlink()
    for kind, patch in {'reference': _RIGHT, **patches}.items():
        path = gym / 'controls' / kind / 'mine.diff'
        path = gym / 'reference_solution.diff' if kind == 'reference' else path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(patch, encoding='utf-8')
    checks = [
        QACheck(name=name, status='pass', details='')
        for name in ('reference_passes', 'deterministic')
    ]
    monkeypatch.setattr(approval, '__version__', made_with)
    approve(gym, QAReport.from_run('gym', checks), 'Jane Doe', content_hashes(gym), [])
    monkeypatch.undo()
    return gym


@pytest.mark.parametrize(
    ('patch', 'said'),
    [
        (_FEW, 'hunk 1 (@@ -2,2 +2,2 @@) has 3 old and 3 new lines, but its header counts 2 and 2'),
        (_LAST, 'hunk 2 (@@ -11,2 +11,2 @@) has 3 old and 3 new lines, but its header counts 2 '),
        (_MANY, 'hunk 1 (@@ -2,4 +2,4 @@) has 3 old and 3 new lines, but its header counts 4 '),
        (_BLANK, "the hunk '@@ -11,3 +11,3 @@' is behind a blank line"),
        (_BLANK_FIRST, "the hunk '@@ -11,3 +11,3 @@' is behind a blank line"),
    ],
    ids=['too few', 'too few at the end', 'too many', 'blank line', 'blank line at the top'],
)
@pytest.mark.parametrize('kind', ['reference', 'must_pass', 'must_fail', 'must_zero'])
def test_an_approval_of_a_patch_not_read_whole_holds_no_longer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, patch: str, said: str
) -> None:
    gym = _approved(tmp_path, monkeypatch, **{kind: patch})

    check = approval_check(gym)

    name = 'reference_solution.diff' if kind == 'reference' else f'controls/{kind}/mine.diff'
    assert check.status == 'fail'
    assert (
        f'deepgym 0.8.19, which made the QA report, did not read all of {name} (' in check.details
    )
    assert said in check.details
    assert f'; delete approval.json, then run deepgym qa {gym} --approve --by NAME' in check.details
    assert read_approval(gym)[0] == check


@pytest.mark.parametrize(
    ('patch', 'said'),
    [
        (_NO_SIGN, "'line 5' has no space, + or - in front"),
        (_NO_FILE, 'follows neither a file header nor another hunk'),
        (_IN_DOUBT, "'+ item' can be one of its lines or text"),
        (_NO_MATCH, 'has 4 old and 3 new lines, but its header counts 2 and 2'),
        (_NO_FIT, 'hunk does not match line 12'),
        (_PAST_END, 'hunk starts at line 40, past the end of the file'),
        (_OUT_OF_ORDER, 'hunks overlap or are out of order'),
        (_NO_NUMBERS, "malformed hunk header '@@ ... @@'"),
    ],
    ids=[
        'no sign',
        'no file header',
        'in doubt',
        'no match',
        'no fit',
        'past the end',
        'out of order',
        'no numbers',
    ],
)
def test_a_patch_that_is_refused_now_counts_unless_it_is_a_must_fail_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patch: str, said: str
) -> None:
    """QA passes with a refused must_fail answer, and with no other that is refused."""
    with pytest.raises(ValueError) as refused:
        apply_patch(patch, {'amounts.py': _FILE})
    assert said in str(refused.value)
    for kind in ('reference', 'must_pass', 'must_fail', 'must_zero'):
        gym = _approved(tmp_path / kind, monkeypatch, **{kind: patch})
        assert (approval_check(gym).status == 'pass') == (kind == 'must_fail'), kind


@pytest.mark.parametrize('version', ['0.8.20', '0.8.20rc1', '0.9.0', '1.0'])
def test_an_approval_since_0_8_20_holds_whatever_the_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    gym = _approved(tmp_path, monkeypatch, made_with=version, reference=_FEW, must_zero=_BLANK)

    assert approval_check(gym).status == 'pass'


def test_an_older_approval_holds_where_every_patch_counts_right(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = 'A note.\n\n```diff\n' + _RIGHT + '```\n'
    gym = _approved(tmp_path, monkeypatch, must_zero=_HEAD + _hunk(12), must_fail=text)
    assert approval_check(gym).status == 'pass'

    # What the versions before refused as well.
    made = '--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+x = 1\n'
    renamed = 'rename from amounts.py\nrename to sums.py\n' + _RIGHT
    moved = _RIGHT.replace('+++ b/amounts.py', '+++ b/sums.py')
    elsewhere = _RIGHT.replace('amounts.py', 'sums.py')
    empty = _HEAD + 'and nothing more\n'
    for number, patch in enumerate((made, renamed, moved, elsewhere, empty, 'no patch at all\n')):
        own = _approved(tmp_path / str(number), monkeypatch, reference=patch, must_zero=patch)
        assert approval_check(own).status == 'pass', patch

    # A folder that holds no controls, and a verifier with a reader of its own.
    assert approval_check(_approved(tmp_path / 'a', monkeypatch, drafts=_FEW)).status == 'pass'
    own = _approved(tmp_path / 'b', monkeypatch, own_reader=True, reference=_FEW)
    assert approval_check(own).status == 'pass'

    # A gym without patches has none to read, whatever lies among its controls.
    other = scaffold('other', 'function', tmp_path)
    (other / 'controls' / 'must_fail' / 'note.diff').write_text(_FEW, encoding='utf-8')
    monkeypatch.setattr(approval, '__version__', '0.8.19')
    checks = [
        QACheck(name=name, status='pass', details='')
        for name in ('reference_passes', 'deterministic')
    ]
    approve(other, QAReport.from_run('other', checks), 'Jane', content_hashes(other), [])
    assert approval_check(other).status == 'pass'


@pytest.mark.parametrize(
    ('helper', 'status'),
    [('from deepgym_solution import apply_patch\n', 'fail'), ('def recount(diff): ...\n', 'pass')],
)
def test_a_verifier_may_call_apply_patch_through_a_support_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, helper: str, status: str
) -> None:
    gym = _approved(tmp_path, monkeypatch, own_reader=True, helper=helper, reference=_FEW)
    assert approval_check(gym).status == status


def test_a_gym_that_does_not_load_is_left_to_the_other_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym = _approved(tmp_path, monkeypatch, reference=_FEW)
    record = json.loads((gym / 'approval.json').read_text(encoding='utf-8'))
    (gym / 'metadata.json').write_text('[]', encoding='utf-8')
    record['hashes'] = content_hashes(gym)
    (gym / 'approval.json').chmod(0o644)
    (gym / 'approval.json').write_text(json.dumps(record), encoding='utf-8')

    assert approval_check(gym).status == 'pass'


def test_check_names_every_such_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gym = _approved(tmp_path, monkeypatch, reference=_FEW, must_zero=_BLANK)

    assert _cli('check', str(gym)) == 1

    (line,) = (line for line in capsys.readouterr().out.splitlines() if ' approval ' in line)
    assert line.startswith('FAIL')
    assert 'reference_solution.diff (amounts.py: hunk 1 ' in line
    assert ' and of controls/must_zero/mine.diff (amounts.py: the hunk ' in line
