"""The rule that lets Claude Code's file tools read a local source names that source alone."""

import json
import sys
import unicodedata
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.cli import main
from deepgym.factory.builder_process import run_cli
from deepgym.factory.builder_sandbox import AgentRefusedError, check_source, sandbox_args
from tests import test_builder
from tests.test_builder import _install

source = test_builder.source  # The same fixture, bound here so pytest finds it by name.
pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.


@pytest.mark.parametrize(
    ('name', 'written'),
    [
        ('b[1]', r'b\[1\]'),
        ('b[!x]', r'b\[!x\]'),
        ('b*x', r'b\*x'),
        ('b{1,2}', 'b{1,2}'),
        ('b\\x', 'b' + '\\' * 4 + 'x'),
        ('b\\[1]', 'b' + '\\' * 5 + r'[1\]'),
    ],
)
def test_the_read_rule_names_a_local_source_with_a_pattern_character_alone(
    name: str, written: str, tmp_path: Path
) -> None:
    """Each rule is one the real Claude Code 2.1.346 matched to that source and to no decoy
    beside it, such as b1 for b[1]. Written as is, `b[1]` refused the source and allowed b1."""
    folder = tmp_path / name
    folder.mkdir()
    (folder / 'lib.py').write_text('')
    home = tmp_path / 'home'
    for source, rule in ((folder, f'{written}/**'), (folder / 'lib.py', f'{written}/lib.py')):
        claude = sandbox_args(
            'claude', str(source), 'docker', True, home, (), (), workspace=tmp_path
        )
        settings = json.loads(claude[claude.index('--settings') + 1])
        assert f'Read(/{tmp_path}/{rule})' in settings['permissions']['allow']


@pytest.mark.parametrize(('platform', 'form'), [('darwin', 'NFC'), ('linux', 'NFD')])
def test_the_read_rule_has_an_accent_as_claude_code_wants_it(
    platform: str, form: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """For a folder whose name has each accent apart, as Finder makes it. On macOS Claude Code
    2.1.358 matched the rule with composed letters alone, on Ubuntu 24.04 the name as it is."""
    monkeypatch.setattr('sys.platform', platform)
    folder = tmp_path / unicodedata.normalize('NFD', 'Résumé')
    folder.mkdir()
    home = tmp_path / 'home'
    claude = sandbox_args('claude', str(folder), 'docker', True, home, (), (), workspace=tmp_path)
    settings = json.loads(claude[claude.index('--settings') + 1])
    written = unicodedata.normalize(form, 'Résumé')
    assert f'Read(/{tmp_path}/{written}/**)' in settings['permissions']['allow']


@pytest.mark.parametrize('name', ['b (1) x', 'b) x', 'b),x'])
def test_the_read_rule_reaches_claude_code_whole(name: str, tmp_path: Path) -> None:
    """Claude Code 2.1.346 cut an --allowedTools value at a space or comma after a ): the rule
    for a folder `p (1) x` let the file tools read `p (1` beside it, not the source. In the
    settings each rule is one string, and the same rule named the source alone."""
    folder = tmp_path / name
    folder.mkdir()
    home = tmp_path / 'home'
    claude = sandbox_args('claude', str(folder), 'docker', True, home, (), (), workspace=tmp_path)
    settings = json.loads(claude[claude.index('--settings') + 1])
    assert f'Read(/{folder}/**)' in settings['permissions']['allow']
    assert '--allowedTools' not in claude
    assert not [arg for arg in claude if arg.startswith(('Read(', 'Edit(', 'Bash('))]


@pytest.mark.parametrize(
    ('folder', 'file', 'refusal'),
    [
        # Claude Code 2.1.346 read a ? in a Read rule as any character, and matched neither \?
        # nor [?] to the source.
        ('pass at k?', None, ('with ? in its path', 'so that its path has no ?')),
        # Its file tools could not read a path with a name that ends in a space, and the rule
        # for one let them read the same path without that space.
        ('pass at k ', None, ('ends in whitespace', 'so that no name in its path ends in')),
        ('pass at k', 'notes.md ', ('ends in whitespace', 'so that no name in its path ends in')),
        ('pass at k\t', 'task.md', ('ends in whitespace', 'so that no name in its path ends in')),
        # Claude Code trims U+FEFF like a space: the rule for a folder t.py and U+FEFF let the
        # file tools read a file t.py beside it, and a Read of a file f and U+FEFF read f.
        ('pass at k\ufeff', None, ('ends in whitespace or in U+FEFF', 'so that no name in')),
        # Its file tools asked before each read of a path with a name that ends in a dot, or with
        # \( or \) in it, even with a rule for that path.
        ('pass at k.', None, ('ends in a dot', 'so that no name in its path ends in a dot')),
        ('pass at k', 'notes.', ('ends in a dot', 'so that no name in its path ends in a dot')),
        ('pass \\(at k)', None, ('with \\( or \\) in its path', 'so that its path has no \\(')),
        ('pass (at k\\)', None, ('with \\( or \\)', 'so that its path has no \\( or \\)')),
        # A folder above the source counts too.
        ('pass at k.', 'task.md', ('ends in a dot', 'so that no name in its path ends in a dot')),
        ('pass at k\ufeff', 'task.md', ('ends in whitespace or in U+FEFF', 'so that no name in')),
    ],
)
def test_claude_code_is_refused_a_local_source_that_no_read_rule_names_alone(
    folder: str,
    file: str | None,
    refusal: tuple[str, str],
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    odd = source.rename(source.with_name(folder))
    if file is not None:
        odd /= file
        odd.write_text('# A file of the source.\n')
    _install('claude', odd, 'good', tmp_path, monkeypatch)  # Installed, and it would build.
    monkeypatch.setenv('PATH', str(tmp_path))
    launch = Mock(wraps=run_cli)
    monkeypatch.setattr('deepgym.factory.builder_steps.run_cli', launch)
    workspace = tmp_path / 'output'
    args = ['deepgym', 'build', str(odd), '--agent', 'claude', '--mode', 'local']
    monkeypatch.setattr(sys, 'argv', [*args, '--unsafe-local-qa', '--out', str(workspace)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    reason, advice = refusal
    err = capsys.readouterr().err
    assert reason in err and f'Move or rename the source {advice}' in err
    launch.assert_not_called()
    assert not workspace.exists()
    # Codex reads a source with no rule, and a rule for a URL names only its origin.
    check_source('codex', str(odd))
    check_source('claude', 'https://example.com/lib?ref=main')
    check_source('claude', 'https://en.wikipedia.org/wiki/Washington,_D.C.')


def test_the_refusal_of_a_name_that_ends_in_whitespace_says_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(AgentRefusedError) as refused:
        check_source('claude', str(tmp_path / 'pass at k\ufeff' / 'task.md'))
    assert str(refused.value) == (
        'Claude Code cannot author a gym from a local source with a name in its path that ends '
        'in whitespace or in U+FEFF, a character that does not show. Move or rename the source '
        'so that no name in its path ends in whitespace or U+FEFF, then build again.'
    )


@pytest.mark.parametrize('name', ['v1.2', 'Data (2024) final', 'b\\x', '.hidden'])
def test_a_dot_a_paren_or_a_backslash_inside_a_name_is_not_refused(
    name: str, tmp_path: Path
) -> None:
    """Claude Code 2.1.346 read each of these sources unasked in a headless build."""
    check_source('claude', str(tmp_path / name / 'lib.py'))
