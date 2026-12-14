"""The rule that lets Claude Code's file tools read a local source names that source alone."""

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.cli import main
from deepgym.factory.builder_process import run_cli
from deepgym.factory.builder_sandbox import check_source, sandbox_args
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
        claude = sandbox_args('claude', str(source), 'docker', None, True, home, unreadable=())
        settings = json.loads(claude[claude.index('--settings') + 1])
        assert f'Read(/{tmp_path}/{rule})' in settings['permissions']['allow']


@pytest.mark.parametrize('name', ['b (1) x', 'b) x', 'b),x'])
def test_the_read_rule_reaches_claude_code_whole(name: str, tmp_path: Path) -> None:
    """Claude Code 2.1.346 cut an --allowedTools value at a space or comma after a ): the rule
    for a folder `p (1) x` let the file tools read `p (1` beside it, not the source. In the
    settings each rule is one string, and the same rule named the source alone."""
    folder = tmp_path / name
    folder.mkdir()
    home = tmp_path / 'home'
    claude = sandbox_args('claude', str(folder), 'docker', None, True, home, unreadable=())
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
    monkeypatch.setattr('deepgym.factory.builder.run_cli', launch)
    workspace = tmp_path / 'output'
    args = ['deepgym', 'build', str(odd), '--agent', 'claude', '--mode', 'local']
    monkeypatch.setattr(sys, 'argv', [*args, '--unsafe-local-qa', '--out', str(workspace)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 64
    reason, advice = refusal
    err = capsys.readouterr().err
    assert reason in err and f'Move or rename the source {advice}' in err
    launch.assert_not_called()
    assert not workspace.exists()
    # Codex reads a source with no rule, and a rule for a URL names only its origin.
    check_source('codex', str(odd))
    check_source('claude', 'https://example.com/lib?ref=main')
