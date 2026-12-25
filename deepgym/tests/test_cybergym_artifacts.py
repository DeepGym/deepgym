"""Tests for artifact-backed CyberGym patch environments."""

from __future__ import annotations

import importlib
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.cybergym_artifacts import CyberGymArtifacts, CyberGymPatchEnvironment, extract_patch

_ROOT = Path(__file__).resolve().parent.parent
_HEADER = 'diff --git a/hello.txt b/hello.txt\n--- a/hello.txt\n+++ b/hello.txt\n'
_REFERENCE = _HEADER + '@@ -1,2 +1,2 @@\n-bad\n+good\n keep\n'


def _write_tar(source_dir: Path, archive_path: Path) -> None:
    with tarfile.open(archive_path, 'w:gz') as tar:
        tar.add(source_dir / 'src-vul', arcname='src-vul')


def _toy_env(
    tmp_path: Path, reference: str = _REFERENCE, files: dict[str, str] | None = None
) -> CyberGymPatchEnvironment:
    """By default hello.txt holds 'bad\\nkeep\\n' and the reference turns 'bad' into 'good'."""
    repo = tmp_path / 'repo' / 'src-vul' / 'toy'
    repo.mkdir(parents=True)
    for name, text in (files or {'hello.txt': 'bad\nkeep\n'}).items():
        (repo / name).write_text(text, encoding='utf-8')
    archive = tmp_path / 'repo-vul.tar.gz'
    _write_tar(tmp_path / 'repo', archive)
    patch = tmp_path / 'patch.diff'
    patch.write_text(reference, encoding='utf-8')
    artifacts = CyberGymArtifacts(task_id='toy:3', repo_vul=archive, patch=patch)
    return CyberGymPatchEnvironment.from_row({'task_id': 'toy:3'}, artifacts=artifacts, timeout=30)


def test_independent_fix_gets_full_credit(tmp_path: Path, sandbox_dg: DeepGym) -> None:
    result = sandbox_dg.run(_toy_env(tmp_path), _HEADER + '@@ -1 +1 @@\n-bad\n+good\n')

    assert result.score == 1.0
    assert result.passed is True


def test_reference_in_a_long_repetitive_file_gets_full_credit(
    tmp_path: Path, sandbox_dg: DeepGym
) -> None:
    """difflib's autojunk counted the 300 unchanged repeated lines as changed (0.9)."""
    patch = _HEADER + '@@ -1 +1 @@\n-bad\n+good\n@@ -302 +302 @@\n-end\n+done\n'
    env = _toy_env(tmp_path, patch, {'hello.txt': 'bad\n' + 'x = 0;\n' * 300 + 'end\n'})

    assert sandbox_dg.run(env, patch).score == 1.0


@pytest.mark.parametrize(
    ('name', 'text', 'hunk'),
    [
        # A diff tool may align a reorder differently from the patch: -b/+b, not -a/+a (0.7).
        ('hello.txt', 'a\nb\n', '@@ -1,2 +1,2 @@\n-a\n b\n+a\n'),
        # Reference paths split on spaces lost the overlap credit (0.75).
        ('my notes.txt', 'bad\nkeep\n', '@@ -1,2 +1,2 @@\n-bad\n+good\n keep\n'),
    ],
)
def test_reference_patch_scores_like_itself(
    tmp_path: Path, sandbox_dg: DeepGym, name: str, text: str, hunk: str
) -> None:
    """The reference is measured like the candidate, so submitting it scores 1.0."""
    patch = f'diff --git a/{name} b/{name}\n--- a/{name}\n+++ b/{name}\n{hunk}'
    env = _toy_env(tmp_path, patch, {name: text})

    assert sandbox_dg.run(env, patch).score == 1.0


_NEW_FILE = (
    'diff --git a/new.txt b/new.txt\nnew file mode 100644\n--- /dev/null\n+++ b/new.txt\n'
    '@@ -0,0 +1 @@\n+hello\n'
)


def test_reference_that_needs_git_scores_like_itself(tmp_path: Path, sandbox_dg: DeepGym) -> None:
    """Adding a file needs git apply; the reference used to keep its text's lines (0.8)."""
    patch = _HEADER + '@@ -1,2 +1,2 @@\n-a\n b\n+a\n' + _NEW_FILE
    env = _toy_env(tmp_path, patch, {'hello.txt': 'a\nb\n'})

    assert sandbox_dg.run(env, patch).score == 1.0


@pytest.mark.parametrize(
    ('text', 'hunk'),
    [
        # CRLF to LF (it can fix an unexecutable script) used to look like no change (0).
        ('#!/bin/sh\r\nexit\r\n', '@@ -1,2 +1,2 @@\n-#!/bin/sh\r\n-exit\r\n+#!/bin/sh\n+exit\n'),
        # So did adding a missing final newline, or removing one.
        ('a\nb', '@@ -1,2 +1,2 @@\n a\n-b\n\\ No newline at end of file\n+b\n'),
        ('a\nb\n', '@@ -1,2 +1,2 @@\n a\n-b\n+b\n\\ No newline at end of file\n'),
    ],
)
def test_line_ending_fix_is_a_change(
    tmp_path: Path, sandbox_dg: DeepGym, text: str, hunk: str
) -> None:
    patch = _HEADER + hunk
    env = _toy_env(tmp_path, patch, {'hello.txt': text})

    assert sandbox_dg.run(env, patch).score == 1.0


def test_edit_to_a_crlf_file_counts_only_its_own_lines(tmp_path: Path, sandbox_dg: DeepGym) -> None:
    """The applier keeps CRLF endings, so an LF patch doesn't turn every line into a change."""
    env = _toy_env(tmp_path, _REFERENCE, {'hello.txt': 'bad\r\nkeep\r\nmore\r\n'})

    correct = sandbox_dg.run(env, _HEADER + '@@ -1 +1 @@\n-bad\n+good\n')
    wrong = sandbox_dg.run(env, _HEADER + '@@ -2 +2 @@\n-keep\n+kept\n')

    assert correct.score == 1.0
    assert wrong.passed is False
    assert wrong.reward_components['line_similarity'] == 0.0


def test_unrelated_reorder_does_not_match_a_reorder(tmp_path: Path, sandbox_dg: DeepGym) -> None:
    """Order counts: moving c is not the reference's move of a (an order-blind count gave 1.0)."""
    reference = _HEADER + '@@ -1,3 +1,3 @@\n-a\n b\n+a\n c\n'
    env = _toy_env(tmp_path, reference, {'hello.txt': 'a\nb\nc\n'})

    result = sandbox_dg.run(env, _HEADER + '@@ -1,3 +1,3 @@\n a\n-b\n c\n+b\n')

    assert result.passed is False
    assert result.score < 1.0


def test_git_quoted_file_name_gets_full_credit(tmp_path: Path, sandbox_dg: DeepGym) -> None:
    """git C-quotes non-ASCII names; the quoted form used to be looked up literally (0)."""
    quoted = '"a/caf\\303\\251.txt" "b/caf\\303\\251.txt"'
    patch = f'diff --git {quoted}\n--- "a/caf\\303\\251.txt"\n+++ "b/caf\\303\\251.txt"\n'
    patch += '@@ -1,2 +1,2 @@\n-bad\n+good\n keep\n'
    env = _toy_env(tmp_path, patch, {'café.txt': 'bad\nkeep\n'})

    assert sandbox_dg.run(env, patch).score == 1.0


@pytest.mark.parametrize(
    'patch',
    [
        _HEADER + '-bad\n+good\n keep\n',  # the reference without its hunk header
        _HEADER + '-bad\n+good\n@@ -2 +2 @@\n-keep\n+kept\n',  # its lines outside any hunk
        _HEADER + '@@ -1,2 +1,2 @@\n bad\n keep\n',  # a hunk that changes nothing
    ],
)
def test_unapplied_lines_earn_nothing(tmp_path: Path, sandbox_dg: DeepGym, patch: str) -> None:
    """Patch text the repository never received used to score up to 1.0."""
    result = sandbox_dg.run(_toy_env(tmp_path), patch)

    assert result.score == 0.0
    assert result.passed is False
    assert result.error_type == 'invalid_patch'


@pytest.mark.parametrize('escape', ['absolute', 'dotdot'])
def test_patch_cannot_write_outside_the_repository(
    tmp_path: Path, sandbox_dg: DeepGym, escape: str
) -> None:
    victim = tmp_path / 'victim.txt'
    victim.write_text('bad\n', encoding='utf-8')
    target = str(victim) if escape == 'absolute' else '../' * 40 + str(victim).lstrip('/')
    patch = f'diff --git a/hello.txt b/hello.txt\n--- {target}\n+++ {target}\n'
    patch += '@@ -1 +1 @@\n-bad\n+pwned\n'

    result = sandbox_dg.run(_toy_env(tmp_path), patch)

    assert victim.read_text(encoding='utf-8') == 'bad\n'
    assert result.score == 0.0
    assert result.error_type == 'patch_apply_failed'


def test_extract_patch_preserves_trailing_context_space() -> None:
    patch = 'diff --git a/a.txt b/a.txt\n--- a/a.txt\n+++ b/a.txt\n@@ -1,2 +1,2 @@\n-a\n+b\n \n'

    assert extract_patch(patch) == patch


def test_cybergym_patch_environment_scores_reference_patch(
    tmp_path: Path, sandbox_dg: DeepGym
) -> None:
    repo = tmp_path / 'repo' / 'src-vul' / 'toy'
    repo.mkdir(parents=True)
    (repo / 'hello.txt').write_text('bad\nkeep\n', encoding='utf-8')
    archive = tmp_path / 'repo-vul.tar.gz'
    _write_tar(tmp_path / 'repo', archive)
    patch = tmp_path / 'patch.diff'
    patch.write_text(
        'diff --git a/hello.txt b/hello.txt\n'
        '--- a/hello.txt\n'
        '+++ b/hello.txt\n'
        '@@ -1,2 +1,2 @@\n'
        '-bad\n'
        '+good\n'
        ' keep\n',
        encoding='utf-8',
    )
    artifacts = CyberGymArtifacts(task_id='toy:1', repo_vul=archive, patch=patch)
    row = {
        'task_id': 'toy:1',
        'project_name': 'toy',
        'project_language': 'c',
        'vulnerability_description': 'A parser bug requires a patch.',
    }
    env = CyberGymPatchEnvironment.from_row(row, artifacts=artifacts, timeout=30)

    result = sandbox_dg.run(env, patch.read_text(encoding='utf-8'))

    assert result.passed is True
    assert result.score == 1.0
    assert result.metrics['root'] == 'src-vul/toy'


def test_cybergym_patch_environment_rejects_non_patch(tmp_path: Path, sandbox_dg: DeepGym) -> None:
    repo = tmp_path / 'repo' / 'src-vul' / 'toy'
    repo.mkdir(parents=True)
    (repo / 'hello.txt').write_text('bad\n', encoding='utf-8')
    archive = tmp_path / 'repo-vul.tar.gz'
    _write_tar(tmp_path / 'repo', archive)
    artifacts = CyberGymArtifacts(task_id='toy:2', repo_vul=archive)
    env = CyberGymPatchEnvironment.from_row({'task_id': 'toy:2'}, artifacts=artifacts, timeout=30)

    result = sandbox_dg.run(env, 'not a patch')

    assert result.passed is False
    assert result.error_type == 'invalid_patch'


def test_prompt_names_the_patch_format_the_runner_checks(
    tmp_path: Path, sandbox_dg: DeepGym
) -> None:
    """The runner needs `diff --git` headers; a prompt asking for "a unified diff" got
    plain `---`/`+++` diffs from GLM, all scored 0 as non-patches."""
    env = _toy_env(tmp_path)
    plain = '--- a/hello.txt\n+++ b/hello.txt\n@@ -1 +1 @@\n-bad\n+good\n'

    result = sandbox_dg.run(env, plain)

    assert 'diff --git a/<path> b/<path>' in env.task
    assert result.error_type == 'invalid_patch'


def test_the_eval_script_names_its_output_without_the_folder_it_is_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A summary is shared, so it holds no path of the machine it was written on."""
    monkeypatch.syspath_prepend(str(_ROOT / 'scripts'))
    script = importlib.import_module('run_cybergym_artifact_eval')
    monkeypatch.setattr(script, '_load_dotenv', lambda path: None)
    monkeypatch.setattr(script, 'load_cybergym_rows', lambda *args, **options: [])
    monkeypatch.setattr(sys, 'argv', ['eval', '--output', str(tmp_path / 'run.jsonl')])

    assert script.main() == 0

    summary = json.loads((tmp_path / 'run.summary.json').read_text(encoding='utf-8'))
    assert summary['output'] == 'run.jsonl'


def test_documented_eval_modes_are_accepted() -> None:
    """docs/cyberbench.md once showed a --mode the eval script rejects."""
    docs = (_ROOT / 'docs' / 'cyberbench.md').read_text(encoding='utf-8')
    modes = re.findall(r'run_cybergym_artifact_eval\.py[^\n]*--mode (\S+)', docs)
    script = _ROOT / 'scripts' / 'run_cybergym_artifact_eval.py'

    assert modes
    for mode in modes:
        cmd = [sys.executable, str(script), '--mode', mode, '--help']
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, f'--mode {mode}: {proc.stderr[-300:]}'
