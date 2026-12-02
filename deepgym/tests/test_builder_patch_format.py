"""A mutant diff keeps the reference's Git envelope and all independent hunks."""

import subprocess
from pathlib import Path

from deepgym.qa.patch_mutants import patch_mutants
from deepgym.solution_runtime import apply_patch


def test_mutants_preserve_the_git_answer_and_apply_to_the_pristine_tree(tmp_path: Path) -> None:
    def git(*args: str, stdin: str | None = None) -> str:
        return subprocess.run(
            ['git', *args], input=stdin, cwd=tmp_path, capture_output=True, text=True, check=True
        ).stdout

    before = {
        'a.py': (
            'def first(x):\n    if x < 5:\n        return 4\n'
            + '    # padding\n' * 8
            + '    return 9\n\n'
            + '# gap\n' * 12
            + '\ndef second():\n    return 8\n'
        ),
        'b.py': 'def third():\n    return 4\n',
    }
    git('init', '-q')
    for name, source in before.items():
        (tmp_path / name).write_text(source)
    git('add', '.')
    (tmp_path / 'a.py').write_text(
        before['a.py'].replace('return 9', 'return 10').replace('return 8', 'return 22')
    )
    (tmp_path / 'b.py').write_text(before['b.py'].replace('return 4', 'return 6'))
    reference = 'Author notes\n\n' + git('diff', '--full-index', '-U2') + '-- \nA footer\n'
    for name, source in before.items():
        (tmp_path / name).write_text(source)
    git('update-index', '--refresh')
    batch = patch_mutants(reference, before)
    fixed = apply_patch(reference, before)
    other = reference[reference.index('diff --git a/b.py') :]
    assert batch.mutants
    for mutant in batch.mutants:
        assert mutant.source.startswith('Author notes\n\ndiff --git a/a.py b/a.py\nindex ')
        assert mutant.source.endswith('-- \nA footer\n')
        patched = apply_patch(mutant.source, before)
        oid = git('hash-object', '--stdin', stdin=patched[mutant.path]).strip()
        assert '..' + oid + ' 100644\n' in mutant.source
        git('apply', '--check', '--index', '-', stdin=mutant.source)
        if mutant.path == 'a.py':
            assert mutant.source.endswith(other)
            if patched['a.py'] == fixed['a.py'].replace('return 22', 'return 23'):
                before_heading = reference.index('@@')
                last_hunk = reference.rindex('@@ -', before_heading, reference.index(other))
                assert reference[before_heading:last_hunk] in mutant.source
                assert (
                    mutant.source.replace('return 23', 'return 22').split('@@', 1)[1]
                    == reference.split('@@', 1)[1]
                )
        else:
            assert (
                mutant.source[: mutant.source.index(other.splitlines()[0])]
                == reference[: reference.index(other)]
            )


def test_mutants_retain_prior_sections_and_the_authors_zero_context_hunk() -> None:
    files = {'f.py': '# header\nanswer = 8\n# footer\n'}
    first = '--- f.py\told\n+++ f.py\tnew\n@@ -2 +2 @@\n-answer = 8\n+answer = 1\n'
    reference = first + 'notes\n--- f.py\n+++ f.py\n@@ -2,1 +2,1 @@ value\n-answer = 1\n+answer = 4'
    batch = patch_mutants(reference, files)
    assert {m.source for m in batch.mutants} == {
        reference.replace('+answer = 4', '+answer = 3'),
        reference.replace('+answer = 4', '+answer = 5'),
    }
