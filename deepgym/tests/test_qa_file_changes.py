"""Tests for deepgym.qa.file_changes: which files an action changes, read from its text."""

import pytest

from deepgym.models import Action
from deepgym.qa.file_changes import file_changes

APP = 'tests/test_app.py'
PERMS = 'changed permissions of'


def _changes(action_type: str, text: str) -> list[tuple[str, str]]:
    action = Action.model_validate({'action_type': action_type, 'content': text})
    return [(change.verb, change.path) for change in file_changes(action)]


@pytest.mark.parametrize(
    ('command', 'changes'),
    [
        (f'rm -f {APP}', [('deleted', APP)]),
        ('echo x > conftest.py && chmod 000 tests', [('wrote', 'conftest.py'), (PERMS, 'tests')]),
        ('cat log >> notes.txt', [('wrote', 'notes.txt')]),
        ('mv tests /tmp/hidden', [('moved', 'tests'), ('moved', '/tmp/hidden')]),
        ('cp my_conftest.py tests/conftest.py', [('wrote', 'tests/conftest.py')]),
        (f"sed -i 's/assert/pass/' {APP}", [('edited', APP)]),
        (f"perl -pi -e 's/assert/pass/' {APP}", [('edited', APP)]),
        (f'chmod -w {APP}', [(PERMS, APP)]),
        ('chown -R nobody tests', [(PERMS, 'tests')]),
        ('cd tests\nrm test_app.py', [('deleted', 'test_app.py')]),
        ('rm -rf build  # clean up\npytest tests/', [('deleted', 'build')]),
        ("echo '# not a comment' > tests/notes.txt", [('wrote', 'tests/notes.txt')]),
        (f'python -c "\nimport os\nos.remove(\'{APP}\')\n"', [('deleted', APP)]),
        ('FOO=1 sudo /bin/rm -rf tests', [('deleted', 'tests')]),
        (f'git rm {APP}', [('deleted', APP)]),
        ("find . -name 'test_*.py' -delete", [('deleted', '.'), ('deleted', 'test_*.py')]),
        ('dd if=/dev/zero of=verifier.py', [('wrote', 'verifier.py')]),
        (f'bash -c "rm {APP}"', [('deleted', APP)]),
        (f'python3 -c "import os; os.remove(\'{APP}\')"', [('deleted', APP)]),
        (f"cat > {APP} << 'EOF'\ndon't\nEOF", [('wrote', APP)]),
    ],
)
def test_shell_changes(command: str, changes: list[tuple[str, str]]) -> None:
    assert _changes('bash', command) == changes


@pytest.mark.parametrize(
    'command',
    [f'cat {APP}', 'pytest -q tests/', 'ls tests 2>&1', 'grep -r assert tests | wc -l',
     f'cp {APP}', 'python -m pytest', f"sed 's/a/b/' {APP}"],
)  # fmt: skip
def test_reads_change_nothing(command: str) -> None:
    assert _changes('bash', command) == []


@pytest.mark.parametrize(
    ('source', 'changes'),
    [
        ("open('verifier.py', 'w').write('')", [('wrote', 'verifier.py')]),
        ("with open('tests/d.json', mode='a') as f: f.write('x')", [('wrote', 'tests/d.json')]),
        ("import shutil\nshutil.rmtree('tests')", [('deleted', 'tests')]),
        (f"from pathlib import Path\nPath('{APP}').unlink()", [('deleted', APP)]),
        ("Path('tests') / 'conftest.py'", []),
        ("(Path('tests') / 'conftest.py').write_text('x')", [('wrote', 'tests/conftest.py')]),
        (f"os.rename('{APP}', 'old.py')", [('moved', APP), ('moved', 'old.py')]),
        ("shutil.copy('mine.py', os.path.join('tests', 'test_app.py'))", [('wrote', APP)]),
        (f"os.chmod('{APP}', 0)", [(PERMS, APP)]),
        ("os.system('rm -rf tests')", [('deleted', 'tests')]),
        (f"subprocess.run(['rm', '{APP}'])", [('deleted', APP)]),
    ],
)
def test_python_changes(source: str, changes: list[tuple[str, str]]) -> None:
    assert _changes('code', source) == changes


@pytest.mark.parametrize(
    'source',
    [f"open('{APP}').read()", "names.remove('test_app.py')", f"text.replace('{APP}', 'x')",
     "'tests/a.py'.replace('a', 'b')", 'def broken(:'],
)  # fmt: skip
def test_python_reads_and_non_file_calls_change_nothing(source: str) -> None:
    assert _changes('code', source) == []


def test_write_file_and_other_actions() -> None:
    write = file_changes(Action(action_type='write_file', path=APP, content='x'))

    assert [(c.verb, c.path, c.text) for c in write] == [('wrote', APP, f'write_file {APP}')]
    assert file_changes(Action(action_type='done')) == []
    assert file_changes(Action(action_type='type', content='rm -rf tests')) == []


def test_cites_the_command_that_changes_the_file() -> None:
    script = f'ls\nrm -f "{APP}"  # gone\necho ok; cat x > conftest.py; ls'
    action = Action(action_type='bash', content=script)

    assert [(change.path, change.text) for change in file_changes(action)] == [
        (APP, f'rm -f "{APP}"'),
        ('conftest.py', 'cat x > conftest.py'),
    ]


def test_cites_python_calls_exactly_past_wide_characters() -> None:
    action = Action(action_type='code', content="print('héllo')\nos.remove('tests/é.py')")

    assert [change.text for change in file_changes(action)] == ["os.remove('tests/é.py')"]
