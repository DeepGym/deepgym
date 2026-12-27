"""Built-in env rewards: independent correct solutions score 1.0, plausible wrong ones don't,
and a failing judge reports a verifier error instead of a score."""

import ast
import os
import random
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from deepgym import solution_runtime
from deepgym.core import DeepGym
from deepgym.models import Environment
from deepgym.registry import load_environment, load_environment_dir
from deepgym.sandbox import build_run_result, parse_verifier_output

ENVS_DIR = Path(__file__).resolve().parent.parent / 'src' / 'deepgym' / 'envs'
EXAMPLES_DIR = ENVS_DIR.parents[2] / 'examples'


@pytest.fixture(scope='module')
def dg() -> DeepGym:
    """Module-scoped local DeepGym client."""
    return DeepGym(mode='local')


# Follows each present node's children; never reads a slot under a missing node.
_BFS = """
def level_order(tree):
    frontier = [0] if tree and tree[0] is not None else []
    levels = []
    while frontier:
        levels.append([tree[i] for i in frontier])
        frontier = [
            child
            for i in frontier
            for child in (2 * i + 1, 2 * i + 2)
            if child < len(tree) and tree[child] is not None
        ]
    return levels
"""

# Misreads the list as LeetCode's format, where a missing node has no child slots.
_LEETCODE_FORMAT = """
def level_order(tree):
    if not tree or tree[0] is None:
        return []
    levels, frontier, i = [], [tree[0]], 1
    while frontier:
        levels.append(frontier)
        nxt = []
        for _ in range(2 * len(frontier)):
            if i < len(tree) and tree[i] is not None:
                nxt.append(tree[i])
            i += 1
        frontier = nxt
    return levels
"""


def test_level_order_scores_a_parent_following_bfs(dg: DeepGym) -> None:
    env = load_environment('level_order_traversal')

    correct = dg.run(env, _BFS)
    wrong = dg.run(env, _LEETCODE_FORMAT)

    assert correct.score == 1.0, correct.output
    assert wrong.passed is False
    assert wrong.score < 1.0


def test_a_partly_right_answer_earns_nothing_but_keeps_its_pass_fraction(dg: DeepGym) -> None:
    """All or nothing: 3 of 25 coin_change cases right still scores 0; the share stays visible."""
    wrong = 'def coin_change(coins, amount):\n    return -1\n'

    result = dg.run(load_environment('coin_change'), wrong)

    assert (result.score, result.passed) == (0.0, False)
    assert result.metrics == {'pass_fraction': 0.12}
    assert sum(case.passed for case in result.cases) == 3


def test_a_correct_but_built_in_sort_earns_nothing(dg: DeepGym, sorting_env: Environment) -> None:
    """The example envs are all or nothing too: every case right, but via sorted(), is 0."""
    result = dg.run(sorting_env, 'def sort_list(lst):\n    return sorted(lst)\n')

    assert (result.score, result.passed) == (0.0, False)
    assert result.metrics == {'pass_fraction': 1.0}
    assert result.reward_components == {'correctness': 1.0, 'implementation_quality': 0.0}


def test_string_manipulation_scores_split_and_slice(dg: DeepGym, string_env: Environment) -> None:
    split_and_slice = "def transform(s):\n    return ' '.join(w[::-1] for w in s.split(' '))\n"
    collapses_spaces = "def transform(s):\n    return ' '.join(w[::-1] for w in s.split())\n"

    correct = dg.run(string_env, split_and_slice)
    wrong = dg.run(string_env, collapses_spaces)

    assert correct.score == 1.0, correct.output
    assert wrong.passed is False
    assert wrong.score < 1.0


_ORGANIZE = """
import os
from pathlib import Path

root = Path(os.environ['PROJECT_DIR'])
for name, readme in [
    ('src', '# Source Code\\nMain application source files.'),
    ('tests', '# Tests\\nUnit and integration tests.'),
    ('docs', '# Documentation\\nProject documentation and guides.'),
]:
    (root / name).mkdir(parents=True)
    (root / name / 'README.md').write_text(readme + '\\n')
print('done')
"""


def test_the_string_manipulation_example_scores_split_and_slice(dg: DeepGym) -> None:
    """The examples/ copy, not the built-in: its task allows any correct implementation."""
    env = load_environment_dir(EXAMPLES_DIR / 'string_manipulation')
    split_and_slice = "def transform(s):\n    return ' '.join(w[::-1] for w in s.split(' '))\n"

    result = dg.run(env, split_and_slice)

    assert (result.score, result.passed) == (1.0, True), result.output


_TWO_SUM_VIA_HELPER = """
def _first_pair(nums, target):
    seen = {}
    for i, n in enumerate(nums):
        if target - n in seen:
            return [seen[target - n], i]
        seen[n] = i
    return []


def two_sum(nums, target):
    return _first_pair(nums, target)
"""

_SORT_VIA_HELPER = """
def _merge(left, right):
    out, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1
    return out + left[i:] + right[j:]


def _merge_sort(lst):
    if len(lst) <= 1:
        return list(lst)
    mid = len(lst) // 2
    return _merge(_merge_sort(lst[:mid]), _merge_sort(lst[mid:]))


def sort_list(lst):
    return _merge_sort(lst)
"""


@pytest.mark.parametrize('root', [ENVS_DIR, EXAMPLES_DIR], ids=['built-in', 'examples'])
@pytest.mark.parametrize(
    ('name', 'solution'),
    [('two_sum', _TWO_SUM_VIA_HELPER), ('python_sorting', _SORT_VIA_HELPER)],
    ids=['two_sum', 'python_sorting'],
)
def test_a_correct_answer_built_on_a_helper_scores_1(
    dg: DeepGym, root: Path, name: str, solution: str
) -> None:
    """The implementation check reads the whole module, not only the entry function."""
    result = dg.run(load_environment_dir(root / name), solution)

    assert (result.score, result.passed) == (1.0, True), result.output


def test_file_organizer_prompt_names_the_checked_directory(dg: DeepGym) -> None:
    env = load_environment('file_organizer')
    in_cwd = _ORGANIZE.replace("Path(os.environ['PROJECT_DIR'])", "Path('.')")

    correct = dg.run(env, _ORGANIZE)
    wrong = dg.run(env, in_cwd)

    assert 'PROJECT_DIR' in env.task
    assert '/tmp/project' not in env.task
    assert correct.score == 1.0, correct.output
    assert wrong.passed is False


def test_file_organizer_readmes_need_their_descriptions(dg: DeepGym) -> None:
    """Heading-only READMEs used to earn 1.0; the task asks for a description line too."""
    headings_only = _ORGANIZE.replace('write_text(readme', 'write_text(readme.splitlines()[0]')

    result = dg.run(load_environment('file_organizer'), headings_only)

    assert result.passed is False
    assert result.score < 1.0


_FILTER = """
import csv

with open('input.csv', newline='') as handle:
    header, *rows = list(csv.reader(handle))
kept = [row for row in rows if int(row[1]) > 30]
with open('output.csv', 'w', newline='') as handle:
    writer = csv.writer(handle)
    writer.writerow(header)
    writer.writerows(kept)
print(len(kept))
"""


@pytest.mark.parametrize(
    ('old', 'new'),
    [
        (
            'writer.writerows(kept)',
            "writer.writerows([name, '999', 'Invented'] for name, *_ in kept)",
        ),
        ('> 30', '>= 30'),  # keeps the row aged 30
        # The same records with their columns reversed: age stays in the middle.
        ('list(csv.reader(handle))', '[row[::-1] for row in csv.reader(handle)]'),
    ],
    ids=['corrupted-records', 'keeps-age-30', 'reordered-columns'],
)
def test_data_pipeline_rejects_a_wrong_output(dg: DeepGym, old: str, new: str) -> None:
    env = load_environment('data_pipeline')

    correct = dg.run(env, _FILTER)
    wrong = dg.run(env, _FILTER.replace(old, new))

    assert correct.score == 1.0, correct.output
    assert correct.passed is True
    assert wrong.passed is False
    assert wrong.score < 1.0


@pytest.mark.parametrize(
    ('env_name', 'target', 'solution'),
    [
        ('cli_task', 'tempfile.mkdtemp', ''),
        (
            'coin_change',
            'random.Random',
            (ENVS_DIR / 'coin_change' / 'reference_solution.py').read_text(encoding='utf-8'),
        ),
    ],
)
def test_judge_failure_is_a_verifier_error(
    env_name: str,
    target: str,
    solution: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A judge crash (here: a full disk, a broken library) exits 2 and never scores the solution."""
    solution_path = tmp_path / 'solution.py'
    solution_path.write_text(solution, encoding='utf-8')

    def judge_breaks(*args: object, **kwargs: object) -> None:
        raise OSError(28, 'No space left on device')

    module, name = target.split('.')
    monkeypatch.setattr({'tempfile': tempfile, 'random': random}[module], name, judge_breaks)
    monkeypatch.setitem(sys.modules, 'deepgym_solution', solution_runtime)
    monkeypatch.setattr(sys, 'argv', ['verifier.py', str(solution_path)])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(load_environment(env_name).verifier_path), run_name='__main__')

    result = build_run_result(
        parse_verifier_output(capsys.readouterr().out), 0.0, 'local', exit_code=exit_info.value.code
    )
    assert exit_info.value.code == 2
    assert result.error_type == 'runtime_error'
    assert result.has_verdict is False


_FUNCTION_ENVS = sorted(
    path.parent
    for path in ENVS_DIR.rglob('verifier.py')
    if 'load_solution' in path.read_text(encoding='utf-8') and 'multi_turn' not in path.parts
)


@pytest.mark.parametrize('env_dir', _FUNCTION_ENVS, ids=lambda path: path.name)
def test_unsendable_export_is_a_scored_failure(dg: DeepGym, env_dir: Path) -> None:
    """Looking the entry point up runs solution code: its failure must stay the solution's."""
    reference = ast.parse((env_dir / 'reference_solution.py').read_text(encoding='utf-8'))
    name = next(node.name for node in reference.body if isinstance(node, ast.FunctionDef))
    env = Environment(task='t', verifier_path=env_dir / 'verifier.py')

    result = dg.run(env, f'{name} = []\n{name}.append({name})\n')  # too deep to send

    assert result.has_verdict is True, result.output
    assert result.score == 0.0


def test_solution_import_error_is_still_a_scored_failure(
    dg: DeepGym, sorting_env: Environment
) -> None:
    """The judge-error exit doesn't swallow the solution's own failures: those still score 0."""
    result = dg.run(sorting_env, 'raise ImportError("no such module")\n')

    assert result.score == 0.0
    assert result.has_verdict is True
    assert 'Import error' in result.output


@pytest.mark.parametrize('answer', ['["203.0.113.42"]', '"GET /download?file=x"'])
@pytest.mark.parametrize(
    'env_name', ['cyber/cve_2021_44228_log_triage', 'cyber/web_path_traversal_toy']
)
def test_non_object_json_answer_is_scored_not_a_crash(
    dg: DeepGym, env_name: str, answer: str
) -> None:
    """Valid JSON that isn't an object is the model's mistake: score it, don't crash."""
    result = dg.run(load_environment(env_name), answer)

    assert result.has_verdict is True
    assert result.passed is False


@pytest.mark.parametrize('env_name', ['data_pipeline', 'cyber/web_path_traversal_toy'])
def test_an_empty_answer_earns_nothing(dg: DeepGym, env_name: str) -> None:
    # Both used to pay for an empty answer: a clean exit, or a safe GET by default.
    result = dg.run(load_environment(env_name), '')

    assert result.has_verdict
    assert result.score == 0.0


@pytest.mark.parametrize(
    ('env_name', 'function'),
    [
        ('anagram_check', 'is_anagram'),
        ('palindrome_check', 'is_palindrome'),
        ('valid_parentheses', 'is_valid'),
    ],
)
@pytest.mark.parametrize('constant', ['True', 'False', '0'])
def test_a_constant_answer_to_a_yes_no_task_earns_nothing(
    dg: DeepGym, env_name: str, function: str, constant: str
) -> None:
    # Plain accuracy paid the majority class's share, and 0 == False passed as False.
    answer = f'def {function}(*args):\n    return {constant}\n'

    result = dg.run(load_environment(env_name), answer)

    assert result.has_verdict
    assert result.score == 0.0


def _cli_task_verifier():
    """The cli_task verifier module, its deepgym_solution import served by the runtime."""
    import importlib.util

    sys.modules.setdefault('deepgym_solution', solution_runtime)
    spec = importlib.util.spec_from_file_location(
        'cli_task_verifier', ENVS_DIR / 'cli_task' / 'verifier.py'
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git(repo: Path, *args: str) -> None:
    env = {**os.environ, 'GIT_CONFIG_GLOBAL': os.devnull, 'GIT_CONFIG_NOSYSTEM': '1'}
    subprocess.run(['git', *args], cwd=repo, env=env, check=True, capture_output=True)


def test_cli_task_without_git_says_so_and_gives_no_score(monkeypatch: pytest.MonkeyPatch) -> None:
    """As in python:3.12-slim. A right answer would score 0 there."""
    verifier = _cli_task_verifier()
    monkeypatch.setattr(shutil, 'which', lambda program: None)
    with pytest.raises(solution_runtime.LaunchError, match='git is not installed .*=python:3.12'):
        verifier.verify('an answer that never runs')


@pytest.mark.skipif(shutil.which('git') is None, reason='needs git to build the real repo')
def test_cli_task_reads_a_real_commit_of_the_file(tmp_path: Path) -> None:
    verifier = _cli_task_verifier()
    repo = tmp_path / 'my_repo'
    repo.mkdir()
    _git(repo, 'init', '-q')
    _git(repo, 'checkout', '-q', '-b', 'feature')
    (repo / 'hello.txt').write_text('Hello, DeepGym!')
    _git(repo, 'add', 'hello.txt')
    _git(repo, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '-m', 'Add hello.txt')

    read = verifier._Repo(str(repo), str(tmp_path))

    commits = read.commits(read.branches().values())
    assert read.commit(read.head()) is not None
    assert [message.strip() for message, _ in commits] == ['Add hello.txt']
    assert read.file_in(commits[0][1], 'hello.txt') == b'Hello, DeepGym!'


def test_cli_task_takes_no_forged_git_files(tmp_path: Path) -> None:
    """A ref to forty zeroes and an object that merely starts like a commit, with no HEAD or
    tree: what used to earn every check, now none of the git ones."""
    import zlib

    verifier = _cli_task_verifier()
    git = tmp_path / 'my_repo' / '.git'
    (git / 'refs' / 'heads').mkdir(parents=True)
    (git / 'refs' / 'heads' / 'feature').write_text('0' * 40)
    (git / 'objects' / '00').mkdir(parents=True)
    (git / 'objects' / '00' / ('0' * 38)).write_bytes(
        zlib.compress(b'commit 999\0\n\nAdd hello.txt')
    )

    read = verifier._Repo(str(tmp_path / 'my_repo'), str(tmp_path))

    assert read.head() is None
    assert read.branches() == {'feature': '0' * 40}
    assert read.commit('0' * 40) is None  # its content doesn't hash to its name
    assert read.commits(read.branches().values()) == []


def _store(git: Path, kind: str, body: bytes) -> str:
    """Write a loose object as git does, under its true id; return the id."""
    import hashlib
    import zlib

    raw = f'{kind} {len(body)}'.encode() + b'\0' + body
    sha = hashlib.sha1(raw).hexdigest()
    (git / 'objects' / sha[:2]).mkdir(parents=True, exist_ok=True)
    (git / 'objects' / sha[:2] / sha[2:]).write_bytes(zlib.compress(raw))
    return sha


def test_cli_task_takes_no_malformed_or_missing_tree(tmp_path: Path) -> None:
    """Objects stored under their true ids still prove nothing if git can't parse them: a
    tree with a malformed entry after hello.txt, or a commit whose tree doesn't exist."""
    verifier = _cli_task_verifier()
    git = tmp_path / 'my_repo' / '.git'
    blob = _store(git, 'blob', b'Hello, DeepGym!')
    entry = b'100644 hello.txt\0' + bytes.fromhex(blob)
    good = _store(git, 'tree', entry)
    bad = _store(git, 'tree', entry + b'not a valid tree entry')
    who = b'author t <t@t> 0 +0000\ncommitter t <t@t> 0 +0000\n\nAdd hello.txt\n'
    with_good = _store(git, 'commit', f'tree {good}\n'.encode() + who)
    with_bad = _store(git, 'commit', f'tree {bad}\n'.encode() + who)
    with_none = _store(git, 'commit', f'tree {"1" * 40}\n'.encode() + who)

    read = verifier._Repo(str(tmp_path / 'my_repo'), str(tmp_path))

    assert read.file_in(good, 'hello.txt') == b'Hello, DeepGym!'
    assert read.commit(with_good) is not None
    assert read.entries(bad) is None and read.file_in(bad, 'hello.txt') is None
    assert read.commit(with_bad) is None and read.commit(with_none) is None
