"""apply_patch and load_files: repo-patch verifiers patch fixture files and import the result."""

import random
import time
import timeit
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.scaffold import scaffold
from deepgym.judge import local_isolation_kind
from deepgym.models import Environment
from deepgym.qa.patch_format import edit_patch, patch_sections
from deepgym.registry import load_environment_dir
from deepgym.solution_runtime import _first_mismatch, _Lines, apply_patch, load_files

needs_sandbox = pytest.mark.skipif(
    local_isolation_kind() == 'none', reason='no sandbox-exec or bwrap on this machine'
)

_CALC = 'def add(a, b):\n    return a - b\n\n\ndef sub(a, b):\n    return a - b\n'
_FIX = (
    '--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n'
    ' def add(a, b):\n-    return a - b\n+    return a + b\n'
)


def test_apply_patch_fixes_a_file_and_leaves_the_input_alone() -> None:
    files = {'calc.py': _CALC, 'other.py': 'x = 1\n'}

    patched = apply_patch(_FIX, files)

    assert patched == {'calc.py': _CALC.replace('a - b', 'a + b', 1), 'other.py': 'x = 1\n'}
    assert files['calc.py'] == _CALC


def test_apply_patch_ignores_prose_and_fences_around_the_diff() -> None:
    answer = f'Here is the fix:\n```diff\ndiff --git a/calc.py b/calc.py\n{_FIX}```\nDone.\n'

    patched = apply_patch(answer, {'calc.py': _CALC})['calc.py']

    assert patched.startswith('def add(a, b):\n    return a + b')


def test_apply_patch_handles_two_hunks_insertions_and_stripped_blank_context() -> None:
    patch = (
        '--- a/calc.py\n+++ b/calc.py\n'
        '@@ -2,3 +2,3 @@\n-    return a - b\n+    return a + b\n\n \n'
        '@@ -5,0 +6,1 @@\n+    """Subtract."""\n'
    )

    patched = apply_patch(patch, {'calc.py': _CALC})['calc.py']

    assert patched == (
        'def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    """Subtract."""\n'
        '    return a - b\n'
    )


_NO_EOL = '\\ No newline at end of file\n'


@pytest.mark.parametrize('ending', ['\r\n', '\n'])
def test_apply_patch_keeps_crlf_in_a_crlf_file(ending: str) -> None:
    # Git writes a CRLF file's lines with their \r; a model may drop it. Both keep CRLF.
    patch = '--- a/f.txt\n+++ b/f.txt\n@@ -1,2 +1,2 @@\n' + f'-old{ending}+new{ending} same{ending}'

    assert apply_patch(patch, {'f.txt': 'old\r\nsame\r\n'})['f.txt'] == 'new\r\nsame\r\n'


@pytest.mark.parametrize(
    ('before', 'hunk', 'after'),
    [
        ('old', f'-old\n{_NO_EOL}+new\n{_NO_EOL}', 'new'),
        ('old', f'-old\n{_NO_EOL}+old\n', 'old\n'),
        ('old\n', f'-old\n+new\n{_NO_EOL}', 'new'),
    ],
)
def test_apply_patch_honors_no_newline_at_end_of_file(before: str, hunk: str, after: str) -> None:
    patch = f'--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n{hunk}'

    assert apply_patch(patch, {'f.txt': before})['f.txt'] == after


@pytest.mark.parametrize(
    ('quoted', 'name'),
    [
        ('caf\\303\\251.py', 'caf\u00e9.py'),  # core.quotePath=true escapes the bytes
        ('caf\u00e9\\".py', 'caf\u00e9".py'),  # quotePath=false leaves them, escapes the quote
    ],
)
def test_apply_patch_reads_git_quoted_file_names(quoted: str, name: str) -> None:
    patch = _FIX.replace('a/calc.py', f'"a/{quoted}"').replace('b/calc.py', f'"b/{quoted}"')

    patched = apply_patch(patch, {name: _CALC})

    assert patched[name].startswith('def add(a, b):\n    return a + b')


def test_apply_patch_keeps_unicode_line_separators_inside_lines() -> None:
    patch = _FIX.replace('return a + b', "return a + b  # '\u2028'")

    patched = apply_patch(patch, {'calc.py': _CALC})['calc.py']

    assert "return a + b  # '\u2028'\n" in patched
    assert apply_patch(patch.replace('\n', '\r\n'), {'calc.py': _CALC})['calc.py'] == patched


@pytest.mark.parametrize(
    ('patch', 'message'),
    [
        ('just prose', 'no unified diff found'),
        (_FIX.replace('calc.py', 'secret.py'), "edits 'secret.py'"),
        (_FIX.replace('a/calc.py', '/dev/null', 1), 'not supported'),
        (_FIX.replace(' def add', ' def plus'), 'does not match line 1'),
        (_FIX.replace('-    return a - b', '-    return a * b'), 'does not match line 2'),
        (_FIX.replace('@@ -1,2 +1,2 @@', '@@ -1,3 +1,3 @@'), 'patch ends inside a hunk'),
        (_FIX + '@@ -1,1 +1,1 @@\n-def add(a, b):\n+def add(a, c):\n', 'out of order'),
        ('--- a/calc.py\n+++ b/calc.py\n@@ -999,0 +999,1 @@\n+X = 1\n', 'past the end'),
        (_FIX.replace('a/calc.py', 'a/missing.py'), "renames 'missing.py' to 'calc.py'"),
        ('rename from missing.py\nrename to calc.py\n' + _FIX, 'renaming or copying'),
        ('deleted file mode 100644\n' + _FIX, 'creating, deleting'),
        ('--- a/calc.py\n+++ b/calc.py\nDone.\n', 'no hunk follows the file header'),
        (_FIX + '@@ -1 +1 @\n-old\n+new\n', 'malformed hunk header'),  # git: corrupt
    ],
)
def test_apply_patch_rejects_bad_patches(patch: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        apply_patch(patch, {'calc.py': _CALC})


_NUMBERED = ''.join(f'line {n}\n' for n in range(1, 21))


def _edit(header: int, line: int = 10) -> str:
    """A hunk that upper-cases *line* of _NUMBERED between three context lines each side,
    under a header that names *header* as its first line (the true one is ``line - 3``)."""
    before = ''.join(f' line {n}\n' for n in range(line - 3, line))
    after = ''.join(f' line {n}\n' for n in range(line + 1, line + 4))
    return f'@@ -{header},7 +{header},7 @@\n{before}-line {line}\n+LINE {line}\n{after}'


_HEAD = '--- a/f.txt\n+++ b/f.txt\n'


# 8 is a seven-line hunk one line late, as when a long file's lines are miscounted by one.
@pytest.mark.parametrize('header', [8, 6, 1, 5000])
def test_apply_patch_finds_a_hunk_whose_header_names_the_wrong_line(header: int) -> None:
    exact = apply_patch(_HEAD + _edit(7), {'f.txt': _NUMBERED})

    assert exact == {'f.txt': _NUMBERED.replace('line 10\n', 'LINE 10\n')}
    assert apply_patch(_HEAD + _edit(header), {'f.txt': _NUMBERED}) == exact


_BLOCK = 'start\nvalue = 1\nend\n'
_BLOCK_EDIT = ' start\n-value = 1\n+value = 2\n end\n'


@pytest.mark.parametrize(
    ('header', 'changed'),
    [(3, 0), (5, 1), (9, 1), (4, 1), (10, 2)],  # lines 4 and 10 are each midway between two
)
def test_apply_patch_moves_a_hunk_to_the_nearest_match_and_the_later_one_on_a_tie(
    header: int, changed: int
) -> None:
    blocks = [_BLOCK] * 3  # at lines 1, 7 and 13
    text = 'a\nb\nc\n'.join(blocks)
    patch = f'{_HEAD}@@ -{header},3 +{header},3 @@\n{_BLOCK_EDIT}'

    blocks[changed] = _BLOCK.replace('1', '2')

    assert apply_patch(patch, {'f.txt': text})['f.txt'] == 'a\nb\nc\n'.join(blocks)


def test_apply_patch_looks_for_a_later_hunk_where_the_one_before_it_was_found() -> None:
    # Both headers are four lines early. Alone, the second is nearer the block at line 11.
    text = 'pad\n' * 4 + 'head\none\ntail\nx\ny\nz\n' + _BLOCK + 'w\nv\nu\n' + _BLOCK
    patch = f'{_HEAD}@@ -1,3 +1,3 @@\n head\n-one\n+ONE\n tail\n@@ -13,3 +13,3 @@\n{_BLOCK_EDIT}'

    patched = apply_patch(patch, {'f.txt': text})['f.txt']

    assert patched == (
        'pad\n' * 4 + 'head\nONE\ntail\nx\ny\nz\n' + _BLOCK + 'w\nv\nu\n' + _BLOCK.replace('1', '2')
    )


def test_apply_patch_never_moves_a_hunk_before_the_one_above_it() -> None:
    text = _BLOCK + 'a\nhead\none\ntail\nb\nc\n'  # the block is only above the first hunk
    patch = f'{_HEAD}@@ -5,3 +5,3 @@\n head\n-one\n+ONE\n tail\n@@ -8,3 +8,3 @@\n{_BLOCK_EDIT}'

    with pytest.raises(ValueError, match='f.txt: hunk does not match line 8'):
        apply_patch(patch, {'f.txt': text})


def test_apply_patch_never_moves_a_hunk_that_matches_where_its_header_says() -> None:
    # The hunks are listed bottom first. The block is also further down; it is not sought.
    text = _BLOCK + 'a\nhead\none\ntail\nb\n' + _BLOCK
    patch = f'{_HEAD}@@ -5,3 +5,3 @@\n head\n-one\n+ONE\n tail\n@@ -1,3 +1,3 @@\n{_BLOCK_EDIT}'

    with pytest.raises(ValueError, match='f.txt: hunks overlap or are out of order'):
        apply_patch(patch, {'f.txt': text})


def test_apply_patch_never_moves_a_hunk_that_only_adds_lines() -> None:
    # The first hunk sits two lines below its header; the insertion has no lines to find.
    text = 'pad\npad\nhead\none\ntail\na\nb\nc\n'
    patch = f'{_HEAD}@@ -1,3 +1,3 @@\n head\n-one\n+ONE\n tail\n@@ -6,0 +7,1 @@\n+new\n'

    patched = apply_patch(patch, {'f.txt': text})['f.txt']

    assert patched == 'pad\npad\nhead\nONE\ntail\na\nnew\nb\nc\n'


def test_a_mutant_of_a_reference_edits_a_moved_hunk_where_it_went() -> None:
    # The reference's hunk sits two lines below the line its header names. QA rewrites that
    # hunk to make a mutant of the fixed file, and has to count from where the hunk went.
    files = {'f.txt': 'a\nb\nc\nd\ne\n'}
    reference = f'{_HEAD}@@ -2,1 +2,1 @@\n-d\n+D\n'
    lines = reference.splitlines(keepends=True)
    assert apply_patch(reference, files)['f.txt'] == 'a\nb\nc\nD\ne\n'

    mutant = edit_patch(lines, patch_sections(lines, files)['f.txt'], 'a\nb\nc\nX\ne\n')

    assert apply_patch(mutant, files)['f.txt'] == 'a\nb\nc\nX\ne\n'


def _scan(source: list[str], old: list[str], stated: int, floor: int, offset: int) -> int | None:
    """The search _Lines.place must agree with: every line the hunk could take, nearest first."""
    if _first_mismatch(source, old, stated) is None:
        return stated
    last = len(source) - len(old)
    center = min(max(stated + offset, floor), last)
    for distance in range(max(center - floor, last - center) + 1):
        for at in (center + distance, center - distance):
            if floor <= at <= last and _first_mismatch(source, old, at) is None:
                return at
    return None


def test_a_hunk_goes_where_a_scan_of_every_line_would_put_it() -> None:
    # Two kinds of line, so most lines repeat: ties, a rarest line in mid-hunk, matches cut
    # off by the hunk above or by the end of the file.
    rng = random.Random(0)
    for _ in range(5000):
        source = [rng.choice('ab') + '\n' for _ in range(rng.randrange(13))]
        old = [rng.choice('ab') for _ in range(rng.randrange(1, 5))]
        stated, floor = rng.randrange(16), rng.randrange(len(source) + 1)
        offset = rng.randrange(-8, 9)

        found = _Lines(''.join(source)).place(old, stated, floor, offset)

        assert found == _scan(source, old, stated, floor, offset), (source, old, stated, floor)


def test_blocks_for_one_file_apply_as_they_would_one_patch_at_a_time() -> None:
    # Each block is made for the file as the blocks before it left it, under a header that
    # names a wrong line. What is known about the file's lines has to keep up with it.
    rng = random.Random(1)
    for _ in range(500):
        text = expected = ''.join(rng.choice('ab') + '\n' for _ in range(rng.randrange(1, 13)))
        blocks = []
        for _ in range(rng.randrange(2, 7)):
            lines = expected.splitlines()
            if not lines:
                break
            first = rng.randrange(len(lines))
            old = lines[first : first + rng.randrange(1, 4)]
            body = ''.join(f'{rng.choice(" -")}{line}\n' for line in old)
            body += ''.join(f'+{rng.choice("abc")}\n' for _ in range(rng.randrange(3)))
            new = body.count('\n') - body.count('\n-') - body.startswith('-')
            header = rng.randrange(1, 16)
            block = f'{_HEAD}@@ -{header},{len(old)} +{header},{new} @@\n{body}'
            expected = apply_patch(block, {'f.txt': expected})['f.txt']
            blocks.append(block)

        assert apply_patch(''.join(blocks), {'f.txt': text})['f.txt'] == expected, (text, blocks)


def test_a_line_left_without_its_newline_is_one_line_for_the_next_block() -> None:
    # The file's last line has no newline and the first block adds a line after it, so the
    # two are one line of the file. Both blocks name wrong lines, so both are searched for.
    first = f'{_HEAD}@@ -7,1 +7,2 @@\n b\n+c\n'
    second = f'{_HEAD}@@ -9,1 +9,1 @@\n-bc\n+d\n'

    patched = apply_patch(first + second, {'f.txt': 'a\nb'})['f.txt']

    assert patched == 'a\nd\n'
    assert patched == apply_patch(second, apply_patch(first, {'f.txt': 'a\nb'}))['f.txt']


def test_apply_patch_places_misplaced_hunks_in_near_linear_time() -> None:
    # Every hunk sits far from the line its header names, and holds a line the file has
    # once. On four times the lines and hunks, finding each hunk from the one before takes
    # about 4 times as long; trying every line of the file for every hunk would take 16.
    # Counted in CPU seconds, so a busy machine doesn't decide the result.
    def place(count: int) -> tuple[float, str]:
        source = ''.join(f'value_{n} = {n}\n' for n in range(count))
        hunks = ''.join(
            f'@@ -{far},1 +{far},2 @@\n value_{n} = {n}\n+# {n}\n'
            for n, far in enumerate(range(10_000_000, (count + 1) * 10_000_000, 10_000_000))
        )
        return _cpu_seconds(_HEAD + hunks, source)

    small, _ = place(5_000)
    large, patched = place(20_000)

    assert large < 8 * small
    assert patched == ''.join(f'value_{n} = {n}\n# {n}\n' for n in range(20_000))


def _cpu_seconds(patch: str, source: str) -> tuple[float, str]:
    """Apply *patch* to a file with the text *source*; return the CPU time and the result.

    The time is the best of 3 runs with the garbage collector off, as timeit takes it. One
    collection of everything a test process holds costs more than a patch here, and counted
    against whichever run it landed in.
    """
    patched: dict[str, str] = {}
    run = timeit.Timer(
        lambda: patched.update(apply_patch(patch, {'f.txt': source})), timer=time.process_time
    )
    return min(run.repeat(3, number=1)), patched['f.txt']


def test_apply_patch_finds_hunks_in_a_file_of_two_texts() -> None:
    # 1,000 hunks of 16 lines. Every line of the file and of the hunks is one of two texts,
    # so no line of a hunk says where it goes. Under headers far from the right lines, the
    # search costs about 5 times what the same patch costs under the right ones. Trying a
    # hunk at each copy of one of its lines, in Python steps, cost over 100 times.
    words = [
        [' a' if number * 7919 >> bit & 1 else ' b' for bit in range(16)] for number in range(1000)
    ]
    source = ''.join(f'{line[1:]}\n' for word in words for line in [*word, ' c'])

    def patch(far: int) -> str:
        hunks = []
        for n, word in enumerate(words):
            at = 17 * n + 1 + far * (n + 1)  # word n starts at line 17 * n + 1 of the file
            hunks.append(f'@@ -{at},16 +{at},17 @@\n' + '\n'.join([*word, f'+# {n}\n']))
        return _HEAD + ''.join(hunks)

    placed, expected = _cpu_seconds(patch(0), source)
    misplaced, patched = _cpu_seconds(patch(10_000_000), source)

    assert patched == expected
    assert patched.count('# ') == 1000
    assert misplaced < 25 * placed


def test_apply_patch_does_not_read_the_file_again_for_each_block() -> None:
    # The same misplaced hunks, under one file header and under a file header each. A block
    # costs a copy of the file's lines, about 6 times the first here. Reading the file's
    # lines again for every block, in Python steps, cost over 200 times.
    # Both are counted in CPU seconds on the same machine, so its load does not decide.
    count = 3_000
    source = ''.join(f'value_{n} = {n}\n' for n in range(count))
    hunks = [
        f'@@ -{far},1 +{far},2 @@\n value_{n} = {n}\n+# {n}\n'
        for n, far in enumerate(range(10_000_000, (count + 1) * 10_000_000, 10_000_000))
    ]

    together, expected = _cpu_seconds(_HEAD + ''.join(hunks), source)
    apart, patched = _cpu_seconds(''.join(_HEAD + hunk for hunk in hunks), source)

    assert patched == expected
    assert apart < 40 * together


@pytest.mark.parametrize(
    ('seconds', 'error_types'),
    [
        # The run has to be stopped while the diff is still being applied.
        (600, {'solution_timeout'}),
        # Applying ends after the time limit, before the run is stopped: the verifier goes
        # on and finds no time left to load the patched files. On a machine too busy to
        # get that far in the 5 s between the two, the run is stopped as above.
        (2, {'solution_error', 'solution_timeout'}),
    ],
)
def test_the_time_a_diff_takes_to_apply_is_the_solutions(
    tmp_path: Path, seconds: int, error_types: set[str]
) -> None:
    # The scaffold's verifier reads the diff before it does anything else with it, and
    # reading it puts the solution in play. So a diff that takes too long to apply is a
    # judged 0, never a run without a verdict. Here apply_patch is swapped for a slow one.
    folder = scaffold('env', 'repo-patch', tmp_path)
    slow = (
        'def apply_patch(patch, files, applied=apply_patch):\n'
        '    import time\n\n'
        f'    time.sleep({seconds})\n'
        '    return applied(patch, files)\n\n\n'
    )
    verifier = (folder / 'verifier.py').read_text(encoding='utf-8')
    assert '\ndef expected(' in verifier
    patched = verifier.replace('\ndef expected(', f'\n{slow}def expected(', 1)
    (folder / 'verifier.py').write_text(patched, encoding='utf-8')
    env = load_environment_dir(folder).model_copy(update={'timeout': 1})
    diff = (folder / 'reference_solution.diff').read_text(encoding='utf-8')

    result = DeepGym(mode='local').run(env, diff)

    assert (result.has_verdict, result.score) == (True, 0.0), result.error_type
    assert result.error_type in error_types


@pytest.mark.parametrize(
    ('files', 'entry'),
    [({'/abs.py': ''}, '/abs.py'), ({'../up.py': ''}, '../up.py'), ({'a.py': ''}, 'b.py')],
)
def test_load_files_rejects_unsafe_paths_and_a_missing_entry(files: dict, entry: str) -> None:
    with pytest.raises(ValueError):
        load_files(files, entry)


def _run(verify_body: str) -> float:
    """Score a verify() that uses load_files; the solution itself is unused."""
    source = (
        'import os\n'
        'from deepgym_solution import load_files\n\n'
        'def verify(solution_path, test_cases_path=None):\n'
        + ''.join(f'    {line}\n' for line in verify_body.strip().splitlines())
    )
    return DeepGym(mode='local').run(Environment(task='t', verifier_code=source), '').score


def test_load_files_imports_siblings_in_the_isolated_process() -> None:
    body = """
main = 'from helper import VALUE\\n\\ndef answer():\\n    return VALUE + 1\\n'
module = load_files({'helper.py': 'VALUE = 41\\n', 'main.py': main}, 'main.py')
return 1.0 if module.answer() == 42 else 0.0
"""
    assert _run(body) == 1.0


def test_load_files_keeps_the_package_of_a_nested_entry() -> None:
    body = """
files = {'pkg/__init__.py': '', 'pkg/helper.py': 'X = 41\\n'}
main = 'from . import helper\\nimport pkg.helper\\n\\n'
files['pkg/main.py'] = main + 'def answer():\\n    return helper.X + 1\\n'
module = load_files(files, 'pkg/main.py')
return 1.0 if module.answer() == 42 else 0.0
"""
    assert _run(body) == 1.0


def test_load_files_imports_the_entry_as_python_would() -> None:
    # pkg/__init__ runs first and the entry sits in sys.modules, as under a normal import.
    body = """
files = {'pkg/__init__.py': 'import builtins\\nbuiltins.ANSWER = 42\\n'}
main = 'import sys\\n\\ndef answer():\\n'
files['pkg/main.py'] = main + '    return ANSWER if sys.modules.get(__name__) else 0\\n'
module = load_files(files, 'pkg/main.py')
return 1.0 if module.answer() == 42 else 0.0
"""
    assert _run(body) == 1.0


def test_load_files_runs_a_package_entry_once() -> None:
    body = """
init = 'import builtins\\nbuiltins.RUNS = getattr(builtins, "RUNS", 0) + 1\\n\\n'
init += 'def runs():\\n    import builtins\\n    return builtins.RUNS\\n'
module = load_files({'pkg/__init__.py': init}, 'pkg/__init__.py')
return 1.0 if module.runs() == 1 else 0.0
"""
    assert _run(body) == 1.0


def test_load_files_refuses_files_named_like_loaded_modules() -> None:
    # main.py would get the runtime's json instead of the json.py next to it.
    body = """
files = {'main.py': 'import json\\n', 'json.py': 'def dumps(value):\\n    return 1\\n'}
try:
    load_files(files, 'main.py')
except ImportError as exc:
    return 1.0 if 'already loaded' in str(exc) else 0.0
return 0.0
"""
    assert _run(body) == 1.0


@needs_sandbox
def test_code_from_load_files_cannot_read_the_judge() -> None:
    body = """
code = 'def peek(path):\\n    try:\\n        return open(path).read()\\n'
code += '    except OSError:\\n        return None\\n'
module = load_files({'main.py': code}, 'main.py')
return 1.0 if module.peek(os.path.abspath(__file__)) is None else 0.0
"""
    assert _run(body) == 1.0
