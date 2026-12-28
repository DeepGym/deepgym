"""A verifier's own strings and lines reach the script that grades as their author wrote them."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.verifier_template import prepare_verifier

STRINGS = {
    'triple quotes': '"""first\nsecond"""',
    'other triple quotes': "'''first\n\n  second\n'''",
    'f-string': 'f"""first\n{n}\n  last"""',
    'f-string with a field over lines': 'f"""a {\nn\n} b\nc"""',
    'raw string': 'r"""a\\\nb"""',
    'bytes': 'b"""first\nsecond"""',
    'backslash at the end of a line': "'first \\\n  second'",
    'f-string with a backslash between two fields': 'f"{n}\\\n{n}"',
    'in brackets': '["""first\nsecond""",\n    "x"]',
    'side by side': '("a"\n    """b\nc"""\n    "d")',
    'code': '"""def f():\n    if 1:\n\treturn 2\n"""',
    'form feed': '"a\x0cb"',
    'other line ends': '"a\x0b\x1c\x1d\x1e\x85\u2028\u2029b"',
    'line end in a comment': '1  # a\u2028b',
}
# The form feed before the first of them is one that parts the sections of a file.
WANT = 'n = 7\nwant = {}\n\x0c' + ''.join(f'want[{k!r}] = {v}\n' for k, v in STRINGS.items())
RESULT = "{'score': 1.0, 'passed': True, 'details': repr(want)}"
BODY = f'{WANT}return {RESULT}\n'
VERIFIERS = {
    'body': BODY,
    'body with tabs': BODY.replace('\n\x0c', '\nif n:\n').replace('\nwant[', '\n\twant['),
    'body with a future import': f'"""A\x0c\ntext."""\nfrom __future__ import annotations\n{BODY}',
    'body with the line ends of Windows': BODY.replace('\n', '\r\n'),
    'verify_function': f'{WANT}def verify(path, cases=None):\n    return {RESULT}\n',
    'script': f"import json\n{WANT}if __name__ == '__main__':\n    print(json.dumps({RESULT}))\n",
}


def _run(verifier: str, folder: Path) -> str:
    """What the script that grades prints for *verifier*, on both of its outputs."""
    script = folder / 'verifier.py'
    script.write_text(prepare_verifier(verifier), encoding='utf-8')
    done = subprocess.run(
        [sys.executable, str(script), str(script)], capture_output=True, text=True, timeout=30
    )
    return done.stdout + done.stderr


@pytest.mark.parametrize('kind', VERIFIERS)
def test_strings_stay_as_written(kind: str, tmp_path: Path) -> None:
    as_python_reads_them: dict[str, object] = {}
    exec(WANT, as_python_reads_them)

    printed = _run(VERIFIERS[kind], tmp_path)

    assert ast.literal_eval(json.loads(printed)['details']) == as_python_reads_them['want']


def test_an_error_names_the_line_that_it_is_in(tmp_path: Path) -> None:
    plain = 'a = 1\nb = 2\nc = 3\nraise ValueError(a)\n'
    odd = 'a = """x\ny"""\nc = "\x0c\u2028"\nraise ValueError(a)\n'

    said = [_run(text, tmp_path) for text in (plain, odd)]

    assert len({re.findall(r'line (\d+), in _run_verifier', text)[0] for text in said}) == 1


def test_text_that_is_not_python_still_says_so(tmp_path: Path) -> None:
    assert "SyntaxError: '(' was never closed" in _run('a = """x\ny"""\nreturn (\n', tmp_path)
