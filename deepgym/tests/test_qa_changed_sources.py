"""Which source files a Harbor task's solution changed, and what is left of them without code."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from functools import partial
from pathlib import Path

import pytest

from deepgym.qa import changed_sources
from deepgym.qa.changed_sources import without_code

_SCRIPT = [sys.executable, '-I', '-S', changed_sources.__file__, 'MARK']


@pytest.mark.parametrize(
    ('solution', 'listed'),
    [
        ('echo "y = 2" >> lib.py && mkdir a && echo "x = 1" > a/new.ts', ['a/new.ts', 'lib.py']),
        ('echo "x = 1" > new.py && touch -t 200001010000 new.py', ['new.py']),
        ("printf 'x = 1  # \\351\\n' > lib.py", ['lib.py']),
        ('chmod -R u+x . && touch lib.py && cp lib.py a && mv a lib.py', []),
        ('rm lib.py && echo 3 > prices.csv', []),
        ('echo "x = 1" > ../real.py && ln -s ../real.py link.py', []),
        ('for at in node_modules/x .venv dist; do mkdir -p $at; echo "x = 1" > $at/a.js; done', []),
    ],
    ids=['two files', 'an old date', 'Latin-1', 'the same content', 'no source', 'a link', 'built'],
)
def test_it_lists_the_files_with_another_content(
    tmp_path: Path, solution: str, listed: list[str]
) -> None:
    app = tmp_path / 'app'
    app.mkdir()
    (app / 'lib.py').write_text('x = 1\n')
    (app / 'closed.py').touch(mode=0o000)  # The user of the agents may not read it.
    run = partial(subprocess.run, cwd=app, capture_output=True, text=True, check=True)

    before = run([*_SCRIPT, 'before']).stdout
    run(['bash', '-ec', solution])
    said = run([*_SCRIPT, 'after'], input=before).stdout

    where, found = ast.literal_eval(said.strip().removeprefix('MARK '))
    assert (where, [path for path, _ in found]) == (os.path.realpath(app), listed)


def test_without_a_list_from_before_nothing_is_said_of_the_files(tmp_path: Path) -> None:
    """As on a machine that gets its Python from the solution."""
    said = subprocess.check_output([*_SCRIPT, 'after'], cwd=tmp_path, input='', text=True)

    assert said == 'what was there before the solution is not known\n'


@pytest.mark.parametrize(
    ('source', 'names'),
    [
        ('export function added(n) { return n + 1; }', ['added']),
        ('export async function* rows() {}\nexport default class Rows {}', ['rows', 'default']),
        ('export const LIMIT = 3;\n  export let last;\nconst own = 1;', ['LIMIT', 'last']),
        ('export { a, b as c, // the third\n  own as default };', ['a', 'c', 'default']),
        ('export { a } from "./a";\nexport * as all from "./b";', ['all', 'a']),
        ('export const { a, b: c } = made();', ['a', 'c']),
        ('module.exports = { added };', []),
    ],
)
def test_a_module_keeps_the_names_that_it_exports(source: str, names: list[str]) -> None:
    left = {name: f'export const {name} = undefined;' for name in names}
    left['default'] = 'export default undefined;'

    assert without_code('lib.js', source).splitlines() == [left[name] for name in names]


@pytest.mark.parametrize(
    ('name', 'left'), [('tool.py', ''), ('tool.mjs', ''), ('tool.ts', '// @ts-nocheck\n')]
)
def test_the_line_that_names_what_runs_a_file_stays_the_first(name: str, left: str) -> None:
    first = '#!/usr/bin/env -S run it\n'

    assert without_code(name, f'{first}print(1)\n') == f'{first}{left}'


def test_what_a_module_passes_on_stays() -> None:
    assert without_code('index.mjs', "export * from './a';\nexport * from './b'") == (
        "export * from './a';\nexport * from './b';\n"
    )


def test_of_typescript_the_types_stay_too_and_are_not_checked() -> None:
    source = 'export type Row = { n: number };\nexport abstract class Rows {}\nexport enum Way {}\n'

    assert without_code('lib.ts', source) == '// @ts-nocheck\n' + ''.join(
        f'export const {name}: any = undefined;\nexport type {name} = any;\n'
        for name in ('Row', 'Rows', 'Way')
    )
    assert without_code('lib.d.ts', source) == without_code('lib.py', 'def kept(): ...') == ''
