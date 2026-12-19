"""What a user reads names no starter example: the docs, the quickstart notebook and what it
prints, the example runner, the local UI, the files `deepgym new` writes, and the library's
messages, usage text and generated configs. The starter examples stay in the registry; they
are never the example a user is shown."""

import json
import re
import runpy
from pathlib import Path

import pytest

from deepgym.factory.scaffold import scaffold
from deepgym.integrations.axolotl import generate_axolotl_config
from deepgym.registry import is_example, list_environments

ROOT = Path(__file__).resolve().parents[1]

STARTER_EXAMPLES = [entry for entry in list_environments() if is_example(entry)]

EXAMPLES = sorted(
    {entry['path'].rsplit('/', 1)[-1] for entry in STARTER_EXAMPLES}
    | {verifier.parent.name for verifier in (ROOT / 'examples').glob('*/verifier.py')}
    | {'word_count', 'word_stats'}
)
"""The starter examples by folder name, the examples/ folders some scripts read, and the
scaffold's old example names."""


def _spellings(example: str) -> str:
    """*example* with `_` or `-` between its words in any case (coin_change,
    deepgym-coin-change), or in Title Case words (Coin Change, Roman to Integer)."""
    words = example.split('_')
    title = (f'(?-i:{word[0].upper()}){word[1:]}' if len(word) > 2 else word for word in words)
    return '[-_]'.join(words) + '|' + ' '.join(title)


NAMES_AN_EXAMPLE = re.compile(
    r'\b(?:'
    + '|'.join(map(_spellings, EXAMPLES))
    + ''.join(f'|(?-i:{re.escape(entry["name"])})' for entry in STARTER_EXAMPLES)
    + r')\b',
    re.IGNORECASE,
)
"""Any of EXAMPLES, or a starter example's display name, such as Maximum Subarray."""

BENCHMARKS = re.compile('humaneval|mbpp|bigcodebench|evalplus', re.IGNORECASE)
"""Benchmarks that only a clone of the repository imports (docs/environments/importers.md)."""

ALLOWED = {
    # A prompt sent to a model, not text a user reads.
    'src/deepgym/adversarial.py': {'two_sum'},
    # The algorithm the line diff uses, not the example.
    'console-ui/lib/line-diff.ts': {'longest-common-subsequence'},
}


def _text_a_user_reads() -> dict[str, list[Path]]:
    """The files, by the folder or file they come from."""
    source = ROOT / 'src' / 'deepgym'
    ui = ROOT / 'console-ui'
    return {
        'README.md': [ROOT / 'README.md'],
        'examples/run_example.py': [ROOT / 'examples' / 'run_example.py'],
        'docs': list(ROOT.glob('docs/**/*.md')),
        'notebooks': list(ROOT.glob('notebooks/*.ipynb')),
        'src/deepgym': [
            path for path in source.rglob('*.py') if path.relative_to(source).parts[0] != 'envs'
        ],
        'templates': list((source / 'factory' / 'templates').rglob('*.tmpl')),
        **{
            f'console-ui/{folder}': [
                path
                for path in (ui / folder).rglob('*.ts*')
                if '.test.' not in path.name
                and 'builds/samples' not in path.as_posix()
                and path.name != 'fixtures.ts'
            ]
            for folder in ('app', 'components', 'lib')
        },
    }


def test_text_a_user_reads_names_no_starter_example() -> None:
    groups = _text_a_user_reads()
    assert [group for group, paths in groups.items() if not paths] == []  # each one found files
    files = {path.relative_to(ROOT).as_posix(): path for paths in groups.values() for path in paths}

    named = {
        name: set(NAMES_AN_EXAMPLE.findall(path.read_text(encoding='utf-8')))
        for name, path in files.items()
    }
    shown = {name: examples - ALLOWED.get(name, set()) for name, examples in named.items()}
    stale = {name: allowed - named.get(name, set()) for name, allowed in ALLOWED.items()}

    assert {name: sorted(examples) for name, examples in shown.items() if examples} == {}
    assert {name: sorted(allowed) for name, allowed in stale.items() if allowed} == {}


def test_the_readme_and_the_notebook_name_no_benchmark_to_import() -> None:
    for path in (ROOT / 'README.md', *ROOT.glob('notebooks/*.ipynb')):
        assert not BENCHMARKS.search(path.read_text(encoding='utf-8')), path


def test_the_name_error_suggests_a_name_the_scaffold_accepts(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='snake_case') as raised:
        scaffold('My Gym', 'function', tmp_path)

    suggested = str(raised.value).rsplit('e.g. ', 1)[1]

    assert scaffold(suggested, 'function', tmp_path) == tmp_path / suggested
    assert not NAMES_AN_EXAMPLE.search(suggested)


@pytest.mark.usefixtures('registry_cache')
def test_the_quickstart_notebook_runs_and_prints_no_starter_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    notebook = ROOT / 'notebooks' / 'quickstart.ipynb'
    cells = json.loads(notebook.read_text(encoding='utf-8'))['cells']
    code = '\n'.join(
        line
        for cell in cells
        if cell['cell_type'] == 'code'
        for line in ''.join(cell['source']).splitlines()
        if not line.lstrip().startswith('!')  # shell lines, as in `!pip install deepgym`
    )
    monkeypatch.chdir(tmp_path)

    exec(compile(code, str(notebook), 'exec'), {})

    printed = capsys.readouterr().out
    verdicts = [
        line for line in printed.splitlines() if line.startswith(('Passed', 'TRL', 'Reward'))
    ]
    assert verdicts == [
        'Passed: True',  # the upstream fix
        'Passed: False',  # a shortcut
        'Passed: 4/8',  # a batch of both and a wrong fix
        'TRL reward scores: [1.0, 0.0]',
        'Passed: True',  # a verifier of your own
        'Reward: 1.00',  # the Gymnasium cell
    ]
    assert '  [PASS] test_max_split-0\n' in printed  # a case with no summary: its id alone
    assert 'oss_python_fixes/split_after' in printed  # the list of built-in gyms
    assert not NAMES_AN_EXAMPLE.search(printed), printed


@pytest.mark.usefixtures('registry_cache')
def test_the_example_runner_scores_the_upstream_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)

    runpy.run_path(str(ROOT / 'examples' / 'run_example.py'))

    printed = capsys.readouterr().out
    assert 'Score: 1.0\nPassed: True\n' in printed
    assert re.search(r'^Cases passed: ([1-9]\d*)/\1$', printed, re.MULTILINE), printed
    assert 'fail-to-pass' not in printed


@pytest.mark.parametrize('method', ['grpo', 'prm'])
def test_a_generated_axolotl_config_names_no_starter_example(method: str) -> None:
    config = generate_axolotl_config(base_model='Qwen/Qwen2.5-0.5B-Instruct', method=method)

    assert not NAMES_AN_EXAMPLE.search(config), config
