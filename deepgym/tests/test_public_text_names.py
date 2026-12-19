"""What a user reads names no starter example: the docs, the quickstart notebook and what it
prints, the example runner, the local UI, and the library's messages, usage text and generated
configs. The starter examples stay in the registry; they are never the example a user is
shown."""

import json
import re
import runpy
from pathlib import Path

import pytest

from deepgym.factory.scaffold import scaffold
from deepgym.integrations.axolotl import generate_axolotl_config

ROOT = Path(__file__).resolve().parents[1]

EXAMPLES = (
    'anagram_check api_request binary_search cli_task climbing_stairs coin_change data_pipeline '
    'file_organizer fizzbuzz group_anagrams house_robber level_order_traversal '
    'longest_common_subsequence longest_consecutive matrix_spiral max_subarray merge_intervals '
    'palindrome_check python_sorting remove_duplicates reverse_string roman_to_integer '
    'rotate_array string_manipulation top_k_frequent two_sum valid_parentheses word_count '
    'word_stats'
).split()
"""The registry's starter examples (``"example": true``), the examples/ folders some scripts
read, and the scaffold's old example names."""

NAMES_AN_EXAMPLE = re.compile(r'\b(?:' + '|'.join(EXAMPLES) + r')\b')

BENCHMARKS = re.compile('humaneval|mbpp|bigcodebench', re.IGNORECASE)
"""Benchmarks that only a clone of the repository imports (docs/environments/importers.md)."""

ALLOWED = {
    # Rewritten with the new-gym templates, which this guide walks through.
    'docs/authoring/new-check-qa.md': {'word_stats'},
    # The error for a name given as a path, rewritten with the new-gym templates, and the
    # private _name_tokens docstring.
    'src/deepgym/registry.py': {'coin_change'},
    # A prompt sent to a model, not text a user reads.
    'src/deepgym/adversarial.py': {'two_sum'},
}


def _text_a_user_reads() -> list[Path]:
    source = ROOT / 'src' / 'deepgym'
    ui = ROOT / 'console-ui'
    return [
        ROOT / 'README.md',
        ROOT / 'examples' / 'run_example.py',
        *ROOT.glob('docs/**/*.md'),
        *ROOT.glob('notebooks/*.ipynb'),
        *(path for path in source.rglob('*.py') if path.relative_to(source).parts[0] != 'envs'),
        *(
            path
            for folder in ('app', 'components', 'lib')
            for path in (ui / folder).rglob('*.ts*')
            if '.test.' not in path.name
            and 'builds/samples' not in path.as_posix()
            and path.name != 'fixtures.ts'
        ),
    ]


def test_text_a_user_reads_names_no_starter_example() -> None:
    files = {path.relative_to(ROOT).as_posix(): path for path in _text_a_user_reads()}
    assert len(files) > 100  # the globs found the folders

    found = {
        name: set(NAMES_AN_EXAMPLE.findall(path.read_text(encoding='utf-8')))
        - ALLOWED.get(name, set())
        for name, path in files.items()
    }

    assert {name: sorted(examples) for name, examples in found.items() if examples} == {}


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
    assert re.search(r'^Cases passed: (\d+)/\1$', printed, re.MULTILINE), printed
    assert 'fail-to-pass' not in printed


@pytest.mark.parametrize('method', ['grpo', 'prm'])
def test_a_generated_axolotl_config_names_no_starter_example(method: str) -> None:
    config = generate_axolotl_config(base_model='Qwen/Qwen2.5-0.5B-Instruct', method=method)

    assert not NAMES_AN_EXAMPLE.search(config), config
