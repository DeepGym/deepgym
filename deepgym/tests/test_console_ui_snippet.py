"""The script the UI's empty Episodes page tells a new user to run."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.console.episode_store import EpisodeStore

PAGE = Path(__file__).parents[1] / 'console-ui' / 'components' / 'episodes' / 'episodes-page.tsx'
SCRIPT = re.search(r'const RECORD_SNIPPET = `(.*?)`;', PAGE.read_text(), re.DOTALL)[1]


def test_the_episodes_page_script_records_an_episode_as_pasted(tmp_path: Path) -> None:
    # With an escape or a placeholder the page would show other text than the file holds.
    assert '\\' not in SCRIPT and '${' not in SCRIPT

    # A new process with its own home and the default folders: the script writes to
    # ~/.deepgym/console.db and ~/.deepgym/traces.
    env = {key: value for key, value in os.environ.items() if key != 'DEEPGYM_TRACES_DIR'}
    ran = subprocess.run(
        [sys.executable, '-c', SCRIPT],
        env={**env, 'HOME': str(tmp_path)},
        capture_output=True,
        text=True,
    )

    assert ran.returncode == 0, ran.stderr
    store = EpisodeStore(tmp_path / '.deepgym' / 'console.db')
    [episode] = store.page(None, None, 0, None).episodes
    assert (episode.environment, episode.steps, episode.passed) == ('failed_requests', 3, True)
    # Recorded from its trace: no step verifier graded it, so no step has a reward, never a 0.
    assert [frame.reward for frame in store.get(episode.id).frames] == [None] * 4
    assert len(list((tmp_path / '.deepgym' / 'traces').glob('*.jsonl'))) == 1


@pytest.mark.parametrize(
    'answer',
    [None, 'r2\n', 'r3\nr4\n', 'r2\nr3\nr4\n', 'r1\nr2\nr3\nr4\n'],
    ids=['no file', 'one of two', 'one right one wrong', 'the 404 too', 'every request'],
)
def test_the_scripts_grader_fails_a_wrong_answer(tmp_path: Path, answer: str | None) -> None:
    verifier = re.search(r"final_verifier_code='''(.*?)'''", SCRIPT, re.DOTALL)[1]
    if answer is not None:
        (tmp_path / 'failed.txt').write_text(answer)

    ran = subprocess.run(
        [sys.executable, '-c', verifier], cwd=tmp_path, capture_output=True, text=True
    )

    assert ran.returncode == 0, ran.stderr
    assert json.loads(ran.stdout) == {'score': 0.0, 'passed': False}
