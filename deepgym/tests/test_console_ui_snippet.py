"""The script the UI's empty Episodes page tells a new user to run."""

import os
import re
import subprocess
import sys
from pathlib import Path

from deepgym.console.episode_store import EpisodeStore

PAGE = Path(__file__).parents[1] / 'console-ui' / 'components' / 'episodes' / 'episodes-page.tsx'


def test_the_episodes_page_script_records_an_episode_as_pasted(tmp_path: Path) -> None:
    script = re.search(r'const RECORD_SNIPPET = `(.*?)`;', PAGE.read_text(), re.DOTALL)[1]
    # With an escape or a placeholder the page would show other text than the file holds.
    assert '\\' not in script and '${' not in script

    # A new process with its own home and the default folders: the script writes to
    # ~/.deepgym/console.db and ~/.deepgym/traces.
    env = {key: value for key, value in os.environ.items() if key != 'DEEPGYM_TRACES_DIR'}
    ran = subprocess.run(
        [sys.executable, '-c', script],
        env={**env, 'HOME': str(tmp_path)},
        capture_output=True,
        text=True,
    )

    assert ran.returncode == 0, ran.stderr
    store = EpisodeStore(tmp_path / '.deepgym' / 'console.db')
    [episode] = store.page(None, None, 0, None).episodes
    assert (episode.environment, episode.steps, episode.passed) == ('hello_notes', 2, True)
    # Recorded from its trace: no step verifier graded it, so no step has a reward, never a 0.
    assert [frame.reward for frame in store.get(episode.id).frames] == [None, None, None]
    assert len(list((tmp_path / '.deepgym' / 'traces').glob('*.jsonl'))) == 1
