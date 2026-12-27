"""Run one input in several states of the code, and say what it prints in each.

This is the verifier of the runs that :mod:`deepgym.qa.answer_inputs` makes, so beside the standard
library it has only the judge runtime. The answer that it gets is JSON: ``input``, a script;
``states``, by name the files that differ from the code in ``code.zip.txt``, with their text; how
many ``runs`` each state gets, and the ``seconds`` that one of them may take.
"""

import base64
import io
import json
import os
import shutil
import tempfile
import zipfile

from deepgym_solution import SolutionError, SolutionTimeoutError, run_solution, solution_source

SCRIPT = 'deepgym_input.py'
"""Where the input lies: at the top of the code, which it imports from there."""
START = f"""
import os, runpy, sys
os.chdir('code')
sys.path[0], sys.argv = os.getcwd(), [{SCRIPT!r}]
runpy.run_path(os.path.abspath({SCRIPT!r}), run_name='__main__')
"""
"""Start it there. Its home and its temporary files are beside the code and not in it, as code can
treat its own folder in another way."""


def fill(folder, code, files):
    """Make ``code`` in *folder* a fresh copy of the *code*, with the text of *files* in it, and
    leave nothing else there of an earlier run."""
    shutil.rmtree(folder)
    code.extractall(os.path.join(folder, 'code'))
    for name, text in {'start.py': START, **{f'code/{k}': v for k, v in files.items()}}.items():
        with open(os.path.join(folder, name), 'w', encoding='utf-8', newline='') as handle:
            handle.write(text)


def run_once(folder, seconds):
    """What the input in *folder* prints, and whether it came to a good end."""
    # One seed for all, so that a set has the same order in each.
    env = {'PYTHONHASHSEED': '0'}
    try:
        run = run_solution(os.path.join(folder, 'start.py'), cwd=folder, env=env, timeout=seconds)
    except SolutionTimeoutError:
        return f'(no end after {seconds} seconds)', False
    except SolutionError as exc:
        return f'({exc})', False
    said = run.stdout.strip()
    if run.returncode:
        last = (run.stderr.strip().splitlines() or [''])[-1]
        said = f'{said}\n(exit {run.returncode}: {last})'.strip()
    return said.replace(os.path.realpath(folder), '.').replace(folder, '.'), run.returncode == 0


def printed(folder, code, files, runs, seconds):
    """What the input prints in the *code* with *files* in it, over so many *runs*. One that does
    not end gets a second run and no more: the machine can have stood still in the first."""
    first, hung = None, False
    for _ in range(runs):
        fill(folder, code, files)
        said = run_once(folder, seconds)
        first = first or said
        if said != first or hung:
            break
        hung = said[0].startswith('(no end after ')
    return {'text': first[0], 'ended': first[1], 'steady': said == first}


def verify(solution_path, test_cases_path=None):
    asked = json.loads(solution_source(solution_path))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'code.zip.txt')) as handle:
        code = zipfile.ZipFile(io.BytesIO(base64.b64decode(handle.read())))
    folder = tempfile.mkdtemp()  # The same path for all, since an input may print it.
    seen = {
        name: printed(
            folder, code, {**files, SCRIPT: asked['input']}, asked['runs'], asked['seconds']
        )
        for name, files in asked['states'].items()
    }
    return {'score': 1.0, 'passed': True, 'details': json.dumps(seen)}
