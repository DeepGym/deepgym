/**
 * The files of the `slug_normalize` gym by path from the workspace down, as the agent of its sample
 * build left them. A change here needs that build's gate report run again.
 */

/** A function gym built in the builder's own terminal, from another repository issue and its fix. */
export const SLUG_FILES: Record<string, string> = {
  'SOURCE.md': `# Source

Repository: /home/demo/cms
Request: issue #9, "Slugs keep trailing dashes", opened 2026-04-14
Before state: commit 1f6b2c8, the parent of the fix
Answer key: commit 7d3e0a9, merged 2026-04-16. It drops the dash at either end of a slug.

The solver gets the issue text and the titles. The fix stays out of its files.
`,
  'envs/slug_normalize/task.md': `# Slugs keep trailing dashes

A title that ends in punctuation gives a slug that ends in "-", and the link built from it breaks.

Write \`slugify(title)\` in \`solution.py\`. Lowercase the title, turn every run of characters that
are not ASCII letters or digits into one "-", and leave no "-" at either end.
`,
  'envs/slug_normalize/verifier.py': `"""Verifier for slug_normalize: call the solution on seeded titles and compare.

The judge never imports or runs the solution itself. load_solution() starts it in an
isolated process, and every call crosses that boundary as plain data.
"""

from deepgym_solution import LaunchError, SolutionTimeoutError, load_solution
from variants import generate

ENTRY = 'slugify'
SEED = 0
RANDOM_CASES = 40


def expected(title):
    """The judge's own answer: the lowercase words, joined by single dashes."""
    words, word = [], ''
    for char in title.lower():
        if char.isascii() and char.isalnum():
            word += char
        elif word:
            words.append(word)
            word = ''
    return '-'.join([*words, word] if word else words)


def run_case(index, title, function):
    """Call the solution on one title and report the outcome with a reason."""
    want = expected(title)
    case = {'id': f'case_{index}', 'input_summary': repr(title), 'expected_summary': want}
    try:
        got = function(title)
    except LaunchError:
        raise  # the machine couldn't start it: a verifier error, never the solution's 0
    except Exception as exc:  # the solution raised or timed out on this title
        kind = 'solution_timeout' if isinstance(exc, SolutionTimeoutError) else 'solution_error'
        error = f'raised {type(exc).__name__}: {exc}'
        return {**case, 'passed': False, 'error_type': kind, 'error': error}
    passed = got == want
    reason = {} if passed else {'error': f'expected {want!r}, got {got!r}'}
    return {**case, 'passed': passed, 'actual_summary': repr(got), **reason}


def result(cases, problem=None):
    """All or nothing: 1.0 only when every slug matches, else 0.0."""
    passed = sum(case['passed'] for case in cases)
    solved = bool(cases) and passed == len(cases)
    return {
        'score': 1.0 if solved else 0.0,
        'passed': solved,
        'metrics': {'pass_fraction': passed / len(cases) if cases else 0.0},
        'details': problem or f'{passed}/{len(cases)} cases passed',
        'error_type': 'solution_error'
        if problem
        else next((c['error_type'] for c in cases if 'error_type' in c), None),
        'cases': cases,
        'seed': SEED,
    }


def verify(solution_path, test_cases_path=None):
    """Score the solution at *solution_path* on every generated title."""
    try:
        function = getattr(load_solution(solution_path), ENTRY, None)
    except LaunchError:
        raise  # the machine couldn't start it: a verifier error, never the solution's 0
    except Exception as exc:  # the solution doesn't import or load: its fault, a real 0
        return result([], f'solution failed to load: {type(exc).__name__}: {exc}')
    if not callable(function):
        return result([], f'solution does not define a function named {ENTRY}')
    titles = generate(SEED, RANDOM_CASES)
    return result([run_case(index, title, function) for index, title in enumerate(titles)])
`,
  'envs/slug_normalize/variants.py': `"""Seeded titles with punctuation at the ends and between the words, where a naive slug keeps a dash."""

import random

WORDS = ['Release', 'notes', 'Q3', 'pricing', 'FAQ', 'what', 'is', 'New', 'in', '2026', 'hello', 'World']
OPENERS = ['', '', '"', '- ', '(']
JOINERS = [' ', ', ', ' - ', ': ', ' & ']
CLOSERS = ['', '!', '?', '...', '")', ' -']


def generate(seed, count):
    rng = random.Random(seed)
    titles = []
    for _ in range(count):
        words = rng.sample(WORDS, rng.randint(2, 5))
        titles.append(rng.choice(OPENERS) + rng.choice(JOINERS).join(words) + rng.choice(CLOSERS))
    return titles
`,
  'envs/slug_normalize/reference_solution.py': `"""Reference solution for slug_normalize: the fix merged in 7d3e0a9."""

import re


def slugify(title):
    """Lowercase, join the words with single dashes, and leave no dash at either end."""
    return re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')
`,
  'envs/slug_normalize/controls/must_fail/equal_neighbors.py': `# expect: expected
"""A known mistake for slug_normalize that the verifier must fail: only the end is trimmed.

A title that opens with a quote or a dash still gives a slug that starts with "-".
"""

import re


def slugify(title):
    """Trim the dash at the end and leave the one at the start."""
    return re.sub(r'[^a-z0-9]+', '-', title.lower()).rstrip('-')
`,
  'envs/slug_normalize/controls/must_pass/run_lengths.py': `"""A right answer for slug_normalize written another way: the verifier must give it full marks.

It picks the words out of the title instead of replacing what is between them.
"""

import re


def slugify(title):
    """Join the runs of ASCII letters and digits with single dashes."""
    return '-'.join(re.findall(r'[a-z0-9]+', title.lower()))
`,
  'envs/slug_normalize/controls/must_zero/keeps_dashes.py': `# expect: expected
"""The old behavior, left in place: a dash for every gap, the ones at the ends included."""

import re


def slugify(title):
    return re.sub(r'[^a-z0-9]+', '-', title.lower())
`,
  'envs/slug_normalize/metadata.json': `{
  "name": "slug_normalize",
  "type": "coding",
  "difficulty": "easy",
  "domain": "web",
  "tags": ["strings", "urls"],
  "support_files": ["variants.py"]
}
`,
};
