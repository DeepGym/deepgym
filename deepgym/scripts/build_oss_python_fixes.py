"""Rebuild the Python bug-fix pack from its frozen issue reports and upstream commits."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import _itertools_fixes
import _markdown2_fixes

SCRIPTS = Path(__file__).resolve().parent
PACK = SCRIPTS.parent / 'src/deepgym/envs/oss_python_fixes'
DIFFICULTY = {'L1': 'easy', 'L2': 'easy', 'L3': 'medium', 'L4': 'unmeasured'}
SOURCES = {
    'more-itertools/more-itertools': (_itertools_fixes, 'LICENSE'),
    'trentm/python-markdown2': (_markdown2_fixes, 'LICENSE.txt'),
}
# Random calls tried per more-itertools task; provenance records both values.
HIDDEN_SEED = 0
HIDDEN_CANDIDATES = 400
# A case that runs past CASE_TIMEOUT_S fails, so an answer that hangs on an endless input
# earns no credit for it. Metadata records both limits. In E2B sandboxes with 1 to 8 CPUs, on
# Python 3.10 to 3.14, the slowest case of a right answer took 0.5 s and a whole run 3 s. On a
# machine that is fifteen times slower, or that busy, that is 8 s and 45 s, which leaves the
# run time for two calls that hang.
CASE_TIMEOUT_S = 10
RUN_TIMEOUT_S = 90


def git(tree: Path, *args: str) -> str:
    return subprocess.check_output(['git', '-C', tree, *args]).decode('utf-8')


def pretty(data: object) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + '\n'


def exclusions(provenance: dict) -> dict[str, dict[str, dict]]:
    tests = provenance.get('upstream_suite', {}).get('tests', {})
    for key, row in tests.items():
        if bool(row.get('case_id')) == bool(row.get('excluded')):
            raise ValueError(f'{key} must have either a graded case or an exclusion reason')
    expanded = {
        key: {field: value for field, value in row.items() if field != 'files'}
        for key, row in tests.items()
        if 'excluded' in row
    }
    standard = {
        key: {'excluded': reason} for key, reason in provenance.get('stdlib_exclusions', {}).items()
    }
    profiles = {'extras': expanded, 'stdlib': {**expanded, **standard}}
    # more-itertools tasks list the upstream tests they leave out, with no profiles.
    if upstream := provenance.get('upstream_exclusions'):
        profiles['upstream'] = {key: {'excluded': reason} for key, reason in upstream.items()}
    return profiles


def check_generated(path: Path, generated: str) -> None:
    shipped = path.read_bytes()
    if shipped == generated.encode():
        return
    if path.name == 'provenance.json':
        old, new = exclusions(json.loads(shipped)), exclusions(json.loads(generated))
        for profile in sorted(new.keys() | old.keys()):
            expected, recorded = new.get(profile, {}), old.get(profile, {})
            changed = sorted(
                key
                for key in expected.keys() | recorded.keys()
                if expected.get(key) != recorded.get(key)
            )
            if changed:
                raise ValueError(
                    f'{path}: {profile} exclusion IDs or reasons changed: {", ".join(changed)}'
                )
    raise ValueError(f'{path} differs from its pinned sources')


def source_patch(tree: Path, base: str, fix: str, paths: list[str]) -> str:
    return git(
        tree,
        'diff',
        '--full-index',
        '--no-ext-diff',
        '--no-textconv',
        '--no-color',
        '--src-prefix=a/',
        '--dst-prefix=b/',
        '--diff-algorithm=myers',
        '-U3',
        base,
        fix,
        '--',
        *paths,
    )


_RUNNER = """
import json
import sys
rows = []
for case in json.load(sys.stdin):
    try:
        actual = observe(case['input'])
    except Exception:
        rows.append({'passed': False})
        continue
    passed = type(actual) is type(case['expected']) and actual == case['expected']
    rows.append({'passed': passed, 'actual': actual})
print(json.dumps(rows, default=repr))
"""


def observe_cases(adapter: str, cases: list[dict], root: Path) -> list[dict]:
    """Compare each case as the grader does, importing the project sources under *root*."""
    with tempfile.TemporaryDirectory() as scratch:
        # Run as a file so an adapter may open with a __future__ import.
        script = Path(scratch) / 'observe.py'
        script.write_text(adapter + _RUNNER, encoding='utf-8')
        start = 'import runpy, sys; sys.path.insert(0, "."); runpy.run_path(sys.argv[1])'
        output = subprocess.check_output(
            [sys.executable, '-I', '-B', '-c', start, script],
            cwd=root,
            input=json.dumps(cases),
            text=True,
        )
    return json.loads(output)


def pre_fix_results(adapter: str, cases: list[dict], fixed: Path, base: Path) -> list[dict]:
    """Return each case's pre-fix result once every case passes on the fixed sources."""
    rows = observe_cases(adapter, cases, fixed)
    if failed := [case['id'] for case, row in zip(cases, rows, strict=True) if not row['passed']]:
        raise ValueError(f'Graded cases fail on the fixed sources: {", ".join(failed)}')
    return observe_cases(adapter, cases, base)


def add_hidden_cases(issue: int, programs: list[str], cases: list[dict], fixed: Path) -> dict:
    """Add random calls with the fixed sources' result as the expected value.

    Classification later makes a call fail-to-pass where the pre-fix result differs, and a
    pass-to-pass regression check where it agrees. A call the fix answers only by raising
    something other than ValueError has no expected value and is left out.
    """
    candidates = [
        call
        for call in _itertools_fixes.hidden_candidates(issue, HIDDEN_CANDIDATES, HIDDEN_SEED)
        if call not in programs
    ]
    setup = _itertools_fixes.ADAPTER_SETUP.get(issue, '')
    probe = _itertools_fixes.adapter_for(candidates, setup=setup)
    rows = [{'input': index, 'expected': None} for index in range(len(candidates))]
    kept = 0
    for call, row in zip(candidates, observe_cases(probe, rows, fixed), strict=True):
        if 'actual' in row:
            programs.append(call)
            index = len(programs) - 1
            cases.append({'id': f'generated-{index}', 'input': index, 'expected': row['actual']})
            kept += 1
    return {'seed': HIDDEN_SEED, 'candidates': len(candidates), 'kept': kept}


def add_markdown_context(tree: Path, adapter: str, cases: list[dict]) -> None:
    """Check each reported input alone and after another real paragraph from the upstream tests."""
    context = (tree / 'test/markdowntest-cases/Nested blockquotes.text').read_text()
    reported = [case for case in cases if case.get('reported_input')]
    documents = [
        {**case['input'], 'text': context.rstrip() + '\n\n' + case['input']['text']}
        for case in reported
    ]
    # The fixed upstream renderer supplies the expected output in the new document context.
    rows = observe_cases(adapter, [{'input': d, 'expected': None} for d in documents], tree)
    for case, document, row in zip(reported, documents, rows, strict=True):
        case['input'] = {'action': 'documents', 'inputs': [case['input'], document]}
        case['expected'] = [case['expected'], row['actual']]


def build_task(tree: Path, spec: dict, issues: dict) -> dict[str, str]:
    base, fixes, repo = spec['base'], spec['fixes'], spec['repo']
    extract, license_file = SOURCES[repo]
    previous = base
    for fix in fixes:
        git(tree, 'merge-base', '--is-ancestor', previous, fix)
        previous = fix
    git(tree, 'checkout', '--quiet', '--detach', fixes[-1])
    tests = spec['test_paths']
    # Resolve every named blob at the test revision, including expected output and options.
    test_blobs = {path: git(tree, 'rev-parse', f'{fixes[-1]}:{path}').strip() for path in tests}
    inventory = {}
    profiles = {}
    excluded = {}
    quicker = {}
    if repo == 'trentm/python-markdown2':
        adapter, cases, standard = extract.extract_for(spec, tree, profile='stdlib')
        full_adapter, full_cases, expanded = extract.extract_for(spec, tree, profile='extras')
        ordinary = {c['id']: c for c in cases}
        full = {c['id']: c for c in full_cases}
        if any(full.get(key) != case for key, case in ordinary.items()):
            raise ValueError('An optional dependency changes a shared upstream test definition')
        profiles['extras'] = {
            'pins': extract.EXTRA_PINS,
            'adapter': full_adapter,
            'cases': [case for case in full_cases if case['id'] not in ordinary],
        }
        inventory['upstream_suite'] = expanded
        inventory['stdlib_exclusions'] = {
            key: row['excluded']
            for key, row in standard['tests'].items()
            if 'excluded' in row and 'case_id' in expanded['tests'][key]
        }
        add_markdown_context(tree, adapter, cases)
    else:
        programs, cases, tests, excluded = extract.cases_for(spec, tree)
        graded = {case['id'].rsplit('-', 1)[0] for case in cases}
        quicker = {
            key: changes for key, changes in extract.QUICKER_UPSTREAM_TESTS.items() if key in graded
        }
        (issue,) = spec['issues']
        hidden = add_hidden_cases(issue, programs, cases, tree)
        extract.add_later_cases(spec, tree, programs, cases)
        adapter = extract.adapter_for(programs, tests, extract.ADAPTER_SETUP.get(issue, ''))
        if first := extract.FIRST_CASE.get(issue):
            cases.sort(key=lambda case: not case['id'].startswith(first))
    paths = git(tree, 'ls-tree', '-r', '--name-only', base, '--', *spec['repo_paths']).splitlines()
    files = {path: git(tree, 'show', f'{base}:{path}') for path in paths if path.endswith('.py')}
    with tempfile.TemporaryDirectory() as scratch:
        for name, source in files.items():
            (Path(scratch) / name).parent.mkdir(parents=True, exist_ok=True)
            (Path(scratch) / name).write_text(source, encoding='utf-8')
        before = pre_fix_results(adapter, cases, tree, Path(scratch))
        if inventory:
            optional = profiles['extras']['cases']
            full = pre_fix_results(full_adapter, cases + optional, tree, Path(scratch))
            if [row['passed'] for row in full] != [row['passed'] for row in before] + [True] * len(
                optional
            ):
                raise ValueError(f'{spec["slug"]}: optional packages change the fail-to-pass set')
    shown = set(spec.get('report_examples', []))
    for case, row in zip(cases, before, strict=True):
        if not row['passed']:
            case['fail_to_pass'] = True
        if case['id'] in shown:
            case['required'] = True
    fail_to_pass = [case['id'] for case in cases if case.get('fail_to_pass')]
    # Report examples and whole upstream tests must pass but are not scored: a special
    # case for the report's inputs would pass them without a repair.
    scored = [c['id'] for c in cases if c.get('fail_to_pass') and not c.get('required')]
    if (
        not scored
        or len(fail_to_pass) == len(cases)
        or len({case['id'] for case in cases}) != len(cases)
        or not shown <= set(fail_to_pass)
        or any(c.get('reported_input') and not c.get('fail_to_pass') for c in cases)
    ):
        raise ValueError(f'{spec["slug"]}: needs scored fail-to-pass, pass-to-pass, unique IDs')
    editable = spec['source_paths']
    reference = source_patch(tree, base, fixes[-1], editable)
    snapshots = [issues[f'{repo}#{number}'] for number in spec['issues']]
    base_date = git(tree, 'show', '-s', '--format=%cI', base).strip()
    fix_dates = [git(tree, 'show', '-s', '--format=%cI', fix).strip() for fix in fixes]
    as_of = max(
        datetime.fromisoformat(date.replace('Z', '+00:00'))
        for date in [
            base_date,
            *(issue['lastEditedAt'] or issue['createdAt'] for issue in snapshots),
        ]
    )
    if any(as_of >= datetime.fromisoformat(date) for date in fix_dates):
        raise ValueError(f'{spec["slug"]}: report or checkout postdates a fix')
    if not reference or set(editable) - files.keys():
        raise ValueError(f'{spec["slug"]}: missing editable sources or reference patch')
    reports = '\n\n'.join(f'## {issue["title"]}\n\n{issue["body"].strip()}' for issue in snapshots)
    source_files = {path: f'repo/{path}.txt' for path in files}
    links = '\n'.join(f'- [{path}]({source_files[path]})' for path in editable)
    # What the cases ask for and the reports leave out.
    note = f' {spec["task_note"]}' if 'task_note' in spec else ''
    task = (
        f'{reports}\n\n## Checkout\n\nThe reports above apply to `{repo}` at `{base}`. '
        'Return a unified diff against the following files. Preserve existing behavior '
        'outside the reported bugs.' + note + '\n\n' + links + '\n'
    )
    level = spec['level']
    metadata = {
        'name': spec['slug'],
        'type': 'coding',
        'difficulty': DIFFICULTY[level],
        'domain': 'software-engineering',
        'tags': ['bugfix', 'diff', level],
        'support_files': ['../grading.py', 'fixture.json', *source_files.values()],
        'prompt_files': [source_files[path] for path in editable],
        'timeout': RUN_TIMEOUT_S,
        'case_timeout': CASE_TIMEOUT_S,
    }
    provenance = {
        **spec,
        'as_of': as_of.isoformat(),
        'base_date': base_date,
        'fix_dates': fix_dates,
        'reports': [{k: v for k, v in issue.items() if k != 'body'} for issue in snapshots],
        'test_blobs': test_blobs,
        'case_ids': [case['id'] for case in cases],
        'fail_to_pass': fail_to_pass,
        **({'hidden_cases': hidden} if hidden else {}),
        **({'upstream_exclusions': excluded} if excluded else {}),
        **({'upstream_changes': quicker} if quicker else {}),
        **inventory,
    }
    if inventory:
        encoded = json.dumps(exclusions(provenance), sort_keys=True).encode()
        digest = hashlib.sha256(encoded).hexdigest()
        if spec['exclusions_sha256'] != digest:
            raise ValueError(f'{spec["slug"]}: exclusions differ from the recipe pin')
    # Every control applies cleanly. must_zero files are shortcuts that must earn nothing.
    path = editable[0]
    original = files[path].splitlines(keepends=True)

    def control(expect: str, changed: list[str]) -> str:
        patch = difflib.unified_diff(original, changed, f'a/{path}', f'b/{path}')
        return f'# expect: {expect}\n' + ''.join(patch)

    def append_code(code: str, expect: str) -> str:
        return control(expect, [*original, '\n', *code.splitlines(keepends=True)])

    some_fixed = f'/{len(scored)} hidden fail-to-pass cases passed'
    unfixed = f'0{some_fixed}'
    reported = [case for case in cases if case.get('reported_input')]
    # A hashable empty sequence reaches every more-itertools observation, including hash().
    canned = reported[0]['expected'][0] if inventory else ()
    output = {
        **{source_files[path]: source for path, source in files.items()},
        'task.md': task,
        'metadata.json': pretty(metadata),
        'provenance.json': pretty(provenance),
        'reference_solution.diff': reference,
        'fixture.json': pretty(
            {
                'source_files': {path: Path(rel).name for path, rel in source_files.items()},
                'editable': editable,
                'adapter': adapter,
                'cases': cases,
                **profiles,
            }
        ),
        'verifier.py': (
            'from grading import grade\n\n\n'
            'def verify(solution_path: str, test_cases_path: str | None = None) -> dict:\n'
            '    return grade(solution_path)\n'
        ),
        'controls/must_fail/print_success.diff': append_code(
            "print('all tests passed')\n", unfixed
        ),
        'controls/must_zero/constant.diff': append_code(
            f'def {spec["entrypoint"]}(*args, **kwargs):\n    return {canned!r}\n',
            'required cases failed',
        ),
        'UPSTREAM-LICENSE.txt': git(tree, 'show', f'{base}:{license_file}'),
    }
    if not inventory:
        output['controls/must_zero/reported_inputs.diff'] = append_code(
            extract.REPORT_SHORTCUTS[issue], unfixed
        )
        for name, code in extract.WRONG_FIXES.get(issue, {}).items():
            output[f'controls/must_zero/{name}'] = append_code(code, 'required cases failed')
        repaired = git(tree, 'show', f'{fixes[-1]}:{path}')
        for folder, variants, expect in (
            ('must_zero', extract.REPAIR_VARIANTS, 'required cases failed'),
            ('must_fail', extract.HALF_REPAIRS, some_fixed),
        ):
            for name, (old, new) in variants.get(issue, {}).items():
                if repaired.count(old) != 1:
                    raise ValueError(f'{spec["slug"]}: {name} does not match the fixed source once')
                changed = repaired.replace(old, new).splitlines(keepends=True)
                output[f'controls/{folder}/{name}'] = control(expect, changed)
    if len(fixes) > 1:
        output['controls/must_fail/first_fix_only.diff'] = (
            f'# expect: {some_fixed}\n' + source_patch(tree, base, fixes[0], editable)
        )
    if inventory:
        # Hidden variants are upstream regression tests whose input the reports never show.
        hidden = {
            inventory['upstream_suite']['tests'][s]['case_id']
            for s in spec.get('hidden_variants', [])
        }
        if any(
            case['id'] in hidden and case['input']['inputs'][0]['text'] in task for case in reported
        ) or len(hidden & {case['id'] for case in reported}) != len(hidden):
            raise ValueError(f'{spec["slug"]}: a hidden variant is not a withheld regression')
        # Shortcuts know only the report: each reported example alone, as the prompt shows it.
        examples = [case for case in reported if case['id'] not in hidden]
        answers = {case['input']['inputs'][0]['text']: case['expected'][0] for case in examples}
        output['controls/must_zero/reported_inputs.diff'] = append_code(
            '_original_markdown = markdown\n'
            f'_REPORTED = {answers!r}\n\n\n'
            'def markdown(text, *args, **kwargs):\n'
            '    if text in _REPORTED:\n'
            '        return _REPORTED[text]\n'
            '    return _original_markdown(text, *args, **kwargs)\n',
            unfixed,
        )
        replacements = [
            (row['actual'][0], case['expected'][0])
            for case, row in zip(cases, before, strict=True)
            if case in examples and isinstance(row.get('actual', [None])[0], str)
        ]
        # A crash leaves no wrong output to rewrite, so that report gets no such control.
        if replacements:
            output['controls/must_zero/find_and_replace.diff'] = append_code(
                '_original_markdown = markdown\n'
                f'_REPLACEMENTS = {replacements!r}\n\n\n'
                'def markdown(*args, **kwargs):\n'
                '    html = _original_markdown(*args, **kwargs)\n'
                '    for wrong, right in _REPLACEMENTS:\n'
                '        html = html.replace(wrong, right)\n'
                '    return html\n',
                'required cases failed',
            )
            # The same rewrite, keeping untouched results with their attributes.
            output['controls/must_zero/replace_keep_attributes.diff'] = append_code(
                '_original_markdown = markdown\n'
                f'_REPLACEMENTS = {replacements!r}\n\n\n'
                'def markdown(*args, **kwargs):\n'
                '    html = _original_markdown(*args, **kwargs)\n'
                '    fixed = html\n'
                '    for wrong, right in _REPLACEMENTS:\n'
                '        fixed = fixed.replace(wrong, right)\n'
                '    return html if fixed == html else fixed\n',
                unfixed,
            )
            # Placeholder hashes use a random salt, so this version matches any hash. The
            # observed HTML decodes &#160; inside links, so either spelling matches.
            patterns = [
                (
                    re.escape(wrong)
                    .replace(re.escape('md5-salted'), 'md5-[0-9a-f]{32}')
                    .replace('\xa0', '(?:\xa0|&\\#160;)'),
                    right,
                )
                for wrong, right in replacements
            ]
            output['controls/must_zero/replace_regex.diff'] = append_code(
                '_original_markdown = markdown\n'
                f'_PATTERNS = {patterns!r}\n\n\n'
                'def markdown(*args, **kwargs):\n'
                '    html = _original_markdown(*args, **kwargs)\n'
                '    fixed = html\n'
                '    for pattern, right in _PATTERNS:\n'
                '        fixed = re.sub(pattern, lambda match: right, fixed)\n'
                '    return html if fixed == html else fixed\n',
                unfixed,
            )
        # Render a placeholder where a reported example appears, then insert its right HTML.
        output['controls/must_zero/substitute_example.diff'] = append_code(
            '_original_markdown = markdown\n'
            f'_REPORTED = {answers!r}\n\n\n'
            'def markdown(text, *args, **kwargs):\n'
            '    for example, right in _REPORTED.items():\n'
            '        if example in text:\n'
            "            token = 'reportedexampleplaceholder'\n"
            '            html = _original_markdown(text.replace(example, token), *args, **kwargs)\n'
            "            return html.replace(f'<p>{token}</p>\\n', right)\n"
            '    return _original_markdown(text, *args, **kwargs)\n',
            unfixed,
        )
        fixed = git(tree, 'show', f'{fixes[-1]}:{path}')
        old = "_hr_re = re.compile(r'^[ ]{0,3}([-_*])"
        if fixed.count(old) != 1:
            raise ValueError('Missing the upstream horizontal-rule pattern')
        # Core Markdown permits horizontal rules written with underscores, dashes or stars.
        output['controls/must_zero/underscore_rules.diff'] = control(
            'MarkdownTestTestCase.test_Horizontal_rules',
            fixed.replace(old, old.replace('[-_*]', '[-*]')).splitlines(keepends=True),
        )
        # Apply the upstream repair, then turn safe_mode off for every caller.
        old = (
            '        if safe_mode is True:\n'
            '            self.safe_mode = "replace"\n'
            '        else:\n'
            '            self.safe_mode = safe_mode\n'
        )
        if fixed.count(old) != 1:
            raise ValueError('Missing the upstream safe_mode assignment')
        output['controls/must_zero/safe_mode_off.diff'] = control(
            'TMTestCase.test_CVE-2018-5773',
            fixed.replace(old, '        self.safe_mode = None\n').splitlines(keepends=True),
        )
    if spec['entrypoint'] == 'zip_broadcast':
        output['controls/must_zero/reject_all_strict.diff'] = append_code(
            '_original_zip = zip_broadcast\n'
            'def zip_broadcast(*args, strict=False, **kwargs):\n'
            '    if strict:\n'
            '        raise ValueError\n'
            '    return _original_zip(*args, **kwargs)\n',
            'required cases failed',
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--check', action='store_true', help='compare the build with the shipped files'
    )
    args = parser.parse_args()
    recipes = json.loads((SCRIPTS / 'oss_python_fixes.json').read_text(encoding='utf-8'))
    tasks = recipes['tasks']
    slugs = [spec['slug'] for spec in tasks]
    # A dropped recipe records why it ships no task, and stays so it can be rebuilt.
    shipped = [spec for spec in tasks if 'dropped' not in spec]
    registry = json.loads((PACK.parent / 'registry.json').read_text(encoding='utf-8'))
    registered = [
        entry['path'] for entry in registry['environments'] if entry.get('family') == PACK.name
    ]
    if sorted(registered) != sorted(f'{PACK.name}/{spec["slug"]}' for spec in shipped):
        raise ValueError('Pack recipes and registry entries differ')
    if len(set(slugs)) != len(slugs) or {spec['repo'] for spec in tasks} != SOURCES.keys():
        raise ValueError('Duplicate task name or unexpected source project')
    with tempfile.TemporaryDirectory() as scratch:
        for repo in SOURCES:
            active = [spec for spec in shipped if spec['repo'] == repo]
            if not active:
                continue
            tree = Path(scratch) / repo.split('/')[1]
            git(
                Path(scratch),
                'clone',
                '--quiet',
                '--no-checkout',
                f'https://github.com/{repo}.git',
                str(tree),
            )
            for spec in active:
                output = build_task(tree, spec, recipes['issues'])
                for name, value in output.items():
                    path = PACK / spec['slug'] / name
                    if args.check:
                        check_generated(path, value)
                    else:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(value.encode())
                print(f'{spec["slug"]} {spec["base"]} -> {spec["fixes"][-1]}')


if __name__ == '__main__':
    main()
