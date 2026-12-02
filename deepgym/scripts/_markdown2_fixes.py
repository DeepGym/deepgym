"""Extract the ordinary tests from the pinned markdown2 unittest module."""

import ast
import doctest
import inspect
import json
import re
import runpy
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import patch

EXTRA_PINS = {
    'emoji': '2.14.1',
    'latex2mathml': '3.78.0',
    'pygments': '2.19.2',
    'wavedrom': '2.0.3.post3',
}


def _normalize_html(html: str) -> str:
    # Same email deobfuscation and line ending normalization as test/test_markdown2.py.
    def decode_entity(match: re.Match[str]) -> str:
        value = match[1]
        return chr(int(value[1:], 16) if value.startswith('x') else int(value))

    def decode_link(match: re.Match[str]) -> str:
        href, label = (
            re.sub(r'&#(x[0-9A-Fa-f]{2,3}|[0-9]{2,3});', decode_entity, part)
            for part in match.groups()
        )
        return f'<a href="{href}">{label}</a>'

    html = re.sub(r'<a href="(.*?&#.*?)">(.*?)</a>', decode_link, html).replace('\r\n', '\n')
    # A leaked placeholder hash uses a random per-process salt; keep its observation repeatable.
    return re.sub(r'md5-[0-9a-f]{32}', 'md5-salted', html)


def _api_examples(path: Path) -> tuple[str, list[str]]:
    # The doctest's setup statements and observed expressions run in the child.
    # Expected display strings stay in the fixture on the judge side.
    source = ['def _api():', '    results = []']
    expected = []
    for example in doctest.DocTestParser().get_examples(path.read_text(encoding='utf-8')):
        if example.want:
            expression = ast.parse(example.source, mode='eval').body
            source.append(f'    results.append(repr({ast.unparse(expression)}))')
            expected.append(example.want.removesuffix('\n'))
        else:
            source.extend('    ' + line for line in example.source.splitlines())
    return '\n'.join([*source, '    return results']), expected


def _exclusion(path: Path, tags: set[str], excluded_tags: set[str]) -> str | None:
    if 'knownfailure' in tags:
        return 'upstream knownfailure'
    if unavailable := tags & excluded_tags:
        return 'upstream optional dependency: ' + ', '.join(sorted(unavailable))
    return None


def _fixed_results(tree: Path, selected: list[str], revision: str) -> dict[str, str]:
    """Run the fixed renderer's native text assertions. Return only dispositions."""
    subprocess.run(
        ['git', '-C', tree, 'diff', '--quiet', revision, '--', 'lib/markdown2.py', 'test'],
        check=True,
    )
    check = """
import json, socket, sys, unittest
from pathlib import Path

def offline(event, args):
    launches = {'os.system', 'os.posix_spawn', 'os.fork', 'os.exec'}
    if event.startswith(('socket.', 'subprocess.')) or event in launches:
        raise PermissionError(event)

sys.addaudithook(offline)
try:
    socket.socket()
except PermissionError:
    pass
else:
    raise RuntimeError('Socket restriction inactive')
sys.path[:0] = ['lib', 'test']
import markdown2, test_markdown2
if Path(markdown2.__file__).resolve() != Path('lib/markdown2.py').resolve():
    raise RuntimeError('Wrong reference renderer')
classes = {c.__name__: c for c in test_markdown2.test_cases()}
results = {}
for name in json.load(sys.stdin):
    _, cls, method = name.split('.')
    result = unittest.TestResult()
    classes[cls](method).run(result)
    if result.errors or result.skipped:
        raise ValueError(f'{name} did not reach its assertions')
    results[name] = 'pass' if result.wasSuccessful() else 'fail'
print(json.dumps(results))
"""
    return json.loads(
        subprocess.check_output(
            [sys.executable, '-IBS', '-c', check], cwd=tree, input=json.dumps(selected), text=True
        )
    )


def extract_for(
    spec: dict, tree: Path, *, profile: Literal['stdlib', 'extras'] = 'stdlib'
) -> tuple[str, list[dict], dict]:
    test_dir = tree.resolve() / 'test'
    test_module = test_dir / 'test_markdown2.py'
    # The collector only needs to capture the inputs of the persistent Markdown test.
    recorder = SimpleNamespace(
        Markdown=lambda **kwargs: SimpleNamespace(
            convert=lambda text: SimpleNamespace(toc_html=text)
        ),
    )
    with patch.dict(sys.modules, markdown2=recorder):
        native = runpy.run_path(str(test_module))
        classes = list(native['test_cases']())
    known = {
        f'test_markdown2.{cls.__name__}.{name}': {'excluded': 'upstream knownfailure'}
        for cls in classes
        for name in unittest.defaultTestLoader.getTestCaseNames(cls)
        if 'knownfailure' in getattr(getattr(cls, name), 'tags', ())
    }
    revision = spec['fixes'][-1]
    run = [name for name in known if not name.endswith('.test_issue52_hang')]
    fixed = _fixed_results(tree, run, revision)
    for name, entry in known.items():
        entry['reference_result'] = fixed.get(name, 'not run: historical hang')
    tag_setup = ast.parse((test_dir / 'test.py').read_text(encoding='utf-8'))
    optional = set(
        next(
            ast.literal_eval(loop.iter)
            for loop in ast.walk(tag_setup)
            if isinstance(loop, ast.For)
            and isinstance(loop.target, ast.Name)
            and loop.target.id == 'extra_lib'
        )
    )
    if profile == 'stdlib':
        excluded_tags = optional
        prepare = f'for mod in {sorted(optional)!r}:\n    sys.modules[mod] = None\n'
    elif profile == 'extras':
        # The pinned Pygments is on the >=2.14 branch in each upstream test.py.
        excluded_tags = {'pygments<2.14'}
        if not any(
            isinstance(n, ast.Constant) and n.value in excluded_tags for n in ast.walk(tag_setup)
        ):
            raise ValueError('Unexpected upstream Pygments tag rules')
        prepare = (
            'from importlib.metadata import version\n'
            + f'for mod, pin in {EXTRA_PINS!r}.items():\n'
            + "    if version(mod) != pin:\n        raise RuntimeError(f'{mod} requires {pin}')\n"
        )
    else:
        raise ValueError(f'Unknown Markdown2 test profile {profile!r}')
    repros = set(spec['test_selectors'])
    changed = set(
        subprocess.check_output(
            [
                'git',
                '-C',
                tree,
                'diff',
                '--name-only',
                spec['base'],
                spec['fixes'][-1],
                '--',
                'test',
            ],
            text=True,
        ).splitlines()
    )
    cases = []
    inventory = {}
    option_code = {}
    api_source, api_expected = _api_examples(test_dir / 'api.doctests')
    for cls in classes:
        for method in unittest.defaultTestLoader.getTestCaseNames(cls):
            upstream_id = f'test_markdown2.{cls.__name__}.{method}'
            test = cls(method)
            entry = {'files': ['test/test_markdown2.py']}
            inventory[upstream_id] = entry
            key = upstream_id.removeprefix('test_markdown2.')
            if hasattr(cls, 'cases_dir'):
                callback = getattr(test, method)
                text_file, _, toc_file, metadata_file = callback.__defaults__
                path = Path(text_file)
                files = (
                    path.with_suffix(ext)
                    for ext in ('.text', '.html', '.opts', '.tags', '.toc_html', '.metadata')
                )
                entry['files'] += [
                    str(p.relative_to(test_dir.parent)) for p in files if p.is_file()
                ]
                reason = _exclusion(path, set(getattr(callback, 'tags', ())), excluded_tags)
                if reason == 'upstream knownfailure':
                    entry['reference_result'] = known[upstream_id]['reference_result']
                    if entry['reference_result'] == 'pass':
                        entry['upstream_tag'] = 'knownfailure'
                        reason = None
                if reason:
                    entry['excluded'] = reason
                    continue
                data = {'text': path.read_text(encoding='utf-8'), 'options': {}}
                options = path.with_suffix('.opts')
                if options.exists():
                    opts = options.read_text(encoding='utf-8')
                    try:
                        data['options'] = ast.literal_eval(opts)
                    except ValueError:
                        # Pinned link-pattern options contain compiled regexes and callbacks.
                        option_code[key] = opts.strip()
                        data['options_key'] = key
                expected = _normalize_html(path.with_suffix('.html').read_text(encoding='utf-8'))
                extra = {}
                if toc_file and (toc := Path(toc_file).read_text(encoding='utf-8')):
                    extra['toc_html'] = _normalize_html(toc)
                if metadata_file and (metadata := json.loads(Path(metadata_file).read_text())):
                    extra['metadata'] = metadata
                if extra:
                    data['attributes'] = list(extra)
                    expected = {'html': expected, **extra}
                if upstream_id in repros:
                    key = path.stem
            elif cls.__name__ == 'DocTestsTestCase' and method == 'test_api':
                entry['files'].append('test/api.doctests')
                data, expected = {'action': 'api'}, api_expected
            elif cls.__name__ == 'DirectTestCase' and method == 'test_slow_hr':
                entry['excluded'] = 'upstream pathological regex timing test'
                tokens = ast.parse(inspect.getsource(getattr(cls, method)).lstrip())
                clock_calls = [
                    n
                    for n in ast.walk(tokens)
                    if isinstance(n, ast.Call) and ast.unparse(n.func) == 'time.time'
                ]
                (threshold,) = [n for n in ast.walk(tokens) if isinstance(n, ast.Compare)]
                if len(clock_calls) != 2 or not isinstance(threshold.ops[0], ast.Lt):
                    raise ValueError('Unrecognized upstream timing assertion')
                entry['timing_assertion'] = {
                    'revision': revision,
                    'path': 'test/test_markdown2.py',
                    'method': upstream_id,
                    'line': getattr(cls, method).__code__.co_firstlineno,
                    'clock': 'time.time',
                    'comparison': '<',
                    'seconds': ast.literal_eval(threshold.comparators[0]),
                    'reason': (
                        'A near-match for a horizontal rule requires the historical parser to '
                        'reconsider separator matches before rejecting the line. The method '
                        'times rendering and the HTML assertion together; elapsed time also '
                        'depends on host load.'
                    ),
                }
                continue
            elif cls.__name__ == 'DirectTestCase' and method == 'test_toc_with_persistent_object':
                pairs = []
                test.assertEqual = lambda want, text: pairs.append((want, text))
                getattr(test, method)()
                data = {'action': 'persistent_toc', 'texts': [text for _, text in pairs]}
                expected = [want for want, _ in pairs]
            elif cls.__name__ == 'DirectTestCase':
                captured = []
                test._assertMarkdown = lambda text, html: captured.append((text, html))
                getattr(test, method)()
                ((text, html),) = captured
                data, expected = {'text': text, 'options': {}}, _normalize_html(html)
            else:
                raise ValueError(f'Unhandled upstream test {upstream_id}')
            entry['case_id'] = key
            case = {'id': key, 'input': data, 'expected': expected}
            if upstream_id in repros and changed.intersection(entry['files']):
                case['reported_input'] = True
            cases.append(case)

    patterns = '{\n' + ''.join(f'{key!r}: {source},\n' for key, source in option_code.items()) + '}'
    adapter = (
        'import re\nimport sys\n'
        + prepare
        + "sys.path.insert(0, 'lib')\nimport markdown2\n\n"
        + inspect.getsource(_normalize_html)
        + '\n'
        + api_source
        + '\n_OPTIONS = '
        + patterns
        + '\n\n'
        + """def observe(case):
    if case.get('action') == 'documents':
        observed = []
        for document in case['inputs']:
            try:
                observed.append(observe(document))
            except Exception as exc:
                observed.append({'raised': type(exc).__name__})
        return observed
    if case.get('action') == 'api':
        return _api()
    if case.get('action') == 'persistent_toc':
        parser = markdown2.Markdown(extras=['toc'])
        return [parser.convert(text).toc_html for text in case['texts']]
    options = _OPTIONS[case['options_key']] if 'options_key' in case else case['options']
    result = markdown2.markdown(case['text'], **options)
    html = _normalize_html(result)
    if 'attributes' not in case:
        return html
    observation = {'html': html}
    for key in case['attributes']:
        value = getattr(result, key)
        observation[key] = _normalize_html(value) if key == 'toc_html' else value
    return observation
"""
    )
    if repros - {key for key, entry in inventory.items() if 'case_id' in entry}:
        raise ValueError(f'Missing selected upstream regression: {spec["slug"]}')
    inputs = {'Makefile', 'test/test.py', 'test/testlib.py'}
    inputs.update(path for entry in inventory.values() for path in entry['files'])
    raw = subprocess.check_output(['git', '-C', tree, 'ls-tree', '-rz', 'HEAD', 'test', 'Makefile'])
    blobs = {
        path.decode(): description.split()[2].decode()
        for line in raw.split(b'\0')
        if line
        for description, path in [line.split(b'\t', 1)]
        if path.decode() in inputs
    }
    if blobs.keys() != inputs:
        raise ValueError(f'Missing upstream test blob in {spec["slug"]}')
    return (
        adapter,
        cases,
        {
            'profile': profile,
            'tests': inventory,
            'test_tree_blobs': blobs,
            'upstream_excluded_tags': ['knownfailure', *sorted(excluded_tags)],
        },
    )
