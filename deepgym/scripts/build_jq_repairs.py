"""Rebuild the jq repair pack from pinned public issue bodies, replies and attachments."""

import argparse
import gzip
import hashlib
import io
import json
import re
import shlex
import subprocess
import zipfile
from bisect import bisect_left
from pathlib import Path

from jq_repair_cases import case_plan, check_holdouts, control_measurements, evaluate, pretty
from jq_repair_mutations import mutations
from jq_repair_rejections import verify_indistinguishable

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / 'src/deepgym/envs/jq_repair'
SOURCES = Path(__file__).with_name('jq_repair_sources.json')
REPO = 'jqlang/jq'
VERIFIER = """from grade import grade


def verify(solution_path: str) -> dict:
    return grade(solution_path)
"""


def checked(data: bytes, sha256: str) -> bytes:
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f'upstream content changed (expected {sha256})')
    return data


def post(endpoint: str, digest: str) -> dict:
    data = json.loads(
        subprocess.check_output(['gh', 'api', '--cache', '1h', f'repos/{REPO}/{endpoint}'])
    )
    checked(data['body'].encode(), digest)
    return data


def capture(pattern: str, body: str, *, raw: bool = False) -> str:
    normalized = body.replace('\r\n', '\n')
    match = re.search(pattern, normalized, re.DOTALL)
    if not match:
        raise ValueError(f'source no longer matches {pattern!r}')
    if raw and normalized != body:
        # Map each normalized newline back to the original two-byte line ending.
        breaks = [m.start() - i for i, m in enumerate(re.finditer('\r\n', body))]
        start, end = match.span(1)
        return body[start + bisect_left(breaks, start) : end + bisect_left(breaks, end)].strip()
    return match[1].strip()


def read_input(spec: dict, body: str) -> str:
    text = capture(spec['input'], body, raw=True)
    if 'attachment_sha256' in spec:
        url = text.replace('http://', 'https://', 1).replace(
            'github.com/stedolan/jq/', 'github.com/jqlang/jq/'
        )
        download = subprocess.check_output(
            ['curl', '-fsSL', '--connect-timeout', '5', '--retry', '3', '--proto', '=https', url]
        )
        data = checked(download, spec['attachment_sha256'])
        if 'zip_member' in spec:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                data = archive.read(spec['zip_member'])
        elif text.endswith('.gz'):
            data = gzip.decompress(data)
        text = data.decode()
    return text


def project(source: str, paths: list, group: list[int]) -> str:
    """Retain the original containers and metadata around this partition's records."""
    kept = {tuple(paths[i][:end]) for i in group for end in range(1, len(paths[i]) + 1)}
    removed = set()
    for path in paths:
        for end in range(1, len(path) + 1):
            prefix = tuple(path[:end])
            if prefix not in kept:
                removed.add(prefix)
                break
    deleted = json.dumps(sorted(removed))
    (document,) = evaluate(f'delpaths({deleted})', source)
    return pretty(document)


def constant_filter(values: list) -> str:
    return ',\n'.join(json.dumps(value, ensure_ascii=False) for value in values) or 'empty'


def build(spec: dict) -> tuple[dict | None, dict[Path, str], dict]:
    number = spec['issue']
    issue = post(f'issues/{number}', spec['issue_sha256'])
    reply = post(f'issues/comments/{spec["comment"]}', spec['reply_sha256'])
    if reply['issue_url'] != issue['url'] or reply['created_at'] < issue['created_at']:
        raise ValueError(f'reply does not belong to issue {number}')
    body = issue['body']
    source = read_input(spec, body)
    attempt = capture(spec['wrong'], body).replace('| \n', '|\n')
    reference = capture(spec['fix'], reply['body']).replace('| \n', '|\n')
    if 'wrong_stages' in spec:
        stages = re.findall(spec['wrong_stages'], attempt)
        attempt = ' | '.join(f'({stage})' for stage in stages)
    if spec.get('shell_unquote'):
        attempt = shlex.split(attempt)[0]
        reference = shlex.split(reference)[0]
    if spec.get('wrong_quoting'):
        attempt = attempt.replace(r'\"', '"')
    if 'fixed_replaces' in spec:
        reference = attempt.replace(spec['fixed_replaces'], reference)
    full_output = evaluate(reference, source)
    paths = evaluate(spec['records'], source)
    if 'drop' in spec:
        controls = SOURCES.parent / 'jq_repair_rejections' / f'jq_{number}' / 'controls/must_fail'
        if 'rejection_control' in spec:
            shortcut = (controls / spec['rejection_control']).read_text()
            for stdin in [source, *(project(source, paths, [i]) for i in range(len(paths)))]:
                if evaluate(shortcut, stdin) != evaluate(reference, stdin):
                    raise ValueError(f'#{number}: the shortcut no longer reproduces this rejection')
        return None, {}, {'issue': number, 'status': 'dropped', 'reason': spec['drop']}
    if 'expected' in spec:
        expected_body = reply['body'] if spec.get('expected_from') == 'reply' else body
        expected = capture(spec['expected'], expected_body)
        if spec.get('expected_format') == 'lines':
            published = expected.splitlines()
        else:
            published = evaluate('.', expected)
        if published != full_output:
            raise ValueError(f'#{number}: reference disagrees with published output')
    generated = {
        f'generated/{key}': value for key, value in mutations(reference, json.loads(source)).items()
    }
    if not generated:
        raise ValueError(f'#{number}: no generated mutations')
    # Compile even the operators for a candidate later excluded by a rejection witness.
    evaluate('empty | (' + ','.join(f'({p}\n)' for p in generated.values()) + ')', 'null')
    shortcuts = {
        f'must_zero/{name}': program for name, program in spec.get('must_zero', {}).items()
    }
    for key in spec.get('designated_mutations', []):
        shortcuts[f'must_zero/{key}.jq'] = generated[f'generated/{key}']
    if rejection := spec.get('mutation_rejection'):
        witnesses = {key: (generated | shortcuts)[key] for key in rejection['witnesses']}
        reorder = rejection.get('reorder', False)
        tested = verify_indistinguishable(
            reference, list(witnesses.values()), source, paths, reorder=reorder
        )
        archive = SOURCES.parent / 'jq_repair_rejections' / f'jq_{number}' / 'controls'
        shortcuts['must_zero/sample_output.jq'] = constant_filter(full_output)
        return (
            None,
            {archive / name: program + '\n' for name, program in shortcuts.items()},
            {
                'issue': number,
                'status': 'dropped',
                'reason': 'no real-record split separates known wrong filters',
                'explanation': rejection['reason'],
                'orders_checked': 'all permutations' if reorder else 'source order',
                'witnesses': list(witnesses),
                'original_projections_checked': tested,
            },
        )
    required, cases, case_provenance = case_plan(spec, source, paths, reference, full_output)
    example, sample = required[-1]['input'], required[-1]['output']
    controls = {
        'must_fail/original.jq': attempt,
        'must_zero/sample_output.jq': constant_filter(sample),
        **shortcuts,
    }
    measurements = control_measurements(cases, required, controls | generated)
    check_holdouts(number, measurements)
    goal_body = body
    if 'goal_comment' in spec:
        goal_body = post(f'issues/comments/{spec["goal_comment"]}', spec['goal_sha256'])['body']
    goal = capture(spec['goal'], goal_body)
    if 'goal2' in spec:
        goal += '\n\n' + capture(spec['goal2'], body)
    prompt = (
        f'{goal}\n\nRepair this jq filter:\n\n```jq\n{attempt}\n```\n\n'
        f'Example records from the report:\n\n```json\n{example.rstrip()}\n```\n\n'
        'For that input, emit the following JSON values in order:\n\n```json\n'
        + ''.join(pretty(value) for value in sample)
        + '```\n\nSubmit only the filter for `jq -f`. '
        'The hidden case contains other records from the same report. '
        'The report example is required. Your score is the fraction of hidden cases passed.\n'
    )
    name = f'jq_{number}'
    entry = {
        'id': name,
        'name': issue['title'],
        'path': f'jq_repair/{name}',
        'difficulty': {'L1': 'easy', 'L2': 'easy', 'L3': 'medium', 'L4': 'hard'}[spec['level']],
        'family': 'jq-repair',
        'domain': 'cli',
        'tags': ['jq', spec['level']],
    }
    metadata = {
        'name': name,
        'difficulty': entry['difficulty'],
        'domain': 'cli',
        'tags': entry['tags'],
        'language': 'jq',
        'support_files': ['../grade.py', '../run_jq.py', 'cases.json'],
    }
    provenance = {
        'repo': REPO,
        'issue': issue['html_url'],
        'opened_at': issue['created_at'],
        'repo_commit_at_report': spec['repo_commit_at_report'],
        'fix_reply': reply['html_url'],
        'fix_author': reply['user']['login'],
        'answered_at': reply['created_at'],
        'issue_body_sha256': spec['issue_sha256'],
        'reply_body_sha256': spec['reply_sha256'],
    }
    if 'maintainer_comment' in spec:
        provenance['maintainer_reply'] = (
            f'{issue["html_url"]}#issuecomment-{spec["maintainer_comment"]}'
        )
    if 'goal_comment' in spec:
        provenance['clarification'] = f'{issue["html_url"]}#issuecomment-{spec["goal_comment"]}'
    if 'attachment_sha256' in spec:
        provenance['attachment'] = capture(spec['input'], body)
        provenance['attachment_sha256'] = spec['attachment_sha256']
    provenance.update(case_provenance)
    provenance['required_input_sha256'] = [
        hashlib.sha256(case['input'].encode()).hexdigest() for case in required
    ]
    files = {
        'task.md': prompt,
        'metadata.json': pretty(metadata),
        'verifier.py': VERIFIER,
        'provenance.json': pretty(provenance),
        'cases.json': pretty({'required': required, 'cases': cases}),
        'reference_solution.jq': reference + '\n',
        **{f'controls/{name}': program + '\n' for name, program in controls.items()},
    }
    return (
        entry,
        {PACK / name / rel: content for rel, content in files.items()},
        {
            'issue': number,
            'status': 'built',
            'required_cases': len(required),
            'hidden_cases': len(cases),
            'measurements': measurements,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='verify files without writing')
    args = parser.parse_args()
    manifest = json.loads(SOURCES.read_text())
    version = subprocess.check_output(['jq', '--version'], text=True).strip()
    if version.removesuffix('-apple') != f'jq-{manifest["jq_version"]}':
        raise SystemExit(f'build requires jq {manifest["jq_version"]}, found {version}')
    files = {}
    entries = []
    log = []
    for spec in manifest['tasks']:
        print(f'Building {REPO}#{spec["issue"]}', flush=True)
        entry, task_files, result = build(spec)
        if entry is not None:
            entries.append(entry)
        files.update(task_files)
        log.append(result)
    files[PACK / 'registry.json'] = pretty(entries)
    files[PACK / 'build_log.json'] = pretty(log)
    untested = (set(PACK.glob('*/controls/*/*')) | set(PACK.glob('*/task.md'))).difference(files)
    if untested:
        raise ValueError(f'tasks or controls missing from build: {sorted(untested)}')
    for path, content in files.items():
        if args.check:
            if path.read_bytes() != content.encode():
                raise SystemExit(f'generated file differs: {path}')
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode())
    print(f'Built {len(entries)} registered, {len(files)} generated files, {version}')


if __name__ == '__main__':
    main()
