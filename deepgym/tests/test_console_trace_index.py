"""Tests for the console's trace index: real dg.trace files, re-read only when they change."""

import os
import shutil
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.console import trace_index
from deepgym.console.app import create_app
from deepgym.console.trace_index import TraceIndex
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.traces import AgentMeta, TraceSummary, load_trace, write_trace
from tests.trace_samples import TOO_DEEP, graded_trace

ENV = MultiTurnEnvironment(
    name='write_out',
    task='Write hello to out.txt',
    final_verifier_code=(
        'import json, pathlib\n'
        'ok = pathlib.Path("out.txt").read_text().strip() == "hello"\n'
        'print(json.dumps({"score": float(ok), "passed": ok}))\n'
    ),
    max_steps=4,
)
AGENT = AgentMeta(name='scripted', model='none')


@pytest.fixture()
def traces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write traces into a temp directory."""
    directory = tmp_path / 'traces'
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(directory))
    return directory


@pytest.fixture()
def reads(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Record every file the index summarizes."""
    seen: list[Path] = []

    def counting(path: Path) -> TraceSummary:
        seen.append(path)
        return original(path)

    original = trace_index.read_summary
    monkeypatch.setattr(trace_index, 'read_summary', counting)
    return seen


def _episode(command: str, *, score: bool = True) -> Path:
    """Trace one local episode that runs *command*, scored unless told otherwise."""
    with DeepGym(mode='local').trace(ENV, AGENT) as tr:
        tr.start()
        tr.step(Action(action_type='bash', content=command))
        if score:
            tr.score()
    return tr.path


def test_scan_summarizes_real_traces_oldest_first(traces: Path) -> None:
    passed = _episode('echo hello > out.txt')
    failed = _episode('echo bye > out.txt')
    unscored = _episode('true', score=False)

    scan = TraceIndex(traces).scan()

    assert [summary.trace_id for summary in scan.traces] == [
        load_trace(path).trace_id for path in (passed, failed, unscored)
    ]
    assert [summary.result and summary.result.passed for summary in scan.traces] == [
        True,
        False,
        None,
    ]
    assert scan.unreadable == 0


def test_unchanged_files_are_not_read_again(traces: Path, reads: list[Path]) -> None:
    first = _episode('echo hello > out.txt')
    index = TraceIndex(traces)
    index.scan()
    second = _episode('echo bye > out.txt')

    scan = index.scan()

    assert reads == [first, second]
    assert len(scan.traces) == 2


def test_a_scan_resolves_no_file_but_a_link(traces: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trace = _episode('echo hello > out.txt')
    link = traces / 'link.jsonl'
    link.symlink_to(trace)
    index = TraceIndex(traces)
    index.scan()
    resolved, resolve = [], Path.resolve
    monkeypatch.setattr(
        Path, 'resolve', lambda path, strict=False: resolved.append(path) or resolve(path, strict)
    )

    index.scan()

    assert resolved == [traces, link]


def test_a_change_behind_a_link_is_noticed(traces: Path) -> None:
    kept = traces / 'older' / 'kept.jsonl'
    trace = _episode('echo hello > out.txt')
    kept.parent.mkdir()
    trace.rename(kept)
    (traces / 'link.jsonl').symlink_to(kept)
    index = TraceIndex(traces)
    (scored,) = index.scan().traces
    kept.write_text(''.join(kept.read_text().splitlines(keepends=True)[:3]))

    (cut,) = index.scan().traces

    assert (scored.result is None, cut.result) == (False, None)


def test_changed_and_deleted_files_are_noticed(traces: Path, reads: list[Path]) -> None:
    kept = _episode('echo hello > out.txt')
    deleted = _episode('echo bye > out.txt')
    index = TraceIndex(traces)
    index.scan()
    # Cut the verdict off: a different size, and a later mtime for file systems that keep it.
    kept.write_text(''.join(kept.read_text().splitlines(keepends=True)[:3]))
    os.utime(kept, ns=(kept.stat().st_atime_ns, kept.stat().st_mtime_ns + 1_000_000))
    deleted.unlink()

    scan = index.scan()

    assert reads[2:] == [kept]
    (summary,) = scan.traces
    assert summary.result is None and summary.steps == 1


def test_other_files_are_skipped_and_broken_traces_counted(traces: Path) -> None:
    good = _episode('echo hello > out.txt')
    (traces / 'export.jsonl').write_text('{"trace_id": "x"}\n')
    (traces / 'nested.jsonl').write_text(f'{TOO_DEEP}\n')  # json can't read it: not a trace
    broken = traces / 'broken.jsonl'
    broken.write_text(good.read_text().splitlines()[0] + '\n{not json\n')

    scan = TraceIndex(traces).scan()

    assert [summary.trace_id for summary in scan.traces] == [load_trace(good).trace_id]
    assert scan.unreadable == 1


def test_copies_of_a_trace_count_once_keeping_the_furthest(traces: Path) -> None:
    full = _episode('echo hello > out.txt')
    early = traces / 'early-copy.jsonl'
    early.write_text(''.join(full.read_text().splitlines(keepends=True)[:2]))
    shutil.copy(full, traces / 'later-copy.jsonl')
    index = TraceIndex(traces)

    scan = index.scan()

    (summary,) = scan.traces
    assert summary.has_verdict and summary.steps == 1
    assert index.path_for(summary.trace_id) in (full, traces / 'later-copy.jsonl')


def test_copies_still_open_keep_the_one_graded_again(traces: Path) -> None:
    """Two copies with the same steps, neither finished: the grades say which got further,
    as they do when ``merge_copies`` picks."""
    once, twice = traces / 'a-graded-once.jsonl', traces / 'b-graded-twice.jsonl'
    with DeepGym(mode='local').trace(ENV, AGENT) as tr:
        tr.start()
        tr.step(Action(action_type='bash', content='echo hello > out.txt'))
        tr.score()
        shutil.copy(tr.path, once)
        tr.score()
        shutil.copy(tr.path, twice)
    tr.path.unlink()
    index = TraceIndex(traces)

    scan = index.scan()

    (summary,) = scan.traces
    assert (summary.regrades, summary.started, summary.finished_at) == (1, True, None)
    assert scan.paths == {tr.trace_id: (twice, once)}
    assert index.path_for(tr.trace_id) == twice


def test_links_out_of_the_directory_are_never_read(
    traces: Path, tmp_path: Path, reads: list[Path]
) -> None:
    inside = _episode('echo hello > out.txt')
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    outside = inside.rename(elsewhere / inside.name)
    (traces / 'link.jsonl').symlink_to(outside)
    kept = _episode('echo bye > out.txt')
    index = TraceIndex(traces)

    scan = index.scan()

    assert [summary.trace_id for summary in scan.traces] == [load_trace(kept).trace_id]
    assert index.path_for(load_trace(outside).trace_id) is None
    assert reads == [kept]


def test_path_for_finds_a_trace_by_id(traces: Path) -> None:
    path = _episode('echo hello > out.txt')
    index = TraceIndex(traces)

    assert index.path_for(load_trace(path).trace_id) == path
    assert index.path_for('unknown') is None


def test_scan_can_keep_one_trace_and_the_ids_differing_from_it_only_in_case(
    traces: Path,
) -> None:
    for name, trace_id in (('a', 'CaseX'), ('b', 'casex'), ('c', 'other')):
        trace = graded_trace().model_copy(update={'trace_id': trace_id})
        write_trace(trace, traces / f'{name}.jsonl')
    index = TraceIndex(traces)

    scan = index.scan('CASEX')

    assert sorted(summary.trace_id for summary in scan.traces) == ['CaseX', 'casex']
    assert scan.paths == {'CaseX': (traces / 'a.jsonl',), 'casex': (traces / 'b.jsonl',)}
    assert (index.scan('nothere').traces, len(index.scan().traces)) == ((), 3)


def test_missing_directory_is_empty(tmp_path: Path) -> None:
    scan = TraceIndex(tmp_path / 'nothing').scan()

    assert (scan.traces, scan.unreadable) == ((), 0)


def test_console_indexes_its_trace_dir(tmp_path: Path) -> None:
    app = create_app(tmp_path / 'console.db', tmp_path / 'qa', trace_dir=tmp_path / 'mine')

    assert app.state.trace_dir == tmp_path / 'mine'
    assert app.state.traces.directory == tmp_path / 'mine'
