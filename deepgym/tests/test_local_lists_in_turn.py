"""One run at a time looks up what its local sandbox shows and hides. Runs that started at once took
Python from each other at each question to the system: a batch of 16 took half as long again."""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from deepgym import judge
from deepgym.verifier_template import prepare_verifier


def test_one_run_at_a_time_looks_them_up(monkeypatch: pytest.MonkeyPatch) -> None:
    looking: list[str] = []
    met: list[int] = []

    def system_trees(kind: str) -> list[str]:
        looking.append(kind)
        time.sleep(0.01)
        met.append(len(looking))
        looking.pop()
        return []

    monkeypatch.setattr(judge, 'local_isolation_kind', lambda: 'bwrap')
    monkeypatch.setattr(judge, 'system_trees', system_trees)

    with ThreadPoolExecutor(8) as pool:
        lists = list(pool.map(lambda run: judge.local_isolation([f'/run/{run}']), range(8)))

    assert met == [1] * 8
    assert [made['read'][-1] for made in lists] == [f'/run/{run}' for run in range(8)]


@pytest.mark.parametrize('confined', [False, True])
def test_waiting_for_the_others_takes_nothing_from_a_run_s_limit(
    monkeypatch: pytest.MonkeyPatch, confined: bool
) -> None:
    """Of 240 right answers that started 48 at a time, 31 had too little of their limit left."""
    done: list[float] = []

    def local_isolation(expose: list[str], own: tuple[str, ...]) -> dict:
        time.sleep(0.01)
        done.append(time.time())
        return {'kind': 'none'}

    monkeypatch.setattr(judge, 'local_isolation_kind', lambda: 'bwrap')
    monkeypatch.setattr(judge, 'local_isolation', local_isolation)

    job = judge.JudgeJob(verifier='', solution='', timeout=3)
    with judge.local_judge(job, confined=confined) as (_, env, _):
        env |= json.loads(Path(env['DEEPGYM_ENV_FILE']).read_text())
        assert float(env['DEEPGYM_DEADLINE']) >= done[0] + 3
        assert env['DEEPGYM_LIMIT'] == '3'


def test_a_run_s_limit_starts_with_its_judge() -> None:
    """However long the machine took to start it: 0.2 s with 64 at once on 8 CPUs. A child that runs
    the same lines again does not start it anew."""
    says = """
import os, time
print(float(os.environ['DEEPGYM_DEADLINE']) - time.time(), 'DEEPGYM_LIMIT' in os.environ)
print(float(os.environ['DEEPGYM_DEADLINE']) - float(os.environ['DEEPGYM_BEGAN']))
"""
    env = {**os.environ, 'DEEPGYM_DEADLINE': '0', 'DEEPGYM_LIMIT': '500'}
    command = [sys.executable, '-c', prepare_verifier(says, 'script')]

    done = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
    left, limit_is_there, limit = done.stdout.split()

    assert 400 < float(left) <= 500 == round(float(limit), 3)
    assert limit_is_there == 'False'
