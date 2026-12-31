"""Environment quality gate (``deepgym qa``).

Checks that an environment is fit to train on: its reference solution scores
1.0 every time, empty and stub solutions don't, the heuristic reward-hack attacks
fail, the env's own controls score as they say, (optionally) every mutant of the
reference fails, and (optionally) a model's pass rate is neither 0 nor 1.

Modules:
    checks: reference, determinism, empty/stub and reward-hack checks.
    controls: the answers an env folder ships that its verifier must pass or fail.
    mutants: mutation testing of the verifier with AST mutants of the reference.
    artifact_mutants: wrong versions of a data answer, of which artifact_sample takes 100 if
        there are more. mutants grades those of a JSON answer, and artifact_checks those of the
        files an episode writes.
    difficulty: pass@k / pass^k from an OpenAI-compatible model endpoint.
    report: QAReport model, per-environment JSON files, CLI table.
    gate: run_qa, which runs every check on one environment.
    trace_checks: check_trace, deterministic checks over one recorded episode (grader
        tampering, faked verdicts, suspicious success, no verdict, truncation).
    file_changes: which files an agent action changes, read from its text.
    forgeries: verdict forgeries in what an agent wrote.
"""

from deepgym.qa.baselines import settled_baseline, shortcut_baseline
from deepgym.qa.checks import replay_episode
from deepgym.qa.controls import shortcut_check
from deepgym.qa.difficulty import client_from_env
from deepgym.qa.gate import QAOptions, run_qa
from deepgym.qa.report import QACheck, QAReport, format_checks, format_table, write_report
from deepgym.qa.trace_checks import TraceFinding, check_trace

__all__ = [
    'QACheck',
    'QAOptions',
    'QAReport',
    'TraceFinding',
    'check_trace',
    'client_from_env',
    'format_checks',
    'format_table',
    'replay_episode',
    'run_qa',
    'settled_baseline',
    'shortcut_baseline',
    'shortcut_check',
    'write_report',
]
