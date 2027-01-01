"""The imported problems that are too heavy for what a gym gives an answer by default: 30 seconds
for a run, 10 for one call, and the memory of a sandbox. A right answer could fail there."""

from __future__ import annotations

HEAVY_PROBLEMS = {
    'humaneval_plus/HumanEval_130': {'timeout': 60},
    'mbpp/MBPP_123': {'case_timeout': 20},
    'mbpp_plus/Mbpp_255': {'left_out_tests': [88, 89, 93, 99, 103]},
    'mbpp_plus/Mbpp_599': {'timeout': 120},
}
"""What goes into the metadata.json of each. A limit is about four times what the own answer took
on an idle machine. The tests are numbered from 0, as in a verifier's output. A right answer to
those left out is a list of 79,079 to 1,663,740 tuples. An answer can hand back 64 MiB at most,
and a sandbox has to hold it. No import measures any of this, so each one writes the same gym."""
