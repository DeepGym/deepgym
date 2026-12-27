"""End-to-end example: load a real bug-fix task, score its upstream fix, read the result."""

from deepgym import DeepGym, load_environment

# A bug report from the history of more-itertools; the answer is a unified diff.
env = load_environment('oss_python_fixes/range_equality')
result = DeepGym(mode='local').run(env, model_output=env.reference_solution)

print(f'Score: {result.score}')
print(f'Passed: {result.passed}')
print(f'Time: {result.execution_time_ms:.0f}ms')
cases = result.cases or []
print(f'Cases passed: {sum(case.passed for case in cases)}/{len(cases)}')
