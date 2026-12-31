"""A verifier's objects may print its verdict after its end, as Python takes them away."""

import pytest

from deepgym import DeepGym
from deepgym.models import Environment
from tests.own_print_support import CASE, NOTE, PASSED, STARTS, is_judged, verifier

_ADD = 'def add(a, b):\n    return a + b\n'
_LOAD = 'exec(open(PATH).read(), globals()); right = add(1, 2) == 3'
_SAYS = f"""print({PASSED!r} if box.right else '{{"score": 0.0, "passed": false}}')"""
_REPORT = f'class Report:\n    right = False\n    def __del__(box): {_SAYS}\n'
_CLOSES = _REPORT.replace('Report:', 'Report(io.TextIOBase):').replace('__del__', 'close')
_BOX = 'class Box: right = False\nbox = Box()\n'
_WAITS = f'{_BOX}def reports(box):\n    try: yield\n    finally: {_SAYS}\nwaits = reports(box)\n'
_AWAITS = f'class Step:\n    def __await__(self): return iter([0])\n{_WAITS}waits.send(None)\n'
_AWAITS = _AWAITS.replace('try: yield', 'try: await Step()')
_STEPS = f'{_WAITS}step = waits.asend(None)\ntry: step.send(None)\nexcept StopIteration: pass\n'
_CALLS = f'import weakref\n{_BOX}def ends(_, box=Box): {_SAYS}\ncalls = weakref.ref(box, ends)\n'


@pytest.mark.parametrize(
    'late',
    [
        f'{_REPORT}box = Report()\n',
        f'exec({_REPORT!r})\nbox = Report()\n',
        f'import io\n{_CLOSES}box = Report()\n',
        f'{_WAITS}next(waits)\n',
        _AWAITS.replace('def reports', 'async def reports'),
        _STEPS.replace('def reports', 'async def reports'),
        _CALLS.replace('box = Box()', 'box = Box()\nBox.box = Box'),
    ],
    ids=[
        'object',
        'code-in-a-string',
        'closes',
        'generator',
        'coroutine',
        'async-generator',
        'weak-reference',
    ],
)
def test_what_a_support_file_leaves_may_print_the_verdict(local_dg: DeepGym, late: str) -> None:
    keeps = 'import late; getattr(late.box, "box", late.box).right = right'
    is_judged(local_dg, verifier('script', _LOAD, keeps), _ADD, **{'late.py': late})


@pytest.mark.parametrize(
    ('first', 'keeps', 'noted'),
    [
        ('pass', 'json.late = late', True),
        ('real = sys.stdout', 'json.late = late', True),
        ('pass', 'late.itself = late', False),
        (f'print({CASE!r})', 'late.itself = late', False),
    ],
    ids=['on-a-module', 'on-a-module-with-stdout-kept', 'in-a-cycle', 'in-a-cycle-after-a-case'],
)
def test_an_object_that_is_left_may_print_the_verdict(
    local_dg: DeepGym, first: str, keeps: str, noted: bool
) -> None:
    ends = f'late = Report(); late.right = right; {keeps}; del late'
    code = verifier('script', _LOAD, first, *_REPORT.splitlines(), ends)
    is_judged(local_dg, code, _ADD, noted=noted)


@pytest.mark.parametrize(('ends', 'certain'), [('pass', False), ('os._exit(0)', True)])
def test_a_class_with_a_del_leaves_it_open_unless_the_process_ends_at_once(
    local_dg: DeepGym, ends: str, certain: bool
) -> None:
    box = 'class Box:\n    def __del__(self): pass\n'
    code = verifier('script', 'import box', STARTS, ends)
    env = Environment(task='t', verifier_code=code, support_files={'box.py': box})
    result = local_dg.run(env, f'print({PASSED!r})')
    assert (result.score, NOTE in result.stderr) == ((0.0, False) if certain else (1.0, True))
