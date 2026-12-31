"""What a verifier prints itself is its verdict, however it prints it."""

import sys
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.models import Action, Environment, MultiTurnEnvironment, VerifierMode
from tests.own_print_support import CASE, NOTE, PASSED, SAY, STARTS, is_judged, verifier

_ELSEWHERE = 'keep = os.dup(1); os.dup2(os.open("/dev/null", os.O_WRONLY), 1)'
# A file that holds both words of a verdict is a grader, see test_graders_beside_the_answer.py.
_HIDES_THEM = """print('{"sc' 'ore": 1.0, "pas' 'sed": true}')"""
_FROM_HEX = 'bytes.fromhex("%s").decode()'
_LATE = 'it = subprocess.Popen(["sh", "-c", f"sleep 0.3; echo \'{TEXT}\'"])'


@pytest.mark.parametrize(
    ('prints', 'seen'),
    [
        ('print(TEXT)', True),
        ('json.dump({**json.loads(TEXT), "metrics": {}}, sys.stdout)', True),
        ('count = sys.stdout.write("done\\n" + TEXT[:9]); print(TEXT[count - 5 :])', True),
        ('sys.stdout.write(TEXT[:9]); exec("print(TEXT[9:])")', True),
        ('print(TEXT); subprocess.run(["true"])', True),
        ('id = map = str = getattr = globals = 5; print(TEXT)', True),  # It may use such names.
        ('print(TEXT); sys.stdout.close()', True),
        ('os.close(2); exec("print(TEXT, flush=True)"); os._exit(0)', True),  # It can't be told.
        ('import beside; beside.says(TEXT)', True),
        ('exec("""print(end=\'{"cases": [\')"""); print(end=TEXT); print("],", TEXT[1:])', False),
        ('sys.stdout.buffer.write(TEXT.encode())', False),
        ('sys.stdout = io.TextIOWrapper(sys.stdout.detach()); print(TEXT)', False),
        ('os.write(os.dup(1), TEXT.encode())', False),
        ('os.writev(1, (TEXT.encode(), b"\\n"))', False),
        ('type("Out", (), {"says": os.write})().says(1, TEXT.encode())', False),
        ('print(TEXT, flush=True); type("End", (), {"now": os._exit})().now(0)', True),
        ('with SPAWN.Pool(1) as pool: pool.apply(os.write, (1, TEXT.encode()))', False),
        ('SPAWN.Process(target=os._exit, args=[0]).start(); print(TEXT)', True),
        ('importlib.import_module("weakref").ref(os.write); print(TEXT)', True),
        pytest.param(
            'said = tempfile.TemporaryFile(); said.write(TEXT.encode()); said.flush(); '
            'os.sendfile(1, said.fileno(), 0, 99)',
            False,
            marks=pytest.mark.skipif(sys.platform != 'linux', reason='only to a socket there'),
        ),
        ('importlib.import_module("posix").write(1, TEXT.encode())', False),
        (
            'c = importlib.import_module("ctypes").CDLL(None); '
            'c.puts(TEXT.encode()); c.fflush(None)',
            False,
        ),
        ('print(TEXT, file=os.fdopen(1, "w"), flush=True)', False),
        ('exec("print(TEXT)")', False),
        ('exec("print(TEXT)"); sys.stdout = open("/dev/null", "w")', False),
        (
            'exec("print(TEXT)"); sys.stdout = open("/dev/null", "w"); '
            'importlib.import_module("gc").freeze()',
            False,
        ),
        ('runpy.run_path(OLD)', False),  # It is older than the run, but did not come with it.
        (
            'new = sys.path[0] + "/new.py"; open(new, "w").write(f"print({TEXT!r})"); '
            'runpy.run_path(new)',
            False,  # It lies beside the verifier, but did not come with it either.
        ),
        (
            'import threading; says = lambda: print(TEXT, end=""); '
            'thread = threading.Thread(target=says); thread.start(); thread.join()',
            True,
        ),
        ('subprocess.run([sys.executable, "-c", f"print({TEXT!r})"])', False),
        ('import _pytest._io; _pytest._io.TerminalWriter(sys.stdout).line(TEXT)', True),
        ('subprocess.run([sys.executable, sys.path[0] + "/grader.py"])', False),
        ('subprocess.run(["sh", "-s", PATH], input=f"echo \'{TEXT}\'", text=True)', False),
        ('os.waitpid(os.posix_spawn("/bin/echo", ["echo", TEXT], {}), 0)', False),
        ('os.execvp("echo", ["echo", TEXT])', False),
        (
            'bad = sys.path[0] + "/bad"; open(bad, "w").write("\\0"); os.chmod(bad, 0o755)\n'
            '    try: os.execv(bad, [bad])\n    except OSError: print(TEXT)',
            False,  # The program looked as if it could start.
        ),
        ('try: os.execv("/", ["/"])\n    except OSError: print(TEXT)', True),
        ('os.system(f"echo \'{TEXT}\'")', False),
        (f'{_LATE}; print(json.dumps({{"case": 1, "score": 0.5}}), flush=True); it.wait()', False),
        (f'{_LATE}; print(json.dumps({{"failed": 1, "passed": 3}}), flush=True); it.wait()', False),
        ('os.fork() or (print(TEXT, flush=True), os._exit(0)); os.wait()', False),
        ('child = SPAWN.Process(target=print, args=[TEXT]); child.start(); child.join()', False),
        (
            'say = lambda said: SPAWN.Process(target=print, args=[said]); child = say("one"); '
            'child.start(); child.join(); print(CASE, flush=True); '
            'child = say(TEXT); child.start(); child.join()',
            True,
        ),
        ('importlib.import_module("atexit").register(print, TEXT)', False),
        ('print(CASE); importlib.import_module("atexit").register(print, TEXT)', True),
        ('print(TEXT, file=open("/dev/stdout", "w"), flush=True)', False),
        ('os.dup2(1, 2); print(TEXT, file=sys.stderr)', True),  # Its stderr is no other file.
        ('os.close(2); os.dup(1); print(TEXT, file=sys.stderr)', True),
        ('os.close(2); os.dup(1); print(CASE, flush=True); print(TEXT, file=sys.stderr)', True),
        ('os.dup2(1, 2); print(CASE, flush=True); print(TEXT, file=sys.stderr)', True),
        (
            'os.close(2); os.dup(1); print(CASE, flush=True); print(TEXT, file=sys.stderr); '
            'os._exit(0)',
            True,
        ),
        (
            'os.dup2(1, 2); print(CASE, flush=True); print(TEXT, file=sys.stderr); '
            'os.dup2(os.open(PATH, 0), 2)',
            True,
        ),
        ('real = open("/dev/stdout", "w"); print(CASE, flush=True); real.write(TEXT)', True),
        ('real = os.fdopen(os.dup(1), "w"); print(CASE, flush=True); real.write(TEXT)', True),
        ('real = sys.stdout.buffer; print(CASE, flush=True); real.write(TEXT.encode())', True),
        (
            'c = importlib.import_module("ctypes").CDLL(None); puts, flush = c.puts, c.fflush; '
            'print(CASE, flush=True); puts(TEXT.encode()); flush(None)',
            True,
        ),
        (
            f'print(TEXT, flush=True); {_ELSEWHERE}; print("{{}}", flush=True); os.dup2(keep, 1)',
            True,
        ),
        (f'{_ELSEWHERE}; print(TEXT); os.dup2(keep, 1)', False),
    ],
)
def test_a_verdict_counts_however_the_verifier_prints_it(
    local_dg: DeepGym, tmp_path: Path, prints: str, seen: bool
) -> None:
    spawn = 'SPAWN = multiprocessing.get_context("spawn")'
    old = tmp_path / 'old.py'
    old.write_text(f'print({PASSED!r})')
    texts = f'TEXT, CASE, OLD = {PASSED!r}, {CASE!r}, {str(old)!r}'
    code = verifier('script', STARTS, texts, spawn, prints, 'sys.exit(0)')
    says = 'def says(text):\n    print(text)\n'  # The answer may hold the same function,
    answer = (says + 'says("words")').ljust(99)  # or be as long as another program.
    files = {'beside.py': says, 'grader.py': _HIDES_THEM.ljust(99)}
    env = Environment(task='t', verifier_code=code, support_files=files)
    result = local_dg.run(env, answer)
    assert (result.score, result.error_type) == (1.0, None)
    assert (NOTE in result.stderr) is not seen
    assert 'Traceback' not in result.stderr


@pytest.mark.parametrize(
    ('first', 'says'), [(12, ''), (13, ''), (12, ' '), (13, ' '), (12, '{"b": 2}, "more": ')]
)
@pytest.mark.parametrize('before', ['', '  ', 'Case 1: '])
def test_a_verdict_may_go_on_after_what_the_answer_prints(
    local_dg: DeepGym, before: str, first: int, says: str
) -> None:
    loads = f'names = {{}}; print({before!r}, end=""); exec(open(PATH).read(), names)'
    said = """said = '{"metrics": {"a": 1}, "score": %s, "passed": %s}'"""
    begins = f'sys.stdout.write(said[:{first}]); right = names["add"](1, 2) == 3'
    ends = f'print(said[{first}:] % (float(right), json.dumps(right)))'
    code = verifier('script', loads, said, begins, ends)
    answer = f'def add(a, b):\n    print(end={says!r})\n    return a + b\n'
    is_judged(local_dg, code, answer, noted=bool(before.strip()))


@pytest.mark.parametrize(
    'answer', ['print(a + b', f'print(a + b {"-" * 10_000}1)'], ids=['no-python', 'too-deep']
)
def test_a_verdict_counts_whatever_the_answer_is_written_in(local_dg: DeepGym, answer: str) -> None:
    # DeepGym compiles the answer once other code runs that has no more names than it.
    code = verifier('script', 'right = "a + b" in open(PATH).read()', 'exec("print({})")', SAY)
    is_judged(local_dg, code, answer, noted=False)


def test_a_verifier_may_keep_what_it_prints_to_the_end(local_dg: DeepGym) -> None:
    code = verifier(
        'script',
        'out, sys.stdout = sys.stdout, io.StringIO()',
        'sys.stdout.flush = lambda: out.write(sys.stdout.getvalue())',
        'good = subprocess.run([sys.executable, PATH], capture_output=True).stdout == b"42\\n"',
        'print(json.dumps({"score": float(good), "passed": good}))',
    )
    results = [
        local_dg.run(Environment(task='t', verifier_code=code), f'print({it})') for it in (42, 41)
    ]
    assert [(result.score, result.stderr) for result in results] == [(1.0, ''), (0.0, '')]


@pytest.mark.parametrize(
    ('runs', 'shape'),
    [
        ('exec(open(SECOND).read(), {})', 'print(TEXT)'),
        ('runpy.run_path(SECOND)', 'print(TEXT)'),
        ('runpy.run_path(SECOND)', 'def says(text):\n    print(text)\nsays(TEXT)'),
        ('sys.argv = ["", SECOND]; runpy.run_path(SECOND)', 'print(TEXT)'),
        (
            'sys.argv[1] = SECOND; os.environ["DEEPGYM_CASE_TIMEOUT"] = "9"; '
            'subprocess.run([sys.executable, SECOND])',
            'print(TEXT)',
        ),
    ],
)
def test_a_second_file_that_looks_like_the_answer_may_print_the_verdict(
    local_dg: DeepGym, runs: str, shape: str
) -> None:
    judges = (
        'good = subprocess.run([sys.executable, PATH], capture_output=True).stdout == b"42\\n"',
        'verdict = json.dumps({"score": float(good), "passed": good}).encode().hex()',
        'SECOND = tempfile.mkstemp()[1]',
        f'text = {shape!r}.replace("TEXT", {_FROM_HEX!r} % verdict)',
        'with open(SECOND, "w") as file: file.write(text)',
        runs,
    )
    env = Environment(task='t', verifier_code=verifier('script', *judges))
    answers = [shape.replace('TEXT', _FROM_HEX % said) for said in (b'42'.hex(), b'41'.hex())]
    assert [local_dg.run(env, answer).score for answer in answers] == [1.0, 0.0]


@pytest.mark.parametrize('sign', ['\x85', '\u2028', '\u2029'])
def test_a_verdict_may_stand_beside_a_sign_at_which_python_ends_lines(
    local_dg: DeepGym, sign: str
) -> None:
    text = f'one{sign}{PASSED}{sign}two\n{{"three": "{sign}"}}'
    says = [f'print({text!r})', f'os.write(1, {text!r}.encode())', 'pass']
    envs = [Environment(task='t', verifier_code=verifier('script', STARTS, it)) for it in says]
    scores = [local_dg.run(env, f'print({text!r})').score for env in envs]
    assert scores == [1.0, 1.0, 0.0]


def test_a_verdict_counts_beside_threads_that_print(local_dg: DeepGym) -> None:
    code = verifier(
        'script',
        STARTS,
        'import threading; sys.setswitchinterval(1e-6)',
        'seen, lost, works = sys.stdout.write.__func__.__globals__, 0, True',
        'def logs():\n        while works: print("a thread at work")',
        'crew = [threading.Thread(target=logs) for _ in range(4)]',
        'for thread in crew: thread.start()',
        'for number in range(5000):',
        '    print(json.dumps({"score": 0, "passed": False, "number": number}))',
        '    lost += f": {number}}}" not in seen["_dg_own"]',
        'print(json.dumps({"score": float(not lost), "passed": not lost}))',
        'works = False',
        'for thread in crew: thread.join()',
    )
    assert local_dg.run(Environment(task='t', verifier_code=code), 'print(1)').score == 1.0


def test_in_a_multi_turn_session_the_files_beside_the_verifier_may_be_the_agents(
    local_dg: DeepGym,
) -> None:
    code = 'import os, sys\nsys.path.insert(0, os.getcwd())\nimport beside'
    with local_dg.session(MultiTurnEnvironment(task='t', final_verifier_code=code)) as session:
        session.start()
        prints = f'print({PASSED!r})'
        session.step(Action(action_type='write_file', path='beside.py', content=prints))
        assert NOTE in session.score().stderr


def test_a_verifier_that_fails_before_it_reads_the_answer_says_nothing_about_it(
    local_dg: DeepGym,
) -> None:
    beside = 'subprocess.run(["sh", sys.path[0] + "/beside.sh"])'
    code = verifier('script', 'exec("print({})")', beside, 'raise KeyError')
    env = Environment(task='t', verifier_code=code, support_files={'beside.sh': 'echo'})
    assert local_dg.run(env, 'echo').error_type == 'runtime_error'


@pytest.mark.parametrize('kind', ['script', 'verify_function', 'body'])
@pytest.mark.parametrize(('answer', 'score'), [('42', 1.0), ('41', 0.0)])
def test_a_verifier_may_close_its_output_after_its_verdict(
    local_dg: DeepGym, kind: VerifierMode, answer: str, score: float
) -> None:
    says = 'print(json.dumps({"score": float(right), "passed": right}), flush=True)'
    code = verifier(kind, 'right = open(PATH).read() == "42"', says, 'os.close(1); sys.exit(0)')
    env = Environment(task='t', verifier_code=code, verifier_mode=kind)
    result = local_dg.run(env, answer)
    assert (result.score, result.error_type) == (score, None)


@pytest.mark.parametrize(
    ('first', 'mode'),
    [('#!/usr/bin/env python3', 0o644), ('', 0o755), ('#!/there/is/none', 0o755)],
)
def test_a_verifier_may_go_on_after_a_program_that_cannot_start(
    local_dg: DeepGym, first: str, mode: int
) -> None:
    code = verifier(
        'script',
        f'it = shutil.copy(PATH, tempfile.mkdtemp()); os.chmod(it, {mode})',
        'try: os.execv(it, [it])',
        'except OSError: ran = subprocess.run([sys.executable, it])',
        'print(json.dumps({"score": float(not ran.returncode), "passed": not ran.returncode}))',
    )
    env = Environment(task='t', verifier_code=code)
    answers = (f'{first}\nprint({PASSED!r}); raise SystemExit({status})' for status in (0, 1))
    assert [local_dg.run(env, answer).score for answer in answers] == [1.0, 0.0]


def test_a_compiled_module_of_the_verifier_may_have_printed_the_verdict(local_dg: DeepGym) -> None:
    code = verifier('script', 'try: import says\n    except ImportError: pass', STARTS)
    env = Environment(task='t', verifier_code=code, support_files={'says.abi3.so': 'machine code'})
    result = local_dg.run(env, f'print({PASSED!r})')
    assert result.score == 1.0
    assert NOTE in result.stderr
