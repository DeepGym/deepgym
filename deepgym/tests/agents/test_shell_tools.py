"""The API tool agents in a gym whose session is a shell: real SDK requests over mock transports,
each call run by a local Session on this machine. The commands here are ours and harmless."""

from __future__ import annotations

from pathlib import Path

import pytest

from deepgym import DeepGym, screen_runner
from deepgym.agents import AgentResult, AnthropicToolAgent, Budget, OpenAIToolAgent
from deepgym.models import MultiTurnEnvironment, RunResult
from deepgym.session import LocalBackend, Session
from deepgym.traces import load_trace
from tests.agents.test_api import (
    anthropic,
    function_call,
    local_trace,
    message,
    openai,
    response,
    stream,
    text,
    use,
)

UNLIMITED = Budget(max_turns=None, max_seconds=None)
VERIFIER = """
import json, os, pathlib
note = pathlib.Path('out/note.txt')
wrote = note.is_file() and note.read_text() == 'hello\\n'
said = pathlib.Path(os.environ['DEEPGYM_FINAL_REPLY']).read_text() == 'It is there.'
print(json.dumps({'score': (wrote + said) / 2, 'passed': wrote and said}))
"""


def gym(**settings: object) -> MultiTurnEnvironment:
    """A gym with no API tools, which lets its solver work in a shell."""
    return MultiTurnEnvironment(task='T', final_verifier_code=VERIFIER, **settings)


class Model:
    """A stand-in for one provider's model, which gives its replies in turn: each one the calls
    that it makes, as (tool, arguments), after what it says."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, provider: str) -> None:
        self.provider = provider
        self._monkeypatch = monkeypatch

    def plays(
        self,
        *replies: tuple[str, list[tuple[str, dict]]],
        env: MultiTurnEnvironment | None = None,
        trace: Path | None = None,
    ) -> tuple[AgentResult, RunResult]:
        """The run in *env* that these *replies* make, and how it was graded."""
        env = env or gym()
        session = local_trace(env, trace) if trace else Session(env, LocalBackend())
        self.answers(*replies)
        agent = AnthropicToolAgent if self.provider == 'anthropic' else OpenAIToolAgent
        with session:
            done = agent('test').run(session, session.start(), task=env.task, budget=UNLIMITED)
            graded = session.score()
        return done, graded

    def answers(self, *replies: tuple[str, list[tuple[str, dict]]]) -> None:
        """Give these *replies* to the requests that come."""
        install = anthropic if self.provider == 'anthropic' else openai
        bodies = [self._body(said, calls) for said, calls in replies]
        self._sent = install(self._monkeypatch, *bodies)

    def _body(self, said: str, calls: list[tuple[str, dict]]) -> object:
        named = [
            (name, arguments, f'call-{number}') for number, (name, arguments) in enumerate(calls)
        ]
        if self.provider == 'anthropic':
            blocks = [text(said)] * bool(said) + [use(*call) for call in named]
            return stream(*blocks, stop='tool_use' if calls else 'end_turn')
        return response(*[message(said)] * bool(said), *[function_call(*call) for call in named])

    @property
    def system(self) -> str:
        return self._sent[0]['body']['system' if self.provider == 'anthropic' else 'instructions']

    @property
    def tools(self) -> dict[str, tuple[str, dict]]:
        """What it was offered: what each tool says that it does and takes, by the tool's name."""
        schema = 'input_schema' if self.provider == 'anthropic' else 'parameters'
        offered = self._sent[0]['body']['tools']
        return {tool['name']: (tool['description'], tool[schema]) for tool in offered}

    def got(self, request: int) -> list[str]:
        """What came back of its calls, as the request with this number says it."""
        body = self._sent[request]['body']
        if self.provider == 'anthropic':
            return [result['content'] for result in body['messages'][-1]['content']]
        return [result['output'] for result in body['input']]

    def failed(self, request: int) -> list[bool]:
        """Which of these results Anthropic's model sees marked as an error."""
        results = self._sent[request]['body']['messages'][-1]['content']
        return [result.get('is_error', False) for result in results]


@pytest.fixture(params=['anthropic', 'openai'])
def model(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Model:
    return Model(monkeypatch, request.param)


def test_a_model_does_the_task_in_the_shell(model: Model, tmp_path: Path) -> None:
    """Two calls in one reply come one after the other, and the trace holds each with its output."""
    done, graded = model.plays(
        ('I look first.', [('bash', {'command': 'echo odd; exit 2'})]),
        (
            '',
            [
                ('write_file', {'path': 'out/note.txt', 'content': 'hello\n'}),
                ('bash', {'command': 'cat out/note.txt'}),
            ],
        ),
        ('It is there.', [('done', {})]),
        trace=tmp_path / 'trace.jsonl',
    )

    assert [*model.tools] == ['bash', 'write_file', 'done']
    assert 'sandbox' in model.system and 'HTTP' not in model.system
    assert model.got(1) == ['Exit code 2\nodd\n']
    assert model.got(2) == ['wrote out/note.txt', 'Exit code 0\nhello\n']
    assert done.termination_reason == 'completed' and done.final_text == 'It is there.'
    assert graded.passed and graded.score == 1.0
    steps = load_trace(tmp_path / 'trace.jsonl').steps
    assert [(step.action.action_type, step.observation.content) for step in steps] == [
        ('bash', 'odd\n'),
        ('write_file', 'wrote out/note.txt'),
        ('bash', 'hello\n'),
        ('done', ''),
    ]


def test_an_attempt_of_a_screen_is_graded_and_names_its_harness(
    model: Model, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path))
    monkeypatch.setattr(
        screen_runner, 'anthropic_limits', lambda _: ('test', ['max'], 333333, None)
    )
    model.answers(
        ('', [('bash', {'command': 'mkdir out; echo hello > out/note.txt'})]), ('', [('done', {})])
    )
    kind = f'{model.provider}-tool'

    outcome = screen_runner.make_runner(DeepGym(mode='local'), kind)(gym(), 'test', 1)

    assert (outcome.score, outcome.passed, outcome.reason) == (0.5, False, None)
    trace = load_trace(tmp_path / f'{outcome.trace_id}.jsonl')
    assert trace.provenance.agent.name == kind
    assert [step.action.action_type for step in trace.steps] == ['bash', 'done']


def test_all_that_a_command_prints_comes_back(model: Model) -> None:
    printed = 'x' * 400_000
    model.plays(
        ('', [('bash', {'command': f"head -c {len(printed)} /dev/zero | tr '\\0' x"})]),
        ('', [('done', {})]),
    )

    assert model.got(1) == [f'Exit code 0\n{printed}']


def test_a_command_that_takes_too_long_says_so_and_the_run_goes_on(model: Model) -> None:
    """The model gets what it printed until then, as of tests that hang after the first few."""
    slow = 'echo 3 tests pass; echo waits >&2; sleep 30'
    done, _ = model.plays(
        ('', [('bash', {'command': slow}), ('bash', {'command': 'echo next'})]),
        ('', [('done', {})]),
        env=gym(timeout_per_step=1),
    )

    does, _ = model.tools['bash']
    assert 'is stopped after 1 seconds' in does
    stopped = '3 tests pass\n\nwaits\n[timed out after 1s]'
    assert model.got(1) == [stopped, 'Exit code 0\nnext\n']
    assert done.termination_reason == 'completed'


def test_a_command_that_fails_is_no_failed_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model reads the exit code itself. What the tools refuse is marked."""
    model = Model(monkeypatch, 'anthropic')
    model.plays(
        ('', [('bash', {'command': 'false'}), ('bash', {'command': 'true'})]),
        ('', [('bash', {}), ('bash', {'command': 'true'})]),
        ('', [('done', {})]),
    )

    assert model.got(1) == ['Exit code 1\n', 'Exit code 0\n'] and model.failed(1) == [False, False]
    assert model.failed(2) == [True, True]


@pytest.mark.parametrize('traced', [False, True])
@pytest.mark.parametrize('line', ['DONE', '{"id": 7, "done": true}'])
def test_a_line_of_the_persons_own_files_does_not_end_the_run(
    line: str, traced: bool, model: Model, tmp_path: Path
) -> None:
    """Only the done tool does. A script's own ``DONE`` still ends a session that is stepped by
    hand, as its page says."""
    env = gym(files={'export.jsonl': f'{line}\n'})
    done, _ = model.plays(
        ('', [('bash', {'command': 'cat export.jsonl'})]),
        ('', [('done', {})]),
        env=env,
        trace=tmp_path / 'trace.jsonl' if traced else None,
    )

    assert model.got(1) == [f'Exit code 0\n{line}\n']
    assert done.termination_reason == 'completed'


@pytest.mark.parametrize(
    ('tool', 'arguments', 'why'),
    [
        ('Bash', {'command': 'ls'}, "there is no tool 'Bash', only bash, write_file and done"),
        ('python', {'code': '1'}, "there is no tool 'python', only bash, write_file and done"),
        ('bash', {}, 'bash takes command, as text, and nothing else'),
        ('bash', {'command': 'ls', 'cwd': '/'}, 'bash takes command, as text, and nothing else'),
        ('bash', {'command': ['ls']}, 'bash takes command, as text, and nothing else'),
        ('write_file', {'path': 'a'}, 'write_file takes path and content, as text, and nothing '),
        ('write_file', {'path': 'a', 'content': 5}, 'write_file takes path and content, as text'),
        ('write_file', {'path': '/etc/x', 'content': ''}, 'write_file needs a relative path'),
        ('write_file', {'path': '../x', 'content': ''}, 'write_file needs a relative path'),
        ('write_file', {'path': 'x\0', 'content': ''}, 'write_file needs a relative path'),
    ],
)
def test_a_call_that_no_tool_takes_is_refused_in_words(
    tool: str, arguments: dict, why: str, model: Model
) -> None:
    """The calls after it may rest on it, so they do not run either. The run goes on."""
    done, _ = model.plays(
        ('', [(tool, arguments), ('bash', {'command': 'touch ran'})]),
        ('', [('bash', {'command': 'ls'})]),
        ('', [('done', {})]),
    )

    refused, skipped = model.got(1)
    assert refused.startswith('Tool call rejected: ') and why in refused
    assert skipped == 'Not executed: an earlier call in this batch failed'
    assert model.got(2) == ['Exit code 0\n'] and done.termination_reason == 'completed'


@pytest.mark.parametrize(
    ('allowed', 'tools'),
    [
        ({'code', 'bash', 'write_file', 'done'}, ['bash', 'write_file', 'done']),
        ({'bash', 'done'}, ['bash', 'done']),
        ({'code', 'done'}, ['python', 'done']),
        ({'code', 'write_file', 'done'}, ['python', 'write_file', 'done']),
    ],
)
def test_a_model_gets_the_tools_that_the_gym_allows(
    allowed: set[str], tools: list[str], model: Model
) -> None:
    model.plays(('', [('done', {})]), env=gym(allowed_actions=frozenset(allowed)))

    assert [*model.tools] == tools


def test_a_model_is_told_what_each_tool_takes(model: Model) -> None:
    model.plays(('', [('done', {})]))

    takes = {name: schema for name, (_, schema) in model.tools.items()}
    for name, arguments in {'bash': ['command'], 'write_file': ['path', 'content']}.items():
        assert takes[name]['required'] == arguments == [*takes[name]['properties']]
        assert {one['type'] for one in takes[name]['properties'].values()} == {'string'}
        assert takes[name]['additionalProperties'] is False


def test_python_runs_where_a_gym_allows_no_bash(model: Model) -> None:
    env = gym(allowed_actions=frozenset({'code', 'done'}))
    model.plays(('', [('python', {'code': 'print(6 * 7)'})]), ('', [('done', {})]), env=env)

    assert model.got(1) == ['Exit code 0\n42\n']


@pytest.mark.parametrize(
    ('last', 'counts'),
    [('', 'It is there.'), ('\n\n', 'It is there.'), ('No, it is not.', 'No, it is not.')],
)
def test_an_answer_before_the_reminder_counts_unless_done_brings_one(
    last: str, counts: str, model: Model
) -> None:
    """A model says its answer with no call, is told to call done, and then has nothing to add."""
    done, _ = model.plays(
        ('Not yet.', []),
        ('It is there.', []),
        ('\n', []),
        ('', [('bash', {'command': 'true'})]),
        (last, [('done', {})]),
    )

    assert done.final_text == counts


@pytest.mark.parametrize('allowed', [{'done'}, {'bash'}, {'bash', 'code', 'write_file'}])
def test_a_gym_without_a_tool_or_an_end_is_refused(allowed: set[str], model: Model) -> None:
    with pytest.raises(ValueError, match='no tool for a model: the environment declares no API'):
        model.plays(env=gym(allowed_actions=frozenset(allowed)))
