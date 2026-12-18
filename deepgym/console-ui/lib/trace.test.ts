import { expect, test } from 'bun:test';
import type { JsonValue } from '@/lib/types';
import { action, detail, reply, STEPS, step, UNJUDGED } from '@/test/traces';
import {
  failedSteps,
  fileHistory,
  fileTree,
  folderIds,
  logSections,
  nextFailedStep,
  noVerdictHint,
  noVerdictReason,
  screenFrames,
  screenshotPath,
  stepFailure,
  stepReplies,
  writeAt,
} from './trace';

test('a step fails on its error, a rejection or a non-zero exit code', () => {
  expect(stepFailure(step(1))).toBeNull();
  expect(stepFailure(step(1, { error: 'SandboxError: gone' }))).toBe('SandboxError: gone');
  expect(stepFailure(step(1, { applied: false }))).toBe('The session rejected this action');
  expect(stepFailure(step(1, { exit_code: 2 }))).toBe('Exited with code 2');
});

test("every action a reply led to has the model's message, and a step with none recorded has null", () => {
  // Steps 1 and 2 came from one reply, recorded on step 1 after the system and user messages.
  expect(stepReplies(detail('t').trace)).toEqual([
    'Making the file.',
    'Making the file.',
    'Revising the plan.',
    'done',
  ]);
  // A desktop agent that recorded no messages: nothing is made up for its steps.
  expect(stepReplies(detail('bare', {}, [step(1), step(2)]).trace)).toEqual([null, null]);

  // The model's last message at the step is the one that led to the action, read without the
  // blank lines around it. What the system or the user said is never passed off as the model's.
  const [first] = reply('A first try.');
  const user = { ...first, role: 'user' as const, content: 'Use a tool.' };
  const talk = [
    step(1, { messages: [first, user, ...reply('\n\nSaving the file.\n')] }),
    step(2, { messages: [user] }),
  ];
  expect(stepReplies(detail('talk', {}, talk).trace)).toEqual(['Saving the file.', null]);
});

test("a reply an API agent recorded as the provider's JSON reads as the model's text alone", () => {
  // What `episode.say('assistant', response)` records: the whole response, ids and tool calls too.
  const anthropic = {
    id: 'msg_01',
    type: 'message',
    role: 'assistant',
    content: [
      { type: 'thinking', thinking: 'The file is missing.', signature: 'sig' },
      { type: 'text', text: 'Making the file.' },
      { type: 'tool_use', id: 'toolu_1', name: 'bash', input: { command: 'touch out.txt' } },
      { type: 'text', text: 'Then checking it.' },
    ],
    stop_reason: 'tool_use',
    usage: { input_tokens: 12, output_tokens: 30 },
  };
  const openai = {
    id: 'resp_01',
    output: [
      { type: 'reasoning', summary: [] },
      { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'Listing the folder.' }] },
      { type: 'function_call', call_id: 'call_1', name: 'bash', arguments: '{"command": "ls"}' },
    ],
  };
  const calls = {
    id: 'resp_02',
    output: [{ type: 'function_call', call_id: 'c', name: 'bash', arguments: '{}' }],
  };
  const said = (payload: object) =>
    stepReplies(detail('api', {}, [step(1, { messages: reply(JSON.stringify(payload)) })]).trace)[0];

  expect(said(anthropic)).toBe('Making the file.\nThen checking it.');
  expect(said(openai)).toBe('Listing the folder.');
  // A reply of tool calls alone said nothing in words: it is a reply, with no text, never its JSON.
  expect(said(calls)).toBe('');
});

test('file writes group by path, each diffed against the last applied write before it', () => {
  const rejected = step(5, {
    action: action({ action_type: 'write_file', path: 'notes/plan.md', content: 'bad' }),
    applied: false,
  });
  const after = step(6, {
    action: action({ action_type: 'write_file', path: 'notes/plan.md', content: 'three' }),
  });
  const [plan] = fileHistory([...STEPS, rejected, after]);

  expect(plan.path).toBe('notes/plan.md');
  expect(plan.writes.map(({ step, before, applied }) => [step, before, applied])).toEqual([
    [2, null, true],
    [3, 'step one', true],
    [5, 'step two', false],
    [6, 'step two', true],
  ]);
  // A step's own write shows at it, even rejected; otherwise the last applied write so far.
  expect(writeAt(plan.writes, 1)).toBeNull();
  expect(writeAt(plan.writes, 4)?.step).toBe(3);
  expect(writeAt(plan.writes, 5)?.step).toBe(5);
});

test('written files nest into folders in the order first written', () => {
  const write = (index: number, path: string) =>
    step(index, { action: action({ action_type: 'write_file', path, content: '' }) });
  const tree = fileTree(fileHistory([write(1, 'src/a/x.py'), write(2, 'README.md'), write(3, 'src/b.py')]));

  expect(tree.map((node) => node.id)).toEqual(['src/', 'README.md']);
  expect(tree[0].children.map((node) => node.id)).toEqual(['src/a/', 'src/b.py']);
  expect(tree[0].children[0].children[0].history?.path).toBe('src/a/x.py');
  expect(folderIds(tree)).toEqual(['src/', 'src/a/']);
});

test('screen frames are the initial observation and each step that has a screenshot', () => {
  const trace = detail('t').trace;
  expect(screenFrames(trace)).toEqual([]);
  const shot = (index: number) => ({
    content: '',
    step: index,
    done: false,
    screenshot: `/s/${index}`,
    metadata: null,
  });
  const shown = {
    ...trace,
    initial_observation: shot(0),
    steps: STEPS.map((item, i) => ({ ...item, observation: i === 1 ? shot(2) : item.observation })),
  };
  expect(screenFrames(shown)).toEqual([0, 2]);
  // A screenshot's path is the trace's own URL for it, less the "/api" apiFetch adds.
  expect(screenshotPath({ ...shown, initial_observation: { ...shot(0), screenshot: '/api/s/0' } }, 0)).toBe(
    '/s/0',
  );
  expect(screenshotPath(shown, 1)).toBeNull();
});

test('a trace without a verdict says why, never calls it failed, and never claims a crash it cannot see', () => {
  expect(noVerdictHint(detail('t'))).toBeNull();
  expect(noVerdictHint(detail('t', { verdict: 'fail', passed: false, score: 0 }))).toBeNull();
  const unjudged = noVerdictHint(detail('t', UNJUDGED));
  // The type names what failed; the sentence blames no part the type does not name.
  expect(unjudged).toBe('No verdict (provider_error): the episode was not judged, so there is no score');
  const running = detail('t', { ...UNJUDGED, status: 'incomplete', error_type: null, finished_at: null });
  expect(noVerdictHint(running)).toStartWith('No end event yet: the episode is still running, or');
  expect(noVerdictHint(running)).not.toContain('crashed');
  expect(noVerdictHint({ ...running, finished_at: '2026-10-01T12:00:04Z' })).toStartWith('Not scored:');
});

test('under a "No verdict" label and the error type, the reason is what the result said of it', () => {
  expect(noVerdictReason(detail('t'), 'all good')).toBeNull();
  const unjudged = detail('t', UNJUDGED);
  expect(noVerdictReason(unjudged, 'model unreachable: HTTP 503')).toBe('model unreachable: HTTP 503');
  // A result that said nothing gets the stock account, and the label is not repeated.
  expect(noVerdictReason(unjudged, ' ')).toBe('the episode was not judged, so there is no score');
  // A verifier can print pages: the first line stands for them, and the rest is counted, not dropped.
  const printed =
    '\nTraceback (most recent call last):\r\n  File "verifier.py", line 3\n\nValueError: no rows\n';
  expect(noVerdictReason(unjudged, printed)).toBe(
    'Traceback (most recent call last): (3 more lines on the Grade tab)',
  );
  expect(noVerdictReason(unjudged, 'model unreachable\nHTTP 503')).toEndWith(
    '(1 more line on the Grade tab)',
  );
  // One line can be a page too (a provider's error): its first 100 characters, and the count of the rest.
  expect(noVerdictReason(unjudged, 'x'.repeat(100))).toBe('x'.repeat(100));
  expect(noVerdictReason(unjudged, 'x'.repeat(101))).toBe(
    `${'x'.repeat(100)}... (1 more character on the Grade tab)`,
  );
  expect(noVerdictReason(unjudged, `${'x'.repeat(540)}\nmore\nlines`)).toBe(
    `${'x'.repeat(100)}... (440 more characters and 2 more lines on the Grade tab)`,
  );
  // A character of two code units at the cut stays whole.
  expect(noVerdictReason(unjudged, `${'x'.repeat(99)}😀y`)).toStartWith(
    `${'x'.repeat(99)}😀... (1 more character`,
  );
  const running = { ...unjudged, status: 'incomplete' as const, error_type: null, finished_at: null };
  expect(noVerdictReason(running, 'ignored')).toBe(noVerdictHint(running));
});

test('logs hold every error, verifier output, step verifier result, CLI event and extra metadata in full', () => {
  const long = 'x'.repeat(50_000);
  const trace = {
    ...detail('t', { error: 'RuntimeError: policy crashed' }).trace,
    steps: [
      step(1, {
        error: long,
        step_verifier: { score: 0.5 },
        action: action({ action_type: 'cli', content: 'claude -p hi', events: [{ type: 'tool_use' }] }),
        observation: {
          content: '',
          step: 1,
          done: false,
          screenshot: null,
          metadata: { exit_code: 0, url: '/x' },
        },
      }),
      step(2),
    ],
  };

  const sections = logSections(trace);

  expect(sections.map((section) => section.title)).toEqual([
    'episode error',
    'final verifier output',
    'step 1 error',
    'step 1 step verifier',
    'step 1 cli events',
    'step 1 observation metadata',
  ]);
  expect(sections[2].text).toBe(long);
  expect(sections[4].text).toBe('{"type":"tool_use"}');
  expect(JSON.parse(sections[5].text)).toEqual({ url: '/x' });
});

test("the Logs tab leaves out what only the provider can read in Claude Code's events", () => {
  const event: Record<string, JsonValue> = {
    type: 'assistant',
    message: {
      content: [
        { type: 'thinking', thinking: 'Hm.', signature: 'Zx9sig' },
        { type: 'redacted_thinking', data: 'Rd7data' },
      ],
    },
  };
  const trace = {
    ...detail('t').trace,
    steps: [step(1, { action: action({ action_type: 'cli', content: 'claude -p hi', events: [event] }) })],
  };

  const events = logSections(trace).find((section) => section.title === 'step 1 cli events')?.text;

  expect(events).toContain('"signature":"(left out)"');
  expect(events).toContain('"data":"(left out)"');
  expect(events).not.toMatch(/Zx9sig|Rd7data/);
});

test('a trace with no end event logs no episode error: the reader only guesses that its process died', () => {
  const { trace } = detail('live', {
    finished_at: null,
    error: 'trace ended before the episode was closed (process crashed or was killed?)',
  });
  expect(logSections(trace).map((section) => section.title)).not.toContain('episode error');
});

test('jumps to the next or previous failed step, wrapping around the ends', () => {
  const failed = failedSteps([step(1), step(2, { exit_code: 1 }), step(3), step(4, { error: 'boom' })]);
  expect(nextFailedStep(failed, 0, 1)).toBe(1);
  expect(nextFailedStep(failed, 1, 1)).toBe(3);
  expect(nextFailedStep(failed, 3, 1)).toBe(1);
  expect(nextFailedStep(failed, 3, -1)).toBe(1);
  expect(nextFailedStep(failed, 0, -1)).toBe(3);
  expect(nextFailedStep(failedSteps([step(1)]), 0, 1)).toBeNull();
});
