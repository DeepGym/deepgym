import { expect, test } from 'bun:test';
import { crashed, zero } from '@/test/trace-list';
import { row, UNJUDGED } from '@/test/traces';
import { sections } from './trace-sections';

/** Each section as its heading and the ids under it. */
const shape = (list: ReturnType<typeof sections>) =>
  list.map(({ label, traces }) => [label, traces.map((trace) => trace.id)]);

const low = row('low', { verdict: 'fail', passed: false, score: 0.2 });
const high = row('high', { score: 0.9 });
/** Nothing judged it, like `crashed`. */
const lost = row('lost', UNJUDGED);
/** As the server lists them: newest first. */
const traces = [low, crashed, high, lost, zero];

test("the server's order is kept, and turned around for oldest first", () => {
  expect(shape(sections(traces, 'newest', 'none'))).toEqual([
    [undefined, ['low', 'crashed', 'high', 'lost', 'zero']],
  ]);
  expect(shape(sections(traces, 'oldest', 'none'))).toEqual([
    [undefined, ['zero', 'lost', 'high', 'crashed', 'low']],
  ]);
});

test('a score order ranks the judged and sets the unjudged apart after them, never as a 0', () => {
  expect(shape(sections(traces, 'score-high', 'none'))).toEqual([
    [undefined, ['high', 'low', 'zero']],
    ['No verdict', ['crashed', 'lost']],
  ]);
  // Lowest first still ends with the traces nothing judged: they have no score to be lowest.
  expect(shape(sections(traces, 'score-low', 'none'))).toEqual([
    [undefined, ['zero', 'low', 'high']],
    ['No verdict', ['crashed', 'lost']],
  ]);
  // Inside a group too, the unjudged follow the scored under a heading that says so.
  expect(shape(sections(traces, 'score-high', 'environment'))).toEqual([
    ['other, no verdict', ['crashed']],
    ['write_notes', ['high', 'low']],
    ['write_notes, no verdict', ['lost']],
    ['zero_env', ['zero']],
  ]);
  // Grouped by verdict, the unjudged already stand under their own heading.
  expect(shape(sections(traces, 'score-high', 'verdict'))).toEqual([
    ['Passed', ['high']],
    ['Failed', ['low', 'zero']],
    ['No verdict', ['crashed', 'lost']],
  ]);
});

test('steps and time put the most first, and a trace with no time yet after the rest', () => {
  const list = [
    row('short', { steps: 2, duration_ms: 100 }),
    row('running', { steps: 9, duration_ms: null }),
    row('long', { steps: 5, duration_ms: 900 }),
  ];
  expect(shape(sections(list, 'steps', 'none'))).toEqual([[undefined, ['running', 'long', 'short']]]);
  expect(shape(sections(list, 'longest', 'none'))).toEqual([[undefined, ['long', 'short', 'running']]]);
});

test('grouped by agent, a library agent is one heading in plain words, whether recorded by class or kind', () => {
  const list = [
    row('byClass', { agent: 'deepgym.agents.AnthropicComputerAgent' }),
    row('own'),
    row('byKind', { agent: 'anthropic-computer' }),
  ];
  expect(shape(sections(list, 'newest', 'agent'))).toEqual([
    ['Anthropic computer use', ['byClass', 'byKind']],
    ['react-shell', ['own']],
  ]);
});

test('a trace with no name or model, or an empty one, is under a heading that says so', () => {
  const list = [
    row('none', { environment: null, model: null }),
    row('empty', { environment: '', model: '' }),
    row('named'),
  ];
  expect(shape(sections(list, 'newest', 'environment'))).toEqual([
    ['Unnamed environment', ['none', 'empty']],
    ['write_notes', ['named']],
  ]);
  expect(shape(sections(list, 'newest', 'model'))).toEqual([
    ['No model recorded', ['none', 'empty']],
    ['Qwen/Qwen3-8B', ['named']],
  ]);
});
