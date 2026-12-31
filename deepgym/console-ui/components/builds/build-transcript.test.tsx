/** The session as a whole: the working row, the lines for no session, the end line and following the end. */

import { afterEach, expect, spyOn, test } from 'bun:test';
import { cleanup, render } from '@/test/dom';
import { agentLabel } from './build';
import { BuildTranscript } from './build-transcript';
import { CRASHED, PASSED, RUNNING, recorded, UNRECORDED, withEvents } from './fixtures';
import { assistant, called, item } from './samples/events';
import { page } from './test-kit';
import type { BuildDetail, BuildStatus, RawEvent } from './types';

const { IntersectionObserver: RealObserver } = globalThis;

afterEach(() => {
  cleanup();
  Object.assign(globalThis, { IntersectionObserver: RealObserver });
});

test('the working row shows only while the agent may still write', async () => {
  const working = `${agentLabel('codex')} is working`;
  await render(<BuildTranscript build={RUNNING} />);
  expect(page()).toContain(working);

  // The CLI said the session is over; the build still runs while the gate checks.
  cleanup();
  const over = { type: 'turn.completed', usage: { input_tokens: 9, output_tokens: 1 } };
  await render(<BuildTranscript build={withEvents(RUNNING, [...recorded(RUNNING), over])} />);
  expect(page()).not.toContain(working);

  cleanup();
  await render(<BuildTranscript build={{ ...RUNNING, status: 'gate_passed' }} />);
  expect(page()).not.toContain(working);
});

test('a session that goes on after it ended shows the agent at work, and what was cut off before as over', async () => {
  const begun = { type: 'system', subtype: 'init', model: 'claude-sonnet-5-6' };
  const refused = { type: 'result', subtype: 'success', is_error: true, result: 'Failed to authenticate.' };
  const part = (id: string) => [begun, called(id, 'Bash', { command: `echo ${id}` })];
  const events = [...part('one'), refused, { stdout: 'It goes on from here.' }, ...part('two')];
  const shown = async (status: BuildStatus, ...more: RawEvent[]) => {
    cleanup();
    await render(<BuildTranscript build={{ ...withEvents(PASSED, [...events, ...more]), status }} />);
    const marks = page().match(/no result|running/g);
    return [marks, page().includes(`${agentLabel('claude')} is working`)];
  };

  expect(await shown('running')).toEqual([['no result', 'running'], true]);
  expect(await shown('running', refused)).toEqual([['no result', 'no result'], false]);
  expect(await shown('interrupted')).toEqual([['no result', 'no result'], false]);
});

test('a build that ran in a terminal says its session was not recorded, and how to record the next one', async () => {
  const { rerender } = await render(<BuildTranscript build={UNRECORDED} />);

  expect(page()).toContain('This session was not recorded');
  expect(page()).toContain('Add --headless to record the next one:');
  expect(page()).toContain(`${UNRECORDED.command} --headless`);
  expect(document.querySelector('button')?.getAttribute('aria-label')).toBe('Copy command');

  await rerender(<BuildTranscript build={{ ...UNRECORDED, status: 'running', finished_at: null }} />);
  expect(page()).toContain('This session is not recorded');
});

test('a recorded build with no session yet says so in one line and never offers --headless again', async () => {
  const { rerender } = await render(<BuildTranscript build={{ ...RUNNING, session: null }} />);
  expect(page()).toBe("Waiting for the agent's first event");

  await rerender(<BuildTranscript build={{ ...PASSED, session: null }} />);
  expect(page()).toBe('This build kept no session');
});

test('a recorded session with nothing to show says so in one line', async () => {
  const markers: RawEvent[] = [{ type: 'thread.started', thread_id: 'thread' }, { type: 'turn.started' }];
  await render(<BuildTranscript build={withEvents(RUNNING, markers)} />);
  expect(page()).toBe("Waiting for the agent's first event");

  cleanup();
  await render(<BuildTranscript build={withEvents(CRASHED, [])} />);
  expect(page()).toBe('The agent wrote nothing to its output');
});

test('an event the page does not know is named, with all of it behind a fold; a plain line stays as printed', async () => {
  const unknown = { type: 'rate_limit_event', resets_at: 1 };
  await render(
    <BuildTranscript build={withEvents(PASSED, [unknown, { stdout: 'warning: slow network' }])} />,
  );
  const fold = document.querySelector('details');
  expect(fold?.open).toBe(false);
  expect(fold?.querySelector('summary')?.textContent).toBe(
    "Claude Code event we don't know yet: rate_limit_event",
  );
  expect(fold?.querySelector('p')?.textContent).toBe(JSON.stringify(unknown, null, 2));
  expect(page()).toEndWith('CLI output: warning: slow network');
});

test('an unknown event is named by what Codex wraps in it, and by its subtype when it has one', async () => {
  const names = async (build: BuildDetail, ...events: RawEvent[]) => {
    cleanup();
    await render(<BuildTranscript build={withEvents(build, events)} />);
    return [...document.querySelectorAll('summary')].map((name) => name.textContent);
  };
  const search = item('item.completed', { id: 'i1', type: 'web_search', query: 'rounding' });
  expect(await names(RUNNING, search, { type: 'thread.paused' }, {})).toEqual([
    "Codex event we don't know yet: web_search",
    "Codex event we don't know yet: thread.paused",
    "Codex event we don't know yet: no type",
  ]);
  expect(await names(PASSED, { type: 'system', subtype: 'hook_response' })).toEqual([
    "Claude Code event we don't know yet: system hook_response",
  ]);
});

test('a notice of the CLI is a quiet line, told from the agent for a reader who cannot see its tone', async () => {
  const notice = { id: 'i0', type: 'error', message: 'Falling back to HTTPS.', severity: 'warning' };
  await render(<BuildTranscript build={withEvents(RUNNING, [item('item.completed', notice)])} />);
  expect(page()).toStartWith('Notice: Falling back to HTTPS.');
});

test('a row that is not the agent speaking says what it is in a word, for a reader who cannot see its tone', async () => {
  const thought = { type: 'thinking', thinking: 'Read the source first.' };
  const said = { type: 'text', text: 'Reading the source.' };
  await render(<BuildTranscript build={withEvents(PASSED, [assistant(thought, said)])} />);

  expect(page()).toBe('Thinking: Read the source first.Reading the source.');
  // The word is for a screen reader: the eye has the rule beside the text and its tone.
  const word = [...document.querySelectorAll('span')].find((item) => item.textContent === 'Thinking: ');
  expect(word?.className).toBe('sr-only');
});

test('the end line reports only what the CLI reported: turns, time, cost and every token count, or an error', async () => {
  const ended = async (event: RawEvent) => {
    cleanup();
    await render(<BuildTranscript build={withEvents(PASSED, [event])} />);
    return page();
  };
  const result = { type: 'result', subtype: 'success' };
  const usage = {
    input_tokens: 48_210,
    cached_input_tokens: 31_400,
    output_tokens: 5_120,
    reasoning_output_tokens: 1_024,
  };

  expect(await ended(result)).toBe('Session ended');
  expect(await ended({ ...result, num_turns: 1 })).toBe('Session ended: 1 turn');
  expect(await ended({ ...result, num_turns: 3, duration_ms: 65_000, total_cost_usd: 0.5 })).toBe(
    'Session ended: 3 turns, 1m 05s, $0.50',
  );
  // Each count Claude Code reports, in its own words, after the cost; a count of one in the singular.
  const counted = { input_tokens: 30, output_tokens: 1, cache_read_input_tokens: 1_200 };
  expect(await ended({ ...result, total_cost_usd: 0.5, usage: counted })).toBe(
    'Session ended: $0.50, 30 input tokens, 1 output token, 1,200 cache read input tokens',
  );
  // Each count Codex reports, in its own words: none is left out.
  expect(await ended({ type: 'turn.completed', usage })).toBe(
    'Session ended: 48,210 input tokens, 31,400 cached input tokens, 5,120 output tokens, 1,024 reasoning output tokens',
  );
  expect(await ended({ type: 'turn.failed', error: { message: 'stream disconnected' } })).toBe(
    'Session ended with an errorstream disconnected',
  );
});

/** Stand in for IntersectionObserver; the returned function says whether the end of the session is in view. */
function fakeObserver(): (inView: boolean) => void {
  let report: (entries: { isIntersecting: boolean }[]) => void = () => {};
  class FakeObserver {
    constructor(callback: typeof report) {
      report = callback;
    }
    observe() {}
    disconnect() {}
  }
  Object.assign(globalThis, { IntersectionObserver: FakeObserver });
  return (inView) => report([{ isIntersecting: inView }]);
}

test('a session being written opens at its end and follows it; a reader who scrolled up is never pulled', async () => {
  const endInView = fakeObserver();
  const scrolled = spyOn(Element.prototype, 'scrollIntoView');
  const events = recorded(RUNNING);
  const view = (count: number, status: BuildStatus = 'running') => (
    <BuildTranscript build={{ ...withEvents(RUNNING, events.slice(0, count)), status }} />
  );
  // Opened at the newest event, as the tail of a log is.
  const { rerender } = await render(view(4));
  expect(scrolled).toHaveBeenCalledTimes(1);

  endInView(true);
  await rerender(view(5));
  expect(scrolled).toHaveBeenCalledTimes(2);

  endInView(false);
  await rerender(view(6));
  expect(scrolled).toHaveBeenCalledTimes(2);

  // Finished: one last look at the end, then the page never moves the reader again.
  endInView(true);
  await rerender(view(7, 'gate_passed'));
  await rerender(view(7, 'gate_passed'));
  expect(scrolled).toHaveBeenCalledTimes(3);
});

test('a finished session opens at its start: the page does not move', async () => {
  fakeObserver();
  const scrolled = spyOn(Element.prototype, 'scrollIntoView');
  const { rerender } = await render(<BuildTranscript build={PASSED} />);
  await rerender(<BuildTranscript build={{ ...PASSED }} />);

  expect(scrolled).not.toHaveBeenCalled();
});
