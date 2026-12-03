import { afterEach, beforeEach, expect, spyOn, test } from 'bun:test';
import { act } from 'react';
import type { TraceDetail } from '@/lib/types';
import { cleanup, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';
import { detail, STEPS, UNJUDGED } from '@/test/traces';

// After the navigation mock, so the inspector reads ?id= from it.
const { TraceInspector } = await import('./trace-inspector');

afterEach(cleanup);
beforeEach(() => {
  spyOn(URL, 'createObjectURL').mockImplementation(() => 'blob:shot');
  spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
});

async function open(trace: TraceDetail) {
  navigation.reset('/traces/detail/', `id=${trace.id}`);
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    if (url === `/api/trace-files/${trace.id}`) return Response.json(trace);
    if (url.endsWith('/screenshot')) return new Response(new Blob(['png'], { type: 'image/png' }));
    return undefined;
  });
  await render(<TraceInspector />);
  await settle();
  return requested;
}

const text = (selector: string) => document.querySelector(selector)?.textContent ?? '';
const tabs = () => [...document.querySelectorAll('[role="tab"]')].map((tab) => tab.textContent);
const selectedStep = () => document.querySelector('button[aria-current="step"]')?.textContent;

async function click(target: Element | null | undefined) {
  if (!(target instanceof HTMLElement)) throw new Error('nothing to click');
  await act(async () => target.click());
  await settle();
}

const at = (ms: number) => new Date(Date.parse('2026-10-01T12:00:00Z') + ms).toISOString();
/** STEPS a second apart, the third the longest, the second and fourth failed. */
const TIMED = STEPS.map((item, position) => ({
  ...item,
  timestamp: at(1000 * (position + 1)),
  duration_ms: position === 2 ? 900 : 100,
  ...(position === 1 || position === 3 ? { exit_code: 2 } : {}),
}));

const tab = (name: string) =>
  [...document.querySelectorAll('[role="tab"]')].find((item) => item.textContent?.startsWith(name));
/** How many times `needle` appears on the page. */
const count = (needle: string) => (document.body.textContent ?? '').split(needle).length - 1;
/** The value of the header fact labelled `label`. */
const fact = (label: string) =>
  [...document.querySelectorAll('span')]
    .find((item) => item.textContent === label)
    ?.parentElement?.textContent?.slice(label.length);

test('the transcript shows the task, every message and each action as a tool card, grouped by turn', async () => {
  await open(detail('graded'));

  const transcript = text('section[aria-label="Transcript"]');
  expect(transcript).toContain('Write hello to notes/out.txt, then finish.');
  expect(transcript).toContain('You are a shell agent.');
  expect(transcript).toContain('2 tokens, mean logprob -0.375');
  expect(transcript).toContain('Took 2 actions');
  expect(transcript).toContain('mkdir -p notes && echo hello > notes/out.txt');
  expect(transcript).toContain('step reward0.50');
  expect(transcript).toContain('out.txt exists');
  // The verdict is the header's: pass and its score, with no notice repeating it.
  expect(fact('Verdict')).toBe('pass');
  expect(fact('Score')).toBe('1.00');
  expect(count('Passed')).toBe(0);
  expect(transcript).not.toContain('pass');
  const cards = [...document.querySelectorAll('.ui-tcc__name')].map((name) => name.textContent);
  expect(cards).toEqual(['bash', 'write_file', 'write_file', 'done']);
  // No screenshots: no Screen tab.
  // The checks of one trace are its audit: QA is the gate an environment passes.
  expect(tabs()).toEqual(['Files1', 'Logs', 'Timing', 'Grade', 'Trace audit', 'Info']);
  expect(text('nav[aria-label="Breadcrumb"]')).toBe('Traces/write_notes/graded');
  // The environment crumb lists that environment's traces (Next drops the trailing slash outside a build).
  expect(
    document.querySelector('nav[aria-label="Breadcrumb"] a[href$="?environment=write_notes"]'),
  ).not.toBeNull();
});

test('selecting a step on the timeline syncs the transcript and the files tab; arrows step', async () => {
  await open(detail('graded'));
  expect(selectedStep()).toBe('1');

  await click(document.querySelector('[role="slider"] [data-step="2"]'));
  expect(selectedStep()).toBe('3');
  await click(tab('Files'));
  expect(document.body.textContent).toContain('notes/plan.md at step 3, vs its previous write');
  expect(document.body.textContent).toContain('+1-1');

  await act(async () => {
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft' }));
  });
  expect(selectedStep()).toBe('2');
  expect(document.body.textContent).toContain('notes/plan.md at step 2');

  await click(document.querySelector('button[aria-label="Select step 4"]'));
  expect(selectedStep()).toBe('4');
  expect(text('[role="slider"]')).toBe('1234');
});

test('the timing tab puts every action on one time axis and selects a step on click', async () => {
  await open(detail('timed', {}, TIMED));

  await click(tab('Timing'));
  const panel = text('[role="tabpanel"]');
  expect(panel).toContain('Before the first action1.0s');
  expect(panel).toContain('Actions1.2s');
  expect(panel).toContain('After the last action0ms');
  const rows = [...document.querySelectorAll('ol[aria-label="Step timing"] button')];
  expect(rows.map((row) => row.getAttribute('aria-label'))).toEqual([
    'Step 1, bash: agent 1.0s, action 100ms',
    'Step 2, write_file: agent 900ms, action 100ms, failed',
    'Step 3, write_file: agent 900ms, action 900ms',
    'Step 4, done: agent 100ms, action 100ms, failed',
  ]);
  expect(rows[2].textContent).toContain('longest');

  await click(rows[2]);
  expect(selectedStep()).toBe('3');

  // One tab stop: the selected row; up, down, Home and End move the selection.
  const list = document.querySelector('ol[aria-label="Step timing"]');
  const key = (name: string) =>
    act(async () => {
      list?.dispatchEvent(new KeyboardEvent('keydown', { key: name, bubbles: true }));
    });
  expect(rows.map((row) => row.getAttribute('tabindex'))).toEqual(['-1', '-1', '0', '-1']);
  await key('ArrowDown');
  expect(selectedStep()).toBe('4');
  await key('Home');
  expect(selectedStep()).toBe('1');
});

test('e and shift+e jump to the next and previous failed step, wrapping around', async () => {
  await open(detail('timed', {}, TIMED));
  const press = (key: string) =>
    act(async () => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key }));
    });
  await press('e');
  expect(selectedStep()).toBe('2');
  await press('e');
  expect(selectedStep()).toBe('4');
  await press('e');
  expect(selectedStep()).toBe('2');
  await press('E');
  expect(selectedStep()).toBe('4');
  expect(document.querySelector('button[aria-label="Next failed step, 2 failed"]')).not.toBeNull();
});

test('a trace without a verdict is shown unscored once, never as a failed 0', async () => {
  await open(detail('crashed', UNJUDGED));

  expect(fact('Score')).toBe('-');
  expect(fact('Verdict')).toBe('no verdictprovider_error');
  expect(count('No verdict (provider_error)')).toBe(1);
  expect(document.body.textContent).not.toMatch(/\bfail\b|Failed/);

  // The Grade tab shows what is its own, the verifier's output, not the header's notice again.
  await click(tab('Grade'));
  const grade = text('[role="tabpanel"]');
  expect(grade).toContain('Not graded: model unreachable');
  expect(grade).not.toContain('No verdict');
  expect(grade).not.toContain('0.00');
  expect(count('No verdict (provider_error)')).toBe(1);
});

test('a trace with screenshots opens on the Screen tab with the step before the action and a filmstrip', async () => {
  const shot = (index: number) => `/api/trace-files/cua/steps/${index}/screenshot`;
  const steps = STEPS.map((item) => ({
    ...item,
    observation: item.observation && { ...item.observation, screenshot: shot(item.index) },
  }));
  const trace = detail('cua', {}, steps);
  trace.trace.initial_observation = {
    content: '',
    step: 0,
    done: false,
    screenshot: shot(0),
    metadata: null,
  };

  const requested = await open(trace);

  expect(tabs()[0]).toBe('Screen');
  expect(document.querySelectorAll('[aria-label="Filmstrip"] button')).toHaveLength(5);
  expect(requested).toContain('/api/trace-files/cua/steps/0/screenshot');
  expect(document.querySelector('img[alt="Screen at the start"]')).not.toBeNull();

  await click(document.querySelector('button[aria-label="Show the screen step 3"]'));
  expect(selectedStep()).toBe('3');
  expect(document.querySelector('img[alt="Screen after step 3"]')).not.toBeNull();
});

test('a trace with no end event says so once, claims neither running nor a crash, and an unknown id says why', async () => {
  const requested = await open(
    detail('live', {
      ...UNJUDGED,
      status: 'incomplete',
      error_type: null,
      finished_at: null,
      duration_ms: null,
      // What the trace reader puts on any trace without an end event, running or not.
      error: 'trace ended before the episode was closed (process crashed or was killed?)',
    }),
  );
  expect(fact('Status')).toBe('incomplete');
  expect(count('No end event yet')).toBe(1);
  expect(document.querySelectorAll('[role="alert"]').length).toBe(0);
  expect(document.body.textContent).not.toContain('crashed');
  expect(document.body.textContent).not.toContain('recording');
  // Still polled, so the page picks up the end event when it comes.
  expect(requested.filter((url) => url === '/api/trace-files/live')).toHaveLength(1);

  await click(tab('Grade'));
  expect(text('[role="tabpanel"]')).toContain('No grade recorded');
  expect(count('No end event yet')).toBe(1);

  cleanup();
  navigation.reset('/traces/detail/', 'id=gone');
  fakeFetch(() => Response.json({ detail: 'Trace gone not found' }, { status: 404 }));
  await render(<TraceInspector />);
  await settle();
  expect(document.body.textContent).toContain('Could not load this trace');
  expect(document.body.textContent).toContain('Trace gone not found');
});
