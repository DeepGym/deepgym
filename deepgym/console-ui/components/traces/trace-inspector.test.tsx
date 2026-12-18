import { afterEach, beforeEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import type { TraceStep } from '@/lib/types';
import {
  alerts,
  cleanup,
  click,
  fakeFetch,
  notices,
  pageText,
  press,
  render,
  settle,
  wideWindow,
} from '@/test/dom';
import { navigation } from '@/test/navigation';
import { fakeObjectUrls } from '@/test/screenshots';
import { row, selectedStep } from '@/test/step-list';
import { open, openTab, panel, replaced, tab, tabs, text } from '@/test/trace-inspector';
import { detail, STEPS, UNJUDGED } from '@/test/traces';

// After the navigation mock, so the page reads ?id= and ?tab= from it.
const { TraceInspector } = await import('./trace-inspector');

afterEach(cleanup);
beforeEach(() => {
  fakeObjectUrls();
});

/** How many times `needle` appears on the page. */
const count = (needle: string) => pageText().split(needle).length - 1;

test('a trace opens as a page: tabs in its top bar, a row for every step, and the Step tab on the first step', async () => {
  await open(detail('graded'));

  expect(text('h1')).toBe('Qwen/Qwen3-8B');
  // No screenshots: no Screen tab. One file was written: a Files tab. Five tabs at most.
  expect(tabs()).toEqual(['Step', 'Files1', 'Grade', 'Logs', 'Info']);
  expect(openTab()).toBe('Step');
  // Each tab names the one panel it switches.
  const shown = document.querySelector('[role="tabpanel"]');
  expect(shown?.getAttribute('aria-label')).toBe('Step');
  expect(tab('Step')?.getAttribute('aria-controls')).toBe(shown?.id ?? 'no panel');
  // Four actions, each a row that says what it did and what the model said before it.
  expect(document.querySelectorAll('section[aria-label="Steps"] [data-step]')).toHaveLength(4);
  expect(row(3)?.textContent).toBe('3Write notes/plan.mdRevising the plan.');
  expect(selectedStep()).toBe('1');
  expect(panel()).toContain('mkdir -p notes && echo hello > notes/out.txt');
  // Nothing slides over the page: the inspector is part of it.
  expect(document.querySelectorAll('[role="dialog"]')).toHaveLength(0);
});

test('selecting a step in the list moves the open tab with it; arrows step', async () => {
  await open(detail('graded'));
  await click(row(3));
  expect(selectedStep()).toBe('3');
  expect(panel()).toContain('step two');

  cleanup();
  await open(detail('graded'), '&tab=files');
  await click(row(3));
  // A later write is the whole file with each line marked: removed by the write, or added by it.
  expect(panel()).toContain('notes/plan.md at step 3, +1 -1 since its previous write');
  expect(panel()).toContain('- step one');
  expect(panel()).toContain('+ step two');
  await press('ArrowLeft');
  expect(selectedStep()).toBe('2');
  expect(panel()).toContain('notes/plan.md at step 2');
  expect(panel()).not.toContain('since its previous write');
  await press('ArrowRight');
  await press('ArrowRight');
  expect(selectedStep()).toBe('4');
});

test('an arrow key on the tab row moves between tabs and leaves the selected step alone', async () => {
  await open(detail('graded'));

  await press('ArrowRight', tab('Step'));
  expect(replaced()).toBe('id=graded&tab=files');
  expect(selectedStep()).toBe('1');

  // Anywhere else on the page the same key steps.
  await press('ArrowRight', row(1) ?? window);
  expect(selectedStep()).toBe('2');
});

test('a trace nothing judged shows "no verdict" with no 0 and no fail anywhere', async () => {
  await open(detail('crashed', UNJUDGED));

  expect(pageText()).toContain('no verdict');
  expect(pageText()).not.toMatch(/0\.00|\bfail\b|Failed/);

  // The Grade tab shows the verifier's output, its own.
  cleanup();
  await open(detail('crashed', UNJUDGED), '&tab=grade');
  expect(panel()).toContain('Not graded: model unreachable');
  expect(count('Not graded: model unreachable')).toBe(1);
  expect(pageText()).not.toMatch(/0\.00|\bfail\b|Failed/);

  // No verifier ran, so the Info tab does not pass the result's 0 off as a time one took.
  cleanup();
  await open(detail('crashed', UNJUDGED), '&tab=info');
  expect(panel()).toContain('Verifier timenot reported');
  expect(panel()).not.toMatch(/\b0ms\b/);
  // The hashes are the provenance popover's list: a missing one says why here too.
  expect(panel()).toContain('Image digestnot resolved: local session');
});

test('a step key before a live trace has any step does no harm, and its first steps show when they come', async () => {
  jest.useFakeTimers();
  const live = (steps: TraceStep[]) =>
    detail(
      'live',
      { ...UNJUDGED, status: 'incomplete', error_type: null, finished_at: null, duration_ms: null },
      steps,
    );
  navigation.reset('/traces/detail/', 'id=live');
  let steps: TraceStep[] = [];
  fakeFetch((url) => (url.startsWith('/api/traces/') ? Response.json(live(steps)) : Response.json([])));
  await render(<TraceInspector />);
  await settle();
  // Nothing has gone wrong yet, so the reader is not sent to the logs.
  expect(panel()).toBe('No step to show yetSteps appear here as the episode acts.');

  await press('ArrowRight');
  await press('ArrowLeft');
  steps = STEPS;
  await act(async () => jest.advanceTimersByTime(3000));
  await settle();

  expect(selectedStep()).toBe('1');
  expect(panel()).toContain('mkdir -p notes && echo hello > notes/out.txt');
});

test('a finished trace is fetched once: only one with no end event is asked for again', async () => {
  jest.useFakeTimers();
  const requested = await open(detail('graded'));

  await act(async () => jest.advanceTimersByTime(10_000));
  await settle();

  expect(requested.filter((url) => url === '/api/traces/graded?screenshots=url')).toHaveLength(1);
});

test('on a wide window the step list and the inspector sit either side of a line that can be dragged', async () => {
  // The test window is narrow, so every other test here reads the stacked page.
  wideWindow();

  await open(detail('graded'));

  const split = document.querySelector('[role="separator"]');
  expect(split?.getAttribute('aria-label')).toBe('Resize the step list and the inspector');
  // The same list and panel as when stacked, one on each side of the line.
  expect(split?.previousElementSibling?.querySelectorAll('section[aria-label="Steps"]')).toHaveLength(1);
  expect(split?.nextElementSibling?.querySelectorAll('[role="tabpanel"]')).toHaveLength(1);
  // One set of previous, play and next, over the list.
  expect(split?.previousElementSibling?.querySelectorAll('button[aria-label="Next step"]')).toHaveLength(1);
  expect(document.querySelectorAll('button[aria-label="Next step"]')).toHaveLength(1);
  // The arrows move the line while it has the focus, not the selected step.
  await press('ArrowRight', split ?? window);
  expect(selectedStep()).toBe('1');
});

test('a trace with no result yet reads running and is polled; a failed refresh keeps what is shown', async () => {
  jest.useFakeTimers();
  const live = detail('live', {
    ...UNJUDGED,
    status: 'incomplete',
    error_type: null,
    finished_at: null,
    duration_ms: null,
    // What the trace reader puts on any trace without an end event, running or not.
    error: 'trace ended before the episode was closed (process crashed or was killed?)',
  });
  navigation.reset('/traces/detail/', 'id=live');
  let up = true;
  let gone = false;
  let asked = 0;
  fakeFetch((url) => {
    if (!url.startsWith('/api/traces/')) return Response.json([]);
    asked += 1;
    if (gone) return Response.json({ detail: 'Trace live not found' }, { status: 404 });
    return up ? Response.json(live) : Response.json({ detail: 'trace store unreadable' }, { status: 500 });
  });
  await render(<TraceInspector />);
  await settle();

  // Running, never a missing verdict or a failure: no red mark and no alert.
  // The running badge's dot pulses while the page polls.
  expect(document.querySelector('[data-live]')).not.toBeNull();
  expect(pageText()).toContain('running');
  expect(pageText()).not.toMatch(/no verdict|incomplete|crashed/i);
  expect(document.querySelector('.text-verdict-fail, .bg-verdict-fail-solid')).toBeNull();
  expect(alerts()).toEqual([]);
  expect(asked).toBe(1);

  up = false;
  await act(async () => jest.advanceTimersByTime(3000));
  await settle();
  expect(asked).toBe(2);
  expect(alerts()).toEqual([
    'Could not refresh this trace, so the page shows what loaded last: trace store unreadable',
  ]);
  // The steps and the header loaded before are still there.
  expect(document.querySelectorAll('section[aria-label="Steps"] [data-step]')).toHaveLength(4);
  expect(pageText()).toContain('running');

  // It ended with no verdict, so the API leaves it out: not found, never a stale page or an error.
  gone = true;
  await act(async () => jest.advanceTimersByTime(3000));
  await settle();
  expect(asked).toBe(3);
  expect(pageText()).toContain('Trace not foundOpen one from Traces.');
  expect(alerts()).toEqual([]);
  expect(document.querySelectorAll('section[aria-label="Steps"] [data-step]')).toHaveLength(0);
});

test('while loading the page says what it is loading; an unknown id reads not found; no id says so', async () => {
  navigation.reset('/traces/detail/', 'id=0a1b2c3d4e5f');
  const held = fakeFetch();
  await render(<TraceInspector />);
  // The top bar is there from the start, under the page's own name until a trace gives it one.
  expect(text('h1')).toBe('Trace');
  expect(document.querySelector('[role="status"]')?.getAttribute('aria-label')).toBe(
    'Loading trace 0a1b2c3d4e5f',
  );
  // An unknown id and a trace the API leaves out answer the same 404: plain, with no error.
  await held[0].reply(Response.json({ detail: 'Trace 0a1b2c3d4e5f not found' }, { status: 404 }));
  expect(pageText()).toContain('Trace not foundOpen one from Traces.');
  expect(alerts()).toEqual([]);
  expect(pageText()).not.toContain('Could not load');
  expect(notices('status')).toEqual([]);

  // Any other failure still says why, in an error notice.
  cleanup();
  fakeFetch(() => Response.json({ detail: 'trace store unreadable' }, { status: 500 }));
  await render(<TraceInspector />);
  await settle();
  expect(alerts()).toEqual(['Could not load trace 0a1b2c3d4e5f: trace store unreadable']);
  expect(pageText()).not.toContain('not found');

  cleanup();
  navigation.reset('/traces/detail/');
  fakeFetch();
  await render(<TraceInspector />);
  expect(pageText()).toContain('No trace selectedOpen one from Traces.');
});

test('a trace with a stored copy that could not be read says so over the copies that could', async () => {
  const trace = detail('graded');
  await open({ ...trace, unreadable: ['ep_9'] });

  expect(pageText()).toContain(
    'A stored copy of this trace could not be read (in ep_9). This page shows the copies that could.',
  );
  expect(selectedStep()).toBe('1');

  cleanup();
  await open(trace);
  expect(pageText()).not.toContain('could not be read');
});
