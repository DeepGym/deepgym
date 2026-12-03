import { afterEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import { cleanup, click, press } from '@/test/dom';
import { row, selectedStep } from '@/test/step-list';
import { open, openTab, panel, replaced, tab } from '@/test/trace-inspector';
import { detail } from '@/test/traces';

afterEach(cleanup);

test('the open tab is part of the URL: ?tab= opens it, and picking a tab or the verdict row replaces it', async () => {
  await open(detail('graded'), '&tab=info');
  expect(openTab()).toBe('Info');
  expect(document.querySelector('[role="tabpanel"]')?.getAttribute('aria-label')).toBe('Info');

  await click(tab('Logs'));
  expect(replaced()).toBe('id=graded&tab=logs');
  await click(
    [...document.querySelectorAll('section[aria-label="Steps"] button')].find((item) =>
      item.textContent?.includes('Open grade'),
    ),
  );
  expect(replaced()).toBe('id=graded&tab=grade');
  // The first tab is the page as it opens: no tab in the URL.
  await click(tab('Step'));
  expect(replaced()).toBe('id=graded');

  // A tab this trace does not have falls back to its first one: so does a link to the tab the
  // timing once had, which is now the end of Info.
  for (const gone of ['screen', 'timing']) {
    cleanup();
    await open(detail('graded'), `&tab=${gone}`);
    expect(openTab()).toBe('Step');
  }
});

test('the picked kind of step is part of the URL: ?kind= picks it, and picking another replaces it', async () => {
  await open(detail('graded'), '&kind=file');
  const chip = (name: string) =>
    [...document.querySelectorAll('section[aria-label="Steps"] [role="radio"]')].find((item) =>
      item.textContent?.startsWith(name),
    );
  expect(chip('File')?.getAttribute('aria-checked')).toBe('true');

  await click(chip('Command'));
  expect(replaced()).toBe('id=graded&kind=command');
  // All of them is the page as it opens: no kind in the URL.
  await click(chip('All'));
  expect(replaced()).toBe('id=graded');

  // A kind is one part of the address: picking one keeps the open tab and the step, and a tab keeps the kind.
  cleanup();
  await open(detail('graded'), '&tab=info&step=3&kind=file');
  await click(chip('Command'));
  expect(replaced()).toBe('id=graded&tab=info&step=3&kind=command');
  await click(tab('Logs'));
  expect(replaced()).toBe('id=graded&tab=logs&step=3&kind=file');
});

test('the selected step is part of the URL: ?step= opens it, a step rewrites it at once and a run of steps once a second', async () => {
  jest.useFakeTimers();
  window.history.replaceState(null, '', '/');
  const stepInUrl = () => new URLSearchParams(window.location.search).get('step');
  await open(detail('graded'), '&step=3');
  expect(selectedStep()).toBe('3');
  expect(panel()).toContain('step two');

  // Written with the step, so a refresh right after it opens the same step.
  await press('ArrowLeft');
  expect(stepInUrl()).toBe('2');
  // A held key steps many times a second, and a browser refuses history writes that fast.
  await press('ArrowRight');
  await press('ArrowRight');
  expect(selectedStep()).toBe('4');
  expect(stepInUrl()).toBe('2');
  await act(async () => jest.advanceTimersByTime(1000));
  expect(stepInUrl()).toBe('4');
  // The first step is where a trace opens, so it stays out of the URL.
  await click(row(1));
  expect(stepInUrl()).toBe('4');
  await act(async () => jest.advanceTimersByTime(1000));
  expect(stepInUrl()).toBeNull();

  // A hidden page may never run its timer, so a step still waiting is written as the page is hidden.
  await press('ArrowRight');
  expect(stepInUrl()).toBeNull();
  Object.defineProperty(document, 'visibilityState', { value: 'hidden', configurable: true });
  await act(async () => {
    document.dispatchEvent(new Event('visibilitychange'));
  });
  Reflect.deleteProperty(document, 'visibilityState');
  expect(stepInUrl()).toBe('2');

  // A step the trace does not have opens the nearest one it has.
  cleanup();
  await open(detail('graded'), '&step=99');
  expect(selectedStep()).toBe('4');
});
