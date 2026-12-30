import { afterEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import { button, cleanup, click, press, render } from '@/test/dom';
import { LONG_RUN, tallTexts } from '@/test/long-text';
import { Harness, item, row, rows, selectedStep, text } from '@/test/step-list';
import { detail, reply, step } from '@/test/traces';

afterEach(cleanup);
tallTexts();

test('a replay opens each step in turn for one interval, then play starts over from the first', async () => {
  jest.useFakeTimers();
  await render(
    <Harness
      trace={detail('t', {}, [
        step(1, { messages: reply('Listing.') }),
        step(2, { messages: reply('Reading.') }),
        step(3, { messages: reply('Done.') }),
      ])}
    />,
  );
  const tick = () => act(async () => jest.advanceTimersByTime(900));

  await press(' ');
  expect(selectedStep()).toBe('1');
  expect(text()).toContain('Step 1 of 3');

  await tick();
  expect(selectedStep()).toBe('2');
  expect(text()).toContain('Step 2 of 3');

  await tick();
  // The last step plays too, for as long as any other.
  expect(selectedStep()).toBe('3');
  expect(document.querySelector('button[aria-label="Pause"]')).not.toBeNull();

  await tick();
  expect(selectedStep()).toBe('3');
  // At the end play is Replay: it starts over from the first step.
  await click(document.querySelector('button[aria-label="Replay"]'));
  expect(selectedStep()).toBe('1');
});

test('a click selects a step and opens it; the left and right arrows step, and the focus follows', async () => {
  // The last step has a model message, so an open step without one says so: what shows it is open.
  const steps = [step(1), step(2), step(3), step(4, { messages: reply('Done.') })];
  await render(<Harness trace={detail('plain', {}, steps)} />);
  const opened = () => [1, 2, 3, 4].filter((index) => item(index).includes('No model message'));
  /** The accent mark at the start of the selected step: the fill alone is a shade from a hovered step's. */
  const MARK = 'shadow-[inset_2px_0_0_var(--color-accent)]';
  const marked = () =>
    rows()
      .filter((shown) => shown.className.includes(MARK))
      .map((shown) => shown.dataset.step);
  expect(selectedStep()).toBe('1');
  expect(opened()).toEqual([1]);
  expect(marked()).toEqual(['1']);
  // One tab stop: the selected row.
  expect(rows().map((shown) => shown.tabIndex)).toEqual([0, -1, -1, -1]);

  await click(row(3));
  expect(selectedStep()).toBe('3');
  expect(opened()).toEqual([3]);
  expect(marked()).toEqual(['3']);
  // The open step is one piece: what it opens to has the mark too.
  expect(row(3)?.nextElementSibling?.className).toContain(MARK);
  expect(text()).toContain('Step 3 of 4');

  row(3)?.focus();
  await press('ArrowLeft');
  expect(selectedStep()).toBe('2');
  expect(opened()).toEqual([2]);
  expect(document.activeElement).toBe(row(2));
});

test('space plays and pauses, except on a button, which the key presses instead', async () => {
  await render(<Harness trace={detail('t')} />);
  const playing = () => document.querySelector('button[aria-label="Pause"]') !== null;

  await press(' ');
  expect(playing()).toBe(true);
  await press(' ');
  expect(playing()).toBe(false);
  // On a button the key is that button's own press, so the shortcut stays out of it.
  await press(' ', row(2));
  expect(playing()).toBe(false);
});

test('with the focus on a row, the up and down arrows, Home and End move along the list and take the focus', async () => {
  await render(<Harness trace={detail('t')} />);

  // A key goes to what has the focus, as a browser sends it.
  row(1)?.focus();
  await press('ArrowDown', document.activeElement);
  expect(selectedStep()).toBe('2');
  expect(document.activeElement).toBe(row(2));
  await press('End', document.activeElement);
  expect(selectedStep()).toBe('4');
  expect(document.activeElement).toBe(row(4));
  // Already at the end: it stays.
  await press('ArrowDown', document.activeElement);
  expect(selectedStep()).toBe('4');
  await press('ArrowUp', document.activeElement);
  expect(selectedStep()).toBe('3');
  await press('Home', document.activeElement);
  expect(selectedStep()).toBe('1');
  expect(document.activeElement).toBe(row(1));
});

test('in a long output that is open in a row, the same keys scroll it and leave the step', async () => {
  const seen = { content: LONG_RUN, step: 2, done: false, screenshot: null, metadata: null };
  await render(<Harness trace={detail('t', {}, [step(1), step(2, { observation: seen }), step(3)])} />);
  await click(row(2));
  await click(button('Show all 1,201 lines'));

  for (const key of ['ArrowDown', 'ArrowUp', 'Home', 'End']) {
    const pressed = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true });
    await act(async () => document.querySelector('li [role="region"]')?.dispatchEvent(pressed));
    expect([selectedStep(), pressed.defaultPrevented]).toEqual(['2', false]);
  }
});
