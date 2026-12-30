/** For a list whose picked row is its one tab stop: keys that move the pick, and keeping it focused and in view. */

import type { KeyboardEvent } from 'react';

/**
 * Key handler of such a list: the up and down arrows, Home and End pick a row. `picked` is the
 * picked row and `pick` gets the next one, both counted from 0. In a long text that is open in a
 * row, the same keys scroll it.
 */
export const rowKeys =
  (count: number, picked: number, pick: (row: number) => void) => (event: KeyboardEvent) => {
    const rows: Record<string, number> = {
      ArrowDown: picked + 1,
      ArrowUp: picked - 1,
      Home: 0,
      End: count - 1,
    };
    if (!(event.key in rows) || (event.target as Element).matches('[role="region"]')) return;
    event.preventDefault();
    pick(Math.max(0, Math.min(count - 1, rows[event.key])));
  };

/**
 * Moves the focus to the picked `row` when another row of `list` has it, so the focus is never
 * left on a row that is out of the tab order. `rowSelector` matches the list's rows.
 */
export function followPick(list: HTMLElement, rowSelector: string, row: HTMLElement) {
  const focused = document.activeElement;
  if (focused !== row && list.contains(focused) && focused?.matches(rowSelector)) row.focus();
}

/** What a reader scrolls a box with: a wheel, a finger, the scrollbar, a key. */
const SCROLL_INPUTS = ['wheel', 'touchmove', 'pointerdown', 'keydown'];

/**
 * Scrolls `box` along `scrollProp` to the offset `targetOffset` returns, the one that shows its
 * picked row, and again each time the box changes size: a pane of the split takes its width after
 * the page is built, a window is resized, a phone's bars come and go. `pinned` is a head stuck
 * over the rows, watched too: when its lines wrap, it covers more of them. It ends when the reader
 * scrolls the box themselves, so what they scrolled to stays. The reader is known by their input,
 * not by a scroll event: the browser scrolls a box on its own when the content above its rows
 * changes height. Returns what stops it.
 */
export function keepInView(
  box: HTMLElement,
  scrollProp: 'scrollLeft' | 'scrollTop',
  targetOffset: () => number,
  pinned?: Element | null,
) {
  const place = () => {
    box[scrollProp] = targetOffset();
  };
  place();
  const watch = new ResizeObserver(place);
  watch.observe(box);
  if (pinned) watch.observe(pinned);
  const inputs = new AbortController();
  for (const input of SCROLL_INPUTS) {
    box.addEventListener(input, () => watch.disconnect(), { passive: true, signal: inputs.signal });
  }
  return () => {
    watch.disconnect();
    inputs.abort();
  };
}
