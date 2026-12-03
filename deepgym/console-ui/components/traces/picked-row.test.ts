import { afterEach, beforeEach, expect, test } from 'bun:test';
import { keepInView } from './picked-row';

/** The size watchers at work during a test, each with what it watches; calling one is a size change. */
let watchers: Array<{ notify: () => void; watched: Element[] }> = [];
const real = globalThis.ResizeObserver;

beforeEach(() => {
  watchers = [];
  globalThis.ResizeObserver = class {
    private readonly watcher: (typeof watchers)[number];
    constructor(notify: () => void) {
      this.watcher = { notify, watched: [] };
    }
    observe(item: Element) {
      if (this.watcher.watched.push(item) === 1) watchers.push(this.watcher);
    }
    unobserve() {}
    disconnect() {
      watchers = watchers.filter((item) => item !== this.watcher);
    }
  } as unknown as typeof ResizeObserver;
});

afterEach(() => {
  globalThis.ResizeObserver = real;
});

const resize = () => {
  for (const { notify } of watchers) notify();
};

/** A box whose picked row is shown at `wanted.at`. */
function box(pinned?: Element) {
  const element = document.createElement('div');
  const wanted = { at: 128 };
  const stop = keepInView(element, 'scrollTop', () => wanted.at, pinned);
  return { element, wanted, stop };
}

test('the picked row is shown at once, and again when the box changes size', () => {
  const { element, wanted } = box();
  expect(element.scrollTop).toBe(128);

  // The pane took its width, so the row is shown somewhere else. The browser moved the box on
  // its own meanwhile: a scroll event with no input from the reader ends nothing.
  wanted.at = 0;
  element.scrollTop = 146;
  element.dispatchEvent(new Event('scroll'));
  resize();
  expect(element.scrollTop).toBe(0);
});

test('a head pinned over the rows is watched with the box', () => {
  const head = document.createElement('div');
  const { element } = box(head);
  expect(watchers.map((item) => item.watched)).toEqual([[element, head]]);
});

test.each(['wheel', 'touchmove', 'pointerdown', 'keydown'])(
  'a reader who scrolls with %s is left where they are',
  (input) => {
    const { element, wanted } = box();
    element.dispatchEvent(new Event(input));
    element.scrollTop = 900;
    wanted.at = 40;
    resize();
    expect(element.scrollTop).toBe(900);
  },
);

test('stopping it ends the watch and the listening', () => {
  const { element, wanted, stop } = box();
  stop();
  expect(watchers).toHaveLength(0);
  wanted.at = 0;
  resize();
  expect(element.scrollTop).toBe(128);
});
