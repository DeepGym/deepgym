/**
 * A stand-in for the browser's IntersectionObserver, which happy-dom leaves empty: the test says
 * what is in view, and tells the page when that changes.
 */

import { act } from 'react';
import { settle } from './dom';

/** Whether an element is in view: every one, unless a test narrows it. */
let inView: (target: Element) => boolean = () => true;
/** What each live observer watches, so a test can report a scroll. */
const watching = new Map<IntersectionObserverCallback, Element[]>();

function tell(report: IntersectionObserverCallback, targets: Element[]) {
  // As a browser reports an element that changed twice before it could say so: both changes, in
  // the order they happened, so the last one is where the element is now.
  const entries = targets.flatMap((target) =>
    [!inView(target), inView(target)].map((isIntersecting) => ({ target, isIntersecting })),
  );
  // Only the two fields the page reads; the observer itself is never read.
  report(entries as IntersectionObserverEntry[], null as unknown as IntersectionObserver);
}

class FakeObserver implements IntersectionObserver {
  readonly root = null;
  readonly rootMargin = '';
  readonly scrollMargin = '';
  readonly thresholds = [];
  constructor(private readonly report: IntersectionObserverCallback) {
    watching.set(report, []);
  }
  observe(target: Element) {
    watching.get(this.report)?.push(target);
    tell(this.report, [target]);
  }
  unobserve(target: Element) {
    const targets = watching.get(this.report) ?? [];
    watching.set(this.report, targets.toSpliced(targets.indexOf(target), 1));
  }
  disconnect() {
    watching.delete(this.report);
  }
  takeRecords() {
    return [];
  }
}

const BrowserObserver = globalThis.IntersectionObserver;

/** Start a test: the stand-in, with `shows` saying what is in view (everything, unless given). */
export function fakeInView(shows: (target: Element) => boolean = () => true) {
  inView = shows;
  watching.clear();
  globalThis.IntersectionObserver = FakeObserver;
}

/** Scroll, so that what is in view is what `shows` says. */
export async function scrollInView(shows: (target: Element) => boolean) {
  inView = shows;
  await act(async () => {
    for (const [report, targets] of watching) tell(report, targets);
  });
  await settle();
}

/** End a test: the browser's own observer back. */
export function realInView() {
  globalThis.IntersectionObserver = BrowserObserver;
}

/** The step whose row, cell or thumb holds `target`: what a test's rule for what is in view goes by. */
export const stepOf = (target: Element) => Number(target.closest('[data-step]')?.getAttribute('data-step'));
