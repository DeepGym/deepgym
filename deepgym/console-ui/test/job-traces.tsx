/**
 * The Traces tab of the job page, for its tests: open a job on it, follow the address it writes,
 * bring its cards on screen, and read what it shows.
 */

import { act } from 'react';
import type { JobDetail } from '@/lib/types';
import { cleanup, fakeFetch, render, settle } from '@/test/dom';
import { jobPath } from '@/test/jobs';
import { address, navigation } from '@/test/navigation';

// After the navigation mock, so the page gets the recording router.
const { JobDetailPage } = await import('@/components/jobs/job-detail-page');

/** What each observer watches, so a test can bring the watched cards on screen. */
let watches: { callback: IntersectionObserverCallback; elements: Element[] }[] = [];

/** Stands in for IntersectionObserver (links watch themselves too): nothing is on screen until `scrollIntoView`. */
class FakeObserver {
  watch: (typeof watches)[number];
  constructor(callback: IntersectionObserverCallback) {
    this.watch = { callback, elements: [] };
    watches.push(this.watch);
  }
  observe(element: Element) {
    this.watch.elements.push(element);
  }
  unobserve(element: Element) {
    this.watch.elements = this.watch.elements.filter((other) => other !== element);
  }
  disconnect() {
    this.watch.elements = [];
  }
}

const realObserver = globalThis.IntersectionObserver;

/**
 * For `afterEach` in a file that calls `open`: `cleanup`, then the real observer back with
 * nothing watched.
 */
export function close() {
  cleanup();
  watches = [];
  globalThis.IntersectionObserver = realObserver;
}

/** Bring every watched card on screen, then settle. */
export async function scrollIntoView() {
  await act(async () => {
    for (const { callback, elements } of watches) {
      const entries = elements.map((target) => ({ target, isIntersecting: true }));
      callback(entries as IntersectionObserverEntry[], {} as IntersectionObserver);
    }
  });
  await settle();
}

/** The page `open` rendered, so `follow` can hand it the address it asked for. */
let page: Awaited<ReturnType<typeof render>>;

/**
 * Open a job. A screenshot answers as a PNG, unless `screens` is false, and any other path but the
 * job's own as a 404.
 */
export async function open(job: JobDetail, query = '', screens = true) {
  navigation.reset('/jobs/detail/', `id=${job.id}${query}`);
  globalThis.IntersectionObserver = FakeObserver as unknown as typeof IntersectionObserver;
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    if (screens && url.endsWith('/screenshot')) return new Response(new Blob(['png'], { type: 'image/png' }));
    return url === jobPath(job)
      ? Response.json(job)
      : Response.json({ detail: 'Not found' }, { status: 404 });
  });
  page = await render(<JobDetailPage />);
  await settle();
  return requested;
}

/**
 * Give the page the address it last asked for, as the router would, so it reads its query again:
 * the page `open` rendered, or `shown` where a test rendered its own.
 */
export async function follow(shown = page) {
  navigation.search = new URLSearchParams(address()?.split('?')[1] ?? '');
  await shown.rerender(<JobDetailPage />);
  await settle();
}

/** Every trace card, in the order the page lists them, and what each says. */
export const cards = () => [...document.querySelectorAll('ul[aria-label^="Runs"] > li')];
export const cardText = () => cards().map((card) => card.textContent ?? '');
/** What the chosen option of the control labelled `group` says. */
export const checked = (group: string) =>
  document.querySelector(`[role="radiogroup"][aria-label="${group}"] [aria-checked="true"]`)?.textContent;
/** What each verdict strip says: the job's own first, then one for each group. */
export const strips = () =>
  [...document.querySelectorAll('[role="img"]')].map((strip) => strip.getAttribute('aria-label'));
