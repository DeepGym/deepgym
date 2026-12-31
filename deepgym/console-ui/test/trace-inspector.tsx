/** The trace page opened on a trace, and how a test reads its tabs, its open panel and its address. */

import type { ReactNode } from 'react';
import type { TraceDetail } from '@/lib/types';
import { fakeFetch, render, settle } from './dom';
import { navigation } from './navigation';
import { png } from './screenshots';

// After the navigation mock, so the page reads ?id= and ?tab= from it.
const { TraceInspector } = await import('@/components/traces/trace-inspector');

/**
 * Open the page of `trace` (with `query` after its id); returns every URL it asked for. The
 * navigation stand-in keeps the query it was given, so a test opens the tab it wants to read.
 * `around` puts the page into something, such as a router of the test's own.
 */
export async function open(trace: TraceDetail, query = '', around = (page: ReactNode) => page) {
  navigation.reset('/traces/detail/', `id=${trace.id}${query}`);
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    if (url === `/api/traces/${trace.id}?screenshots=url`) return Response.json(trace);
    // No QA report, and no environment the server lists: the header says what the trace recorded.
    if (url.startsWith('/api/qa?') || url === '/api/environments') return Response.json([]);
    if (url.endsWith('/screenshot')) return png();
    return undefined;
  });
  await render(around(<TraceInspector />));
  await settle();
  return requested;
}

export const text = (selector: string) => document.querySelector(selector)?.textContent ?? '';
/** The names of the page's tabs, in order, each with its count when it has one. */
export const tabs = () =>
  [...document.querySelectorAll('header [role="tab"]')].map((item) => item.textContent);
export const tab = (name: string) =>
  [...document.querySelectorAll('header [role="tab"]')].find((item) => item.textContent?.startsWith(name));
export const openTab = () => text('header [role="tab"][aria-selected="true"]');
export const panel = () => text('[role="tabpanel"]');
/** The query of the last URL the page replaced its own with. */
export const replaced = () => navigation.router.replace.mock.calls.at(-1)?.[0].split('?')[1];
