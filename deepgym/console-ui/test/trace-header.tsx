/** The top of a trace page on its own, and how a test reads its bar. */

import './navigation';
import { TraceHeader } from '@/components/traces/trace-header';
import type { QAReport, TraceDetail } from '@/lib/types';
import { fakeFetch, render, settle } from './dom';

/** What the server answers the header with; a route left out fails. */
interface Served {
  reports?: QAReport[];
}

/** Render the header of `trace` against a server that answers with `served`. */
export async function show(trace: TraceDetail, { reports }: Served = {}) {
  fakeFetch((url) => {
    if (url === `/api/qa?environment=${trace.environment}` && reports) return Response.json(reports);
    return Response.json({ detail: 'store unreadable' }, { status: 500 });
  });
  await render(<TraceHeader detail={trace} tabs={null} />);
  await settle();
}

/** The top bar as it reads from its first word to its last: the trail, the headline, then the actions. */
export const bar = () => document.querySelector('header div')?.textContent ?? '';

/**
 * The QA gate link, to the report page of the trace's environment (Next drops the trailing slash of
 * its path outside a build).
 */
export const gateLink = () =>
  document.querySelector<HTMLAnchorElement>('a[href^="/qa/detail"][href$="?env=write_notes"]');

/** What the QA gate link says. */
export const gate = () => gateLink()?.textContent;
