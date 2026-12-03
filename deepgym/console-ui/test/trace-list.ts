/** The trace list's answers from the server, and how a test reads the cards on screen. */

import type { EnvironmentSummary, TracePage, TraceRow } from '@/lib/types';
import { row, tracePage, UNJUDGED } from './traces';

/** Every value the list's filters offer. */
const FACETS: TracePage['facets'] = {
  environments: ['other', 'write_notes'],
  agents: ['react-shell'],
  models: ['Qwen/Qwen3-8B'],
};

/** The server's answer with a page of the list; `left` is what it stores but left out of it. */
export const page = (
  traces: TraceRow[],
  total = traces.length,
  left: Partial<Pick<TracePage, 'conflicts' | 'unreadable' | 'unreadable_files'>> = {},
) => Response.json(tracePage(traces, { total, facets: FACETS, ...left }));

/**
 * The server for a test of the list: the environments it lists at `/api/environments` (none, so a
 * card goes by the name its trace recorded), and `answer` for every other path.
 */
export const serving =
  (answer: (url: string) => Response | undefined, environments: EnvironmentSummary[] = []) =>
  (url: string) =>
    url === '/api/environments' ? Response.json(environments) : answer(url);

/** Nothing judged it. */
export const crashed = row('crashed', { ...UNJUDGED, environment: 'other' });
/** Judged and failed: a real 0. */
export const zero = row('zero', { verdict: 'fail', passed: false, score: 0, environment: 'zero_env' });

// By the path's start: next/link writes it with the export's trailing slash only in a build.
const links = () => [...document.querySelectorAll('li a[href^="/traces/detail"]')];
/** The ids of the cards on screen, in order. */
export const cards = () => links().map((item) => item.getAttribute('href')?.split('id=')[1]);
/** The link that names the card of trace `id`. */
export const link = (id: string) => links().find((item) => item.getAttribute('href')?.endsWith(`id=${id}`));
/** The text of that card. */
export const card = (id: string) => link(id)?.closest('li')?.textContent;
