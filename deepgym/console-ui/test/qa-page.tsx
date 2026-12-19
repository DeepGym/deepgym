/**
 * The QA page, for its tests: open it against the reports and the registry the API serves, and
 * read the rows of its table.
 */

import type { QAReport } from '@/lib/types';
import { bodyRows, fakeFetch, render, settle, wideCellTexts } from '@/test/dom';
import '@/test/navigation';
import { env } from '@/test/runs-page';

// After the navigation mock, so the page reads ?show= and ?env= from it.
export const { QAPage } = await import('@/components/qa/qa-page');

/**
 * Open the page against the reports, newest first as the server lists them, the registry's
 * environments (the ones the reports name, unless the test lists others) and the gyms your runs
 * name that the registry does not hold.
 */
export async function open(
  reports: QAReport[],
  registry = reports.map((item) => item.environment),
  unregistered: string[] = [],
) {
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    if (url === '/api/unregistered') return Response.json(unregistered);
    return Response.json(url === '/api/qa' ? reports : registry.map((id) => env(id)));
  });
  await render(<QAPage />);
  await settle();
  return requested;
}

/** Each row as a table with room says it: the environment, its status, the gate's marks, the reason. */
export const rows = () =>
  bodyRows().map((item) => {
    const [name, status, gate, reason] = wideCellTexts(item);
    return [name, status, gate, reason];
  });

/** The line beside the filter: how many environments a check ran for, of all of them. */
export const summary = () =>
  [...document.querySelectorAll('span')].find((item) => /^\d+ of \d+ checked/.test(item.textContent ?? ''))
    ?.textContent;
