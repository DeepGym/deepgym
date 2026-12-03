/**
 * The QA report page, for its tests: open the page of one report as the API serves it, and read
 * its checks.
 */

import type { QAReport } from '@/lib/types';
import { bodyRows, fakeFetch, render, settle, wideCellTexts } from '@/test/dom';
import { navigation } from '@/test/navigation';
import { reportPath } from '@/test/qa';

// After the navigation mock, so the page reads ?env= from it.
const { QAReportPage } = await import('@/components/qa/qa-report-page');

/** Open the report page of `shown`, served as the API answers: a list holding that one report. */
export async function open(shown: QAReport) {
  navigation.reset('/qa/detail/', `env=${encodeURIComponent(shown.environment)}`);
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    return Response.json(url === reportPath(shown.environment) ? [shown] : []);
  });
  await render(<QAReportPage />);
  await settle();
  return requested;
}

/**
 * Every check the table lists, as what its cells say with room for every column: the copy of the
 * details that a narrow table shows under the check's name is left out.
 */
export const rows = () => bodyRows().map(wideCellTexts);
