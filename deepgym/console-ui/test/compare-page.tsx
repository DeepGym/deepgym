/**
 * The compare page, for its tests: open it at an address against the made-up server of
 * `test/compare.ts`, and read the tasks it lists.
 */

import { scene } from '@/test/compare';
import { EVAL_A, EVAL_B } from '@/test/compare-runs';
import { fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';

// After the navigation mock, so the page gets the recording router.
const { ComparePage } = await import('@/components/compare/compare-page');

/** The query that names the two evals: A, the baseline, and B, the candidate. */
export const PAIR = `a=${EVAL_A}&b=${EVAL_B}`;

/** The tasks listed, by name, in order. */
export const tasks = () =>
  [...document.querySelectorAll('[aria-label="Tasks"] tbody [role="row"]')].map((row) =>
    row.getAttribute('data-key'),
  );

/** Open the page at `search` against a server that answers `answers` and holds anything else. */
export async function open(search: string, answers: Record<string, unknown> = scene) {
  navigation.reset('/runs/compare/', search);
  const asked: string[] = [];
  fakeFetch((url) => {
    asked.push(url);
    return url in answers ? Response.json(answers[url]) : undefined;
  });
  const page = await render(<ComparePage />);
  await settle();
  return { asked, ...page };
}
