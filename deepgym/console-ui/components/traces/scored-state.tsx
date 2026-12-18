'use client';

import type { TraceDetail } from '@/lib/types';
import { fullMarks } from '@/lib/verdict';
import { CheckRows } from './check-grid';
import { RewardInset } from './reward-inset';
import { NOTE, SECTION, SECTION_TITLE } from './styles';

/**
 * What the final verifier checked on the end state: a computer-use verifier reads the state the
 * app saved, not the screenshots. Without a verdict nothing was graded, and the result of an
 * unjudged trace holds a placeholder, so none of it is read. The page header gives the reason
 * there is no verdict, once.
 */
export function ScoredState({ detail }: { detail: TraceDetail }) {
  const result = detail.trace.result;
  const cases = result?.cases ?? [];
  const components = result?.reward_components ?? {};
  return (
    <section aria-label="The app's saved state, graded" className={SECTION}>
      <h2 className={SECTION_TITLE}>The app's saved state, graded</h2>
      {detail.status === 'incomplete' ? (
        <p className={NOTE}>Not graded yet: the episode is still running.</p>
      ) : !detail.has_verdict ? (
        <p className={NOTE}>Nothing was graded: no verifier judged the end state.</p>
      ) : cases.length > 0 ? (
        <CheckRows cases={cases} unscored={fullMarks(detail)} />
      ) : Object.keys(components).length > 0 ? (
        <RewardInset components={components} />
      ) : (
        <p className={NOTE}>
          The verifier reported a score with no per-check results. The Grade tab has its output.
        </p>
      )}
    </section>
  );
}
