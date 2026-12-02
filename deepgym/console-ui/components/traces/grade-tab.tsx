'use client';

import { RiScales3Line } from '@remixicon/react';
import { Chip } from '@/components/base/badges/chip';
import { CasesTable } from '@/components/runs/cases-table';
import { RewardComponents } from '@/components/runs/score-breakdown';
import { EmptyState } from '@/components/ui/empty-state';
import { VerdictBadge } from '@/components/ui/status-badge';
import { formatScore } from '@/lib/format';
import type { TraceDetail } from '@/lib/types';
import { ExpandableText } from './expandable-text';

const heading = 'mb-2 text-section-label text-text-tertiary';
const inset = 'rounded-xl bg-background-secondary-default px-3 py-2';

/**
 * How the episode was graded, beyond the verdict and score the header shows: whether the verifier
 * was cut short, its output, the reward components and cases, then every earlier grade of the
 * same final state, oldest first.
 */
export function GradeTab({ detail }: { detail: TraceDetail }) {
  const { result, prior_results: prior } = detail.trace;
  const components = result?.reward_components ?? {};
  const details =
    result?.truncated || result?.output || Object.keys(components).length > 0 || result?.cases?.length;
  if (!details && prior.length === 0) {
    return (
      <EmptyState icon={RiScales3Line} title={result ? 'No grading details' : 'No grade recorded'}>
        {result
          ? 'The verifier reported no output, reward components or cases for this grade.'
          : "The final verifier's output, reward components and cases show here once the episode is graded."}
      </EmptyState>
    );
  }
  return (
    <div className="flex flex-col gap-5">
      {result?.truncated && (
        <Chip variant="caption" color="orange" className="self-start">
          truncated: the verifier's run was cut short
        </Chip>
      )}
      {result?.output && (
        <section>
          <h3 className={heading}>Verifier output</h3>
          <ExpandableText text={result.output} mono className={inset} />
        </section>
      )}
      {Object.keys(components).length > 0 && (
        <section>
          <h3 className={heading}>Reward components</h3>
          <div className="-mx-4 border-b border-separator-border">
            <RewardComponents components={components} />
          </div>
        </section>
      )}
      {result?.cases && result.cases.length > 0 && (
        <section>
          <h3 className={heading}>Cases</h3>
          <div className="-mx-4">
            <CasesTable cases={result.cases} />
          </div>
        </section>
      )}
      {prior.length > 0 && (
        <section>
          <h3 className={heading}>Earlier grades of the same final state, oldest first</h3>
          <ol className="-mx-4 divide-y divide-separator-border border-y border-separator-border">
            {prior.map((earlier, index) => (
              <li key={index} className="flex flex-col gap-1.5 px-4 py-3">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-caption-1-medium text-text-tertiary">Grade {index + 1}</span>
                  <span className="font-mono text-body-2-medium tabular-nums">
                    {formatScore(detail.prior_grades[index].score)}
                  </span>
                  <VerdictBadge verdict={detail.prior_grades[index]} />
                </div>
                {earlier.output && <ExpandableText text={earlier.output} mono className={inset} />}
              </li>
            ))}
          </ol>
        </section>
      )}
    </div>
  );
}
