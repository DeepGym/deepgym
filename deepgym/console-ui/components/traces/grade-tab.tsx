'use client';

import { Notice } from '@/components/ui/notice';
import { JudgedScore, VerdictBadge } from '@/components/ui/status-badge';
import { formatCount, plural } from '@/lib/format';
import { gradeChecks } from '@/lib/grade-checks';
import type { TraceDetail } from '@/lib/types';
import { CheckGrid, FailedChecks } from './check-grid';
import { ExpandableText } from './expandable-text';
import { QAPanel } from './qa-panel';
import { RewardInset } from './reward-inset';
import { INSET, NOTE, SECTION, SECTION_TITLE } from './styles';

/** Every earlier grade of the same final state, oldest first, each with its verdict and its output. */
function PriorGrades({ detail }: { detail: TraceDetail }) {
  const prior = detail.trace.prior_results;
  if (prior.length === 0) return null;
  return (
    <section className={SECTION}>
      <h2 className={SECTION_TITLE}>Earlier grades of the same final state, oldest first</h2>
      <ol className="divide-y divide-separator-border">
        {prior.map((earlier, nth) => {
          const grade = detail.prior_grades[nth];
          return (
            <li key={nth} className="flex flex-col gap-2 py-2 first:pt-0 last:pb-0">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-caption-1-medium text-text-tertiary">Grade {nth + 1}</span>
                <VerdictBadge verdict={grade} />
                <JudgedScore run={grade} className="text-body-2-medium" />
              </div>
              {earlier.output && <ExpandableText text={earlier.output} mono className={INSET} />}
            </li>
          );
        })}
      </ol>
    </section>
  );
}

/** The title of the checks: why the run failed when it did and checks failed, else how they went. */
function checksTitle(failed: number, total: number, why: boolean): string {
  if (why) return `Why it failed: ${formatCount(failed)} of ${plural(total, 'check')} failed`;
  if (failed === 0) return `Checks: all ${formatCount(total)} passed`;
  return `Checks: ${formatCount(failed)} of ${formatCount(total)} failed`;
}

interface GradeTabProps {
  detail: TraceDetail;
  /** Show a step, by its 0-based position. */
  onSelect: (position: number) => void;
}

/**
 * How the episode was graded: the verdict, each check the final verifier made (open one for what
 * it expected and what it got), the reward components, the verifier's output, every earlier
 * grade of the same final state, then the trace audit (`QAPanel`). A run that failed says why
 * first: each failed check in plain words. A verifier that reported no checks but printed a
 * list of them is read for it (`gradeChecks`), and the tab says so. The verdict and
 * score come from the trace's own grade; the raw result of an unjudged trace holds a placeholder
 * 0 and is never read as a score here. Why a trace has no verdict is said once, in the page header.
 */
export function GradeTab({ detail, onSelect }: GradeTabProps) {
  const { trace } = detail;
  const { result } = trace;
  const { checks: cases, printed } = result ? gradeChecks(result) : { checks: [], printed: false };
  const components = result?.reward_components ?? {};
  const failed = cases.filter((item) => !item.passed).length;
  const why = detail.passed === false && failed > 0;
  const bare =
    detail.has_verdict && !result?.output && cases.length === 0 && Object.keys(components).length === 0;
  return (
    <div className="flex flex-col gap-4">
      <div className={SECTION}>
        <div className="flex flex-wrap items-center gap-2">
          <VerdictBadge verdict={detail} />
          <JudgedScore run={detail} className="text-body-2-medium" />
        </div>
        {/* A line of its own: a second coloured badge beside the verdict would compete with it. */}
        {result?.truncated && (
          <Notice tone="warning">
            Truncated: a turn, time, cost, output or token limit, or the environment's step limit, ended the
            episode before the agent finished.
          </Notice>
        )}
        {bare && <p className={NOTE}>The verifier reported a score with no output, checks or components.</p>}
      </div>
      {detail.has_verdict && cases.length > 0 && (
        <section className={SECTION}>
          <h2 className={SECTION_TITLE}>{checksTitle(failed, cases.length, why)}</h2>
          {failed > 0 && <FailedChecks cases={cases} />}
          <CheckGrid cases={cases} />
          {printed && (
            <p className={NOTE}>Read from what the verifier printed: it reported no checks of its own.</p>
          )}
        </section>
      )}
      {/* Like the checks, components are a grade: an unjudged result's are placeholders, never drawn as bars. */}
      {detail.has_verdict && Object.keys(components).length > 0 && (
        <section className={SECTION}>
          <h2 className={SECTION_TITLE}>Reward components</h2>
          <RewardInset components={components} />
        </section>
      )}
      {result?.output && (
        <section className={SECTION}>
          <h2 className={SECTION_TITLE}>Verifier output</h2>
          <ExpandableText text={result.output} mono className={INSET} />
        </section>
      )}
      {result?.stderr && (
        <section className={SECTION}>
          <h2 className={SECTION_TITLE}>Verifier stderr</h2>
          <ExpandableText text={result.stderr} mono className={INSET} />
        </section>
      )}
      <PriorGrades detail={detail} />
      <section className={SECTION}>
        {/* Not "QA": that is the gate an environment passes, and this checks one trace. */}
        <h2 className={SECTION_TITLE}>Trace audit</h2>
        <QAPanel
          traceId={detail.id}
          onSelectStep={(step) => {
            // The checks read the trace file as it is now, so on a running episode a finding can
            // cite a step this page has not loaded yet: there is nothing to select until it has.
            const position = trace.steps.findIndex((item) => item.index === step);
            if (position >= 0) onSelect(position);
          }}
        />
      </section>
    </div>
  );
}
