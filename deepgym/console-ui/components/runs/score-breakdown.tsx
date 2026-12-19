'use client';

import { RiArrowDownSLine } from '@remixicon/react';
import { useId, useState } from 'react';
import { Card } from '@/components/ui/card';
import { Collapse } from '@/components/ui/collapse';
import { EmptyState } from '@/components/ui/empty-state';
import { Notice, verdictTone } from '@/components/ui/notice';
import { ScoreBar } from '@/components/ui/score-bar';
import { formatCount, formatScore, plural } from '@/lib/format';
import type { RunResult } from '@/lib/types';
import { fullMarks, verdictLine } from '@/lib/verdict';
import { cx } from '@/utils/cx';
import { CasesTable } from './cases-table';

const ROW = 'flex min-h-11 w-full items-center gap-3 border-t border-separator-border px-4 py-2';

interface RewardComponentsProps {
  components: Record<string, number>;
  /** False when nothing judged the run: the values are what it left behind, shown without a score bar. */
  graded?: boolean;
}

/** Each reward component the verifier reported, as a hairline row with its score bar. */
export function RewardComponents({ components, graded = true }: RewardComponentsProps) {
  return (
    <ul aria-label="Reward components">
      {Object.entries(components).map(([name, value]) => (
        <li key={name} className={ROW}>
          <span className="min-w-0 flex-1 font-mono text-body-2-medium break-all text-text-primary">
            {name}
          </span>
          {graded ? (
            <ScoreBar score={value} />
          ) : (
            <span className="text-caption-1-medium text-text-tertiary tabular-nums">
              {formatScore(value)}
            </span>
          )}
        </li>
      ))}
    </ul>
  );
}

/**
 * What the score is made of: each reward component the verifier reported, then its test
 * cases as a row with how many passed that expands into per-case verdicts (open when the run failed).
 * Verifiers report components as plain numbers, without weights or the cases behind them.
 * The score is the verifier's alone: the cases are counted, never averaged into a second score.
 * In a run that passed at full marks (`fullMarks`) a case that did not pass lowered nothing, so it
 * reads not scored, as on the Grade tab.
 * Without a verdict the result's score and pass are a placeholder 0 and fail, so they are never
 * read: the same rows are diagnostics, with no score bar and no pass count.
 */
export function ScoreBreakdown({ result }: { result: RunResult }) {
  const graded = result.has_verdict;
  const cases = result.cases ?? [];
  const passing = cases.filter((item) => item.passed).length;
  const components = result.reward_components ?? {};
  const [open, setOpen] = useState(graded && !result.passed);
  const tableId = useId();

  return (
    <Card title={graded ? 'Score breakdown' : 'Verifier diagnostics'} flush>
      <div className="px-4 pb-3">
        {graded ? (
          <Notice tone={verdictTone(result.passed)}>
            {verdictLine('Run', result.passed, passing, cases.length, 'case')}
            {/* A zero beside cases that passed needs its reason said. */}
            {result.score === 0 &&
              passing > 0 &&
              `. The verifier gave no credit for the ${passing} that passed, so the score is ${formatScore(0)}.`}
          </Notice>
        ) : (
          <Notice tone="neutral">
            Not graded: anything below is what the run left behind before it stopped, not a score.
          </Notice>
        )}
      </div>
      {Object.keys(components).length === 0 && cases.length === 0 && (
        <div className="px-4 pb-2">
          <EmptyState title="This verifier reports no reward components or cases" />
        </div>
      )}
      <RewardComponents components={components} graded={graded} />
      {cases.length > 0 && (
        <>
          <button
            type="button"
            aria-expanded={open}
            aria-controls={tableId}
            onClick={() => setOpen((value) => !value)}
            className={cx(
              ROW,
              'cursor-pointer text-start outline-none transition-colors hover:bg-background-secondary-hover focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-border-focus-ring',
            )}
          >
            <span className="font-mono text-body-2-medium text-text-primary">cases</span>
            <span className="ms-auto text-caption-1-medium text-text-secondary tabular-nums">
              {graded && `${formatCount(passing)} of `}
              {plural(cases.length, 'case')}
              {graded && ' passed'}
            </span>
            <RiArrowDownSLine
              aria-hidden
              className={cx(
                'size-4 shrink-0 text-foreground-icon-secondary transition-transform',
                open && 'rotate-180',
              )}
            />
          </button>
          <Collapse open={open} id={tableId}>
            <div className="border-t border-separator-border">
              <CasesTable cases={cases} graded={graded} unscored={fullMarks(result)} />
            </div>
          </Collapse>
        </>
      )}
    </Card>
  );
}
