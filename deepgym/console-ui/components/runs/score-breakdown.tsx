'use client';

import { RiArrowDownSLine, RiListCheck3 } from '@remixicon/react';
import { useId, useState } from 'react';
import { Chip } from '@/components/base/badges/chip';
import { Card } from '@/components/ui/card';
import { Collapse } from '@/components/ui/collapse';
import { EmptyState } from '@/components/ui/empty-state';
import { Notice, verdictTone } from '@/components/ui/notice';
import { ScoreBar } from '@/components/ui/score-bar';
import type { RunResult } from '@/lib/types';
import { verdictLine } from '@/lib/verdict';
import { cx } from '@/utils/cx';
import { CasesTable } from './cases-table';

const ROW = 'flex min-h-11 w-full items-center gap-3 border-t border-separator-border px-4 py-2';

/** Each reward component the verifier reported, as a hairline row with its score bar. */
export function RewardComponents({ components }: { components: Record<string, number> }) {
  return (
    <ul aria-label="Reward components">
      {Object.entries(components).map(([name, value]) => (
        <li key={name} className={ROW}>
          <span className="min-w-0 flex-1 font-mono text-body-2-medium break-all text-text-primary">
            {name}
          </span>
          <ScoreBar score={value} />
        </li>
      ))}
    </ul>
  );
}

/**
 * What the score is made of: each reward component the verifier reported, then its test
 * cases as a row with pass/fail counts that expands into per-case verdicts (open when the run failed).
 * Verifiers report components as plain numbers, without weights or the cases behind them.
 */
export function ScoreBreakdown({ result }: { result: RunResult }) {
  const cases = result.cases ?? [];
  const failed = cases.filter((item) => !item.passed).length;
  const components = result.reward_components ?? {};
  const [open, setOpen] = useState(!result.passed);
  const tableId = useId();

  return (
    <Card title="Score breakdown" flush>
      <div className="px-4 pb-3">
        <Notice tone={verdictTone(result.passed)}>
          {verdictLine('Run', result.passed, failed, cases.length, 'case')}
        </Notice>
      </div>
      {Object.keys(components).length === 0 && cases.length === 0 && (
        <EmptyState icon={RiListCheck3} title="This verifier reports no reward components or cases" />
      )}
      <RewardComponents components={components} />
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
            <ScoreBar score={cases.reduce((sum, item) => sum + item.score, 0) / cases.length} />
            <span className="ms-auto flex flex-wrap items-center justify-end gap-1.5">
              {cases.length > failed && (
                <Chip variant="caption" color="lime">
                  {cases.length - failed} pass
                </Chip>
              )}
              {failed > 0 && (
                <Chip variant="caption" color="rose">
                  {failed} fail
                </Chip>
              )}
              <span className="text-caption-1-medium text-text-secondary">
                {cases.length} {cases.length === 1 ? 'case' : 'cases'}
              </span>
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
              <CasesTable cases={cases} />
            </div>
          </Collapse>
        </>
      )}
    </Card>
  );
}
