import { VerdictBadge } from '@/components/ui/status-badge';
import { noVerdictHint } from '@/lib/trace';
import type { Grade, TraceRow } from '@/lib/types';
import { cx } from '@/utils/cx';

/**
 * How a trace was judged, in a word: the badge every page shows a verdict with, alone. In a list
 * the error type of a trace nothing judged has a place of its own (`NoVerdictType`).
 */
export function TraceVerdictBadge({ trace }: { trace: Pick<Grade, 'has_verdict' | 'passed'> }) {
  return <VerdictBadge verdict={{ ...trace, error_type: null }} />;
}

/**
 * Why nothing judged a trace, in a word: its error type in quiet type, with the whole reason on
 * hover. For a trace that has no verdict and names an error type; the caller checks.
 */
export function NoVerdictType({ trace, className }: { trace: TraceRow; className?: string }) {
  return (
    <span
      title={noVerdictHint(trace) ?? undefined}
      className={cx('font-mono text-caption-1-medium text-text-tertiary', className)}
    >
      {trace.error_type}
    </span>
  );
}
