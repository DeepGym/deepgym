import { ErrorTypeName } from '@/components/ui/explained-name';
import { VerdictBadge } from '@/components/ui/status-badge';
import type { Grade } from '@/lib/types';
import { cx } from '@/utils/cx';

/**
 * How a trace was judged, in a word: the badge every page shows a verdict with, alone. In a list
 * the error type of a trace nothing judged has a place of its own (`NoVerdictType`).
 */
export function TraceVerdictBadge({ trace }: { trace: Pick<Grade, 'has_verdict' | 'passed'> }) {
  return <VerdictBadge verdict={{ ...trace, error_type: null }} />;
}

/**
 * Why nothing judged a trace, in a word: its error type in quiet type, cut where it does not fit,
 * with what it means for a trace with no verdict in its tooltip. For a trace that has no verdict;
 * the caller checks.
 */
export function NoVerdictType({ errorType, className }: { errorType: string; className?: string }) {
  return (
    <ErrorTypeName
      errorType={errorType}
      hasVerdict={false}
      cut
      className={cx('text-caption-1-medium text-text-tertiary', className)}
    />
  );
}
