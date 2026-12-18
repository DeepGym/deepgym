import { JudgedScore, StatusBadge, VerdictBadge } from '@/components/ui/status-badge';
import type { Grade, TraceDetail } from '@/lib/types';

/** How a trace was judged, in a word: the badge every page shows a verdict with, alone. */
export function TraceVerdictBadge({ trace }: { trace: Pick<Grade, 'has_verdict' | 'passed'> }) {
  return <VerdictBadge verdict={{ ...trace, error_type: null }} />;
}

/**
 * How a trace's own page says it went: its verdict badge, then its score, as in "pass 1.00". One
 * with no result yet reads running: the API opens such a trace only while its job is running it.
 */
export function TraceOutcome({ detail }: { detail: TraceDetail }) {
  if (detail.status === 'incomplete') return <StatusBadge status="running" />;
  return (
    <>
      <VerdictBadge verdict={detail} />
      <JudgedScore run={detail} className="text-body-2-medium" />
    </>
  );
}
