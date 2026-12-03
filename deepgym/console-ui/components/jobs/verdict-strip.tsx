import { type VerdictTone, VerdictTrack } from '@/components/ui/verdict-bar';
import { type Outcome, stripLabel, verdictSegments } from '@/lib/job-stats';
import type { JobTotals } from '@/lib/types';
import { cx } from '@/utils/cx';

/** An outcome as a share of the shared bar: no verdict is its hatch, not finished its neutral fill. */
const TONE: Record<Outcome, VerdictTone> = {
  pass: 'pass',
  partial: 'partial',
  fail: 'fail',
  'no-verdict': 'none',
  pending: 'pending',
};

interface VerdictStripProps {
  /** A job's or an environment's totals; the job page fills in partial and the reasons (`withEpisodes`). */
  totals: JobTotals;
  /** The width of the bar. */
  className?: string;
}

/**
 * Episodes as the shared verdict bar, each share as wide as its count: pass, partial, fail, no
 * verdict (hatched) and not finished. Its name and tooltip say the counts in words, with the
 * reasons for no verdict; "n graded, k no verdict" follows, the second part only when there is
 * one. It stays on one line (so a table column is as wide as it) unless its box is narrower, where
 * the counts go under the bar.
 */
export function VerdictStrip({ totals, className }: VerdictStripProps) {
  const label = stripLabel(totals);
  return (
    <span title={label} className="inline-flex w-max max-w-full flex-wrap items-center gap-x-2 gap-y-1">
      <VerdictTrack
        narrow
        label={label}
        shares={verdictSegments(totals).map(({ kind, count }) => ({ tone: TONE[kind], count, word: kind }))}
        className={cx('shrink-0', className)}
      />
      <span className="text-caption-1-regular whitespace-nowrap text-text-secondary tabular-nums">
        {totals.judged} graded
        {totals.no_verdict > 0 && <span className="text-verdict-none">, {totals.no_verdict} no verdict</span>}
      </span>
    </span>
  );
}
