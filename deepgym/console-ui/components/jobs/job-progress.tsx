import { episodesDone } from '@/lib/job-stats';
import type { JobTotals } from '@/lib/types';
import { cx } from '@/utils/cx';

/** Episodes done out of all of a job's, as a thin bar and a count; the bar fills its row. */
export function JobProgress({ totals, className }: { totals: JobTotals; className?: string }) {
  const done = episodesDone(totals);
  return (
    <div className={cx('flex items-center gap-2', className)}>
      <div
        role="progressbar"
        aria-label="Episodes done"
        aria-valuemin={0}
        aria-valuemax={totals.episode_count}
        aria-valuenow={done}
        className="h-1.5 min-w-12 flex-1 overflow-hidden rounded-full bg-background-tertiary-default"
      >
        <div
          className="h-full rounded-full bg-accent-400 transition-[width] duration-500"
          style={{ width: `${(done / totals.episode_count) * 100}%` }}
        />
      </div>
      <span className="font-mono text-caption-1-medium text-text-primary tabular-nums">
        {done}/{totals.episode_count}
      </span>
    </div>
  );
}
