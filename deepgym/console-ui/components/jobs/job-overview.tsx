import { Card } from '@/components/ui/card';
import { Stat } from '@/components/ui/stat';
import { formatPercent, formatScore } from '@/lib/format';
import { type Coverage, coverage, episodesDone, rewardBins } from '@/lib/job-stats';
import type { JobDetail } from '@/lib/types';
import { cx } from '@/utils/cx';
import { JobProgress } from './job-progress';
import { ResultsGrid } from './results-grid';

const COVERAGE: Record<Coverage, { label: string; className: string }> = {
  scored: { label: 'scored', className: 'bg-status-lime-text' },
  'no-verdict': { label: 'no verdict', className: 'bg-status-yellow-text' },
  'not-run': {
    label: 'not run',
    className: 'border border-separator-border bg-background-tertiary-default',
  },
};

/** One dot per environment: scored, finished without a verdict, or not run yet. */
function CoverageSquares({ job }: { job: JobDetail }) {
  const states = job.environment_stats.map((stats) => ({ stats, state: coverage(stats) }));
  const counts = Object.groupBy(states, ({ state }) => state);
  return (
    <div className="flex flex-col gap-3">
      <ul aria-label="Task coverage" className="flex flex-wrap gap-1">
        {states.map(({ stats, state }) => {
          const label = `${stats.environment}: ${COVERAGE[state].label}, pass@1 ${formatPercent(stats.pass_at_1)}`;
          return (
            <li
              key={stats.environment}
              aria-label={label}
              title={label}
              className={cx('size-4 rounded-full', COVERAGE[state].className)}
            />
          );
        })}
      </ul>
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-caption-1-medium text-text-secondary">
        {(Object.keys(COVERAGE) as Coverage[]).map((state) => (
          <span key={state} className="inline-flex items-center gap-1.5">
            <span aria-hidden className={cx('size-2.5 rounded-full', COVERAGE[state].className)} />
            {counts[state]?.length ?? 0} {COVERAGE[state].label}
          </span>
        ))}
      </div>
    </div>
  );
}

/** Judged runs per reward tenth, as plain CSS bars; runs without a verdict are not in it. */
function RewardHistogram({ job }: { job: JobDetail }) {
  const bins = rewardBins(job.episodes);
  const tallest = Math.max(...bins, 1);
  return (
    <div className="flex flex-col gap-1">
      <ul aria-label="Reward histogram" className="flex h-28 items-end gap-1">
        {bins.map((count, index) => {
          const label = `reward ${(index / 10).toFixed(1)} to ${((index + 1) / 10).toFixed(1)}: ${count} runs`;
          return (
            <li key={index} aria-label={label} title={label} className="flex h-full flex-1 items-end">
              <span
                className="w-full bg-chart-1"
                style={{ height: count ? `${(count / tallest) * 100}%` : '1px' }}
              />
            </li>
          );
        })}
      </ul>
      <div aria-hidden className="flex justify-between font-mono text-caption-2-medium text-text-tertiary">
        <span>0.0</span>
        <span>0.5</span>
        <span>1.0</span>
      </div>
    </div>
  );
}

/**
 * Headline numbers, task coverage, the reward histogram and the environment x repeat grid.
 * Average reward and pass@1 are over scored runs only; runs without a verdict are counted apart.
 */
export function JobOverview({ job }: { job: JobDetail }) {
  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-2 gap-4 md:grid-cols-[repeat(auto-fit,minmax(9rem,1fr))]">
        <Stat
          label="Runs"
          value={`${episodesDone(job)}/${job.episode_count}`}
          hint={`${job.running} running, ${job.queued} queued, ${job.cancelled} cancelled`}
        />
        <Stat
          label="Average reward"
          value={formatScore(job.mean_score)}
          hint={`over ${job.judged} scored run${job.judged === 1 ? '' : 's'}`}
        />
        <Stat
          label="pass@1"
          value={formatPercent(job.pass_at_1)}
          hint={`${job.passed} of ${job.judged} scored`}
        />
        <Stat label="No verdict" value={String(job.no_verdict)} hint="provider, sandbox or setup failures" />
      </div>
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card title={`Task coverage, ${job.environments.length} environments`}>
          <CoverageSquares job={job} />
        </Card>
        <Card title="Reward histogram of scored runs">
          <RewardHistogram job={job} />
        </Card>
      </div>
      <Card title="Results" actions={<JobProgress totals={job} className="w-48" />}>
        <ResultsGrid job={job} />
      </Card>
    </div>
  );
}
