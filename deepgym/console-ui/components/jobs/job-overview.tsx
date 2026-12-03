import { ScoreDistribution } from '@/components/runs/run-stats';
import { Card } from '@/components/ui/card';
import { formatPercent, plural } from '@/lib/format';
import { type Coverage, coverage, scoreBins } from '@/lib/job-stats';
import type { JobDetail } from '@/lib/types';
import { cx } from '@/utils/cx';
import { ResultsGrid } from './results-grid';

/**
 * Coverage says whether an environment got a verdict, not which one, so its marks stay off the
 * verdict colors: a plain mark once graded, the gray hatch for no verdict, the bare fill for not run.
 */
const COVERAGE: Record<Coverage, { label: string; className: string }> = {
  graded: { label: 'graded', className: 'bg-foreground-icon-secondary' },
  'no-verdict': { label: 'no verdict', className: 'bg-hatch' },
  'not-run': { label: 'not run', className: 'bg-background-tertiary-default' },
};

/** One square per environment: graded, finished without a verdict, or not run yet. */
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
              className={cx('size-4 rounded-sm', COVERAGE[state].className)}
            />
          );
        })}
      </ul>
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-caption-1-regular text-text-secondary tabular-nums">
        {/* Only the marks that are on screen get a key: a count of zero is left out. */}
        {(Object.keys(COVERAGE) as Coverage[]).map(
          (state) =>
            counts[state] && (
              <span key={state} className="inline-flex items-center gap-1.5">
                <span aria-hidden className={cx('size-2.5', COVERAGE[state].className)} />
                {counts[state].length} {COVERAGE[state].label}
              </span>
            ),
        )}
      </div>
    </div>
  );
}

/**
 * Task coverage, the score distribution and the environment x repeat grid. The headline numbers sit
 * above the tabs' panel, on the job page itself.
 */
export function JobOverview({ job }: { job: JobDetail }) {
  return (
    <div className="flex flex-col gap-3">
      <div className="grid grid-cols-1 items-start gap-3 lg:grid-cols-2">
        <Card title={`Task coverage, ${plural(job.environments.length, 'environment')}`}>
          <CoverageSquares job={job} />
        </Card>
        <ScoreDistribution bins={scoreBins(job.episodes)} empty="No graded runs yet" />
      </div>
      <Card title="Results" flush>
        <ResultsGrid job={job} />
      </Card>
    </div>
  );
}
