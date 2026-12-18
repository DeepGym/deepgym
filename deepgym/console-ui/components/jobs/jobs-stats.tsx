import { MetricStrip } from '@/components/ui/metric-strip';
import { Stat, untilLoaded } from '@/components/ui/stat';
import { formatCount, formatPercent, plural } from '@/lib/format';
import { isWorking } from '@/lib/job-stats';
import type { JobSummary } from '@/lib/types';

/**
 * The jobs page's headline over every job, three cards: the jobs, their runs, and the share of the
 * graded runs that passed. While the jobs load each number is a dash with no note under it:
 * nothing is known yet.
 */
export function JobsStats({ jobs }: { jobs: JobSummary[] | undefined }) {
  // Before the first job the table's one line says so, and three empty stats would only repeat it.
  if (jobs?.length === 0) return null;
  const all = jobs ?? [];
  const sum = (pick: (job: JobSummary) => number) => all.reduce((total, job) => total + pick(job), 0);
  const runs = sum((job) => job.episode_count);
  const finished = sum((job) => job.finished);
  const graded = sum((job) => job.judged);
  const passed = sum((job) => job.passed);
  const working = all.filter(isWorking).length;
  const { value, note } = untilLoaded(jobs !== undefined);

  return (
    <MetricStrip>
      <Stat
        label="Jobs"
        value={value(String(all.length))}
        note={note(working ? `${working} queued or running` : 'none queued or running')}
      />
      <Stat
        label="Runs"
        value={value(String(runs))}
        note={note(
          runs > finished ? `${finished} finished, ${runs - finished} not finished` : `${finished} finished`,
        )}
      />
      <Stat
        label="Pass rate"
        value={value(formatPercent(graded ? passed / graded : null))}
        note={note(graded ? `${formatCount(passed)} of ${plural(graded, 'graded run')}` : 'no run graded')}
      />
    </MetricStrip>
  );
}
