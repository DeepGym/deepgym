/** Pure helpers behind the jobs pages: titles, progress, coverage, reward bins and trace filters. */

import { matches } from './format';
import type { JobEnvironmentStats, JobEpisode, JobSummary, JobTotals } from './types';

/** Runs done (finished or cancelled) out of all of them. */
export const episodesDone = (totals: JobTotals): number => totals.finished + totals.cancelled;

/** Whether a job still has runs queued or running. */
export const isWorking = (job: JobSummary): boolean =>
  job.status === 'queued' || job.status === 'running' || job.status === 'cancelling';

/** A job's name, else its environments: the first and how many more. */
export function jobTitle(job: JobSummary): string {
  if (job.name) return job.name;
  const [first, ...rest] = job.environments;
  return rest.length ? `${first} +${rest.length} more` : first;
}

export type Coverage = 'scored' | 'no-verdict' | 'not-run';

/** An environment's coverage: scored once any run was judged; no verdict if runs finished unjudged. */
export function coverage(stats: JobEnvironmentStats): Coverage {
  if (stats.judged > 0) return 'scored';
  return stats.no_verdict > 0 ? 'no-verdict' : 'not-run';
}

/**
 * Judged runs per reward tenth, [0.0, 0.1) ... [0.9, 1.0], as the runs page bins scores.
 * Runs without a verdict have no reward, so they are left out rather than counted as 0.
 */
export function rewardBins(episodes: JobEpisode[]): number[] {
  const bins = Array<number>(10).fill(0);
  for (const { has_verdict, score } of episodes) {
    if (has_verdict && score !== null) bins[Math.min(Math.floor(score * 10), 9)] += 1;
  }
  return bins;
}

export const TRACE_FILTERS = ['all', 'passed', 'failed', 'no-verdict'] as const;
export type TraceFilter = (typeof TRACE_FILTERS)[number];

/** Whether a run shows under `filter` and matches the search `query`. */
export function traceShown(episode: JobEpisode, filter: TraceFilter, query: string): boolean {
  const verdict =
    filter === 'all' ||
    (filter === 'no-verdict' && episode.has_verdict === false) ||
    (filter === 'passed' && episode.has_verdict === true && episode.passed === true) ||
    (filter === 'failed' && episode.has_verdict === true && episode.passed === false);
  return (
    verdict &&
    matches(
      query,
      episode.environment,
      episode.trace_id ?? undefined,
      episode.termination ?? undefined,
      episode.error_type ?? undefined,
      episode.error ?? undefined,
    )
  );
}
