/**
 * Pure helpers behind the jobs pages: titles, progress, coverage, score bins, the verdict strip,
 * trace filters and sorts, thumbnails, and token and cost text.
 */

import { formatCost, formatTokens, matches, totalTokens } from './format';
import type {
  ErrorTypeCount,
  JobDetail,
  JobEnvironmentStats,
  JobEpisode,
  JobSummary,
  JobTotals,
  Spend,
} from './types';
import { isActive, scoreTenth } from './verdict';

/** Whether a job still has runs queued or running. */
export const isWorking = (job: JobSummary): boolean =>
  job.status === 'queued' || job.status === 'running' || job.status === 'cancelling';

/** A job's name, else its environments: the first and how many more. */
export function jobTitle(job: JobSummary): string {
  if (job.name) return job.name;
  const [first, ...rest] = job.environments;
  return rest.length ? `${first} +${rest.length} more` : first;
}

export type Coverage = 'graded' | 'no-verdict' | 'not-run';

/** An environment's coverage: graded once any run was judged; no verdict if runs finished unjudged. */
export function coverage(stats: JobEnvironmentStats): Coverage {
  if (stats.judged > 0) return 'graded';
  return stats.no_verdict > 0 ? 'no-verdict' : 'not-run';
}

/**
 * Judged runs per score tenth, [0.0, 0.1) ... [0.9, 1.0], as the runs page bins scores.
 * Runs without a verdict have no score, so they are left out rather than counted as 0.
 */
export function scoreBins(episodes: JobEpisode[]): number[] {
  const bins = Array<number>(10).fill(0);
  for (const { has_verdict, score } of episodes) {
    if (has_verdict && score !== null) bins[scoreTenth(score)] += 1;
  }
  return bins;
}

/** What a run of a job goes by: its environment and which repeat of it, counted from 1. */
export const episodeName = (episode: Pick<JobEpisode, 'environment' | 'repeat'>): string =>
  `${episode.environment} #${episode.repeat + 1}`;

/** What an episode came to, in the order a verdict strip draws its segments. */
const OUTCOMES = ['pass', 'partial', 'fail', 'no-verdict', 'pending'] as const;
export type Outcome = (typeof OUTCOMES)[number];

/**
 * What an episode came to. Partial: judged, not passed, with a score above 0. One that finished
 * with no verdict is its own outcome, never a fail; pending is anything not finished.
 */
export function outcome(episode: JobEpisode): Outcome {
  if (episode.has_verdict === null) return 'pending';
  if (!episode.has_verdict) return 'no-verdict';
  if (episode.passed) return 'pass';
  return (episode.score ?? 0) > 0 ? 'partial' : 'fail';
}

/** What stands for the reason of a run that has no verdict and no error type to say why. */
export const NO_REASON = 'no reason recorded';

/** Why episodes have no verdict: each error type and how many, most frequent first. */
function noVerdictReasons(episodes: JobEpisode[]): ErrorTypeCount[] {
  const unjudged = episodes.filter((episode) => outcome(episode) === 'no-verdict');
  const groups = Object.groupBy(unjudged, (episode) => episode.error_type ?? NO_REASON);
  return Object.entries(groups)
    .map(([error_type, group]) => ({ error_type, count: group?.length ?? 0 }))
    .toSorted((a, b) => b.count - a.count || a.error_type.localeCompare(b.error_type));
}

/**
 * Totals with what only their episodes can tell, when the server did not send it: how many were
 * partial, and why each one without a verdict has none. The job page has the episodes; the jobs
 * list does not, so its strips show neither.
 */
export function withEpisodes<T extends JobTotals>(totals: T, episodes: JobEpisode[]): T {
  return {
    ...totals,
    partial: totals.partial ?? episodes.filter((episode) => outcome(episode) === 'partial').length,
    no_verdict_reasons: totals.no_verdict_reasons ?? noVerdictReasons(episodes),
  };
}

/**
 * The segments of a verdict strip, those with any episode. Partial is split from fail only when
 * the totals carry its count (see `withEpisodes`); without it every judged episode that did not
 * pass is a fail.
 */
export function verdictSegments(totals: JobTotals): { kind: Outcome; count: number }[] {
  const partial = totals.partial ?? 0;
  const counts: Record<Outcome, number> = {
    pass: totals.passed,
    partial,
    fail: totals.judged - totals.passed - partial,
    'no-verdict': totals.no_verdict,
    pending: totals.episode_count - totals.finished,
  };
  return OUTCOMES.map((kind) => ({ kind, count: counts[kind] })).filter(({ count }) => count > 0);
}

const OUTCOME_WORDS: Record<Outcome, string> = {
  pass: 'passed',
  partial: 'partial',
  fail: 'failed',
  'no-verdict': 'no verdict',
  pending: 'not finished',
};

/**
 * A verdict strip in words, for its accessible name and tooltip:
 * "4 passed, 2 failed, 3 no verdict (provider_error 2, sandbox_error 1), 1 not finished".
 * The reasons are there when the totals carry them. Without a partial count the fail segment holds
 * every judged run that did not pass, so it says that: the job's own page may call some partial.
 */
export function stripLabel(totals: JobTotals): string {
  const why = (totals.no_verdict_reasons ?? [])
    .map(({ error_type, count }) => `${error_type} ${count}`)
    .join(', ');
  return verdictSegments(totals)
    .map(({ kind, count }) => {
      const unsplit = kind === 'fail' && totals.partial === undefined;
      const words = `${count} ${unsplit ? 'did not pass' : OUTCOME_WORDS[kind]}`;
      return kind === 'no-verdict' && why ? `${words} (${why})` : words;
    })
    .join(', ');
}

/**
 * The filters of a job's runs: all of them, or one outcome. The API lists no finished run without
 * a verdict, so that outcome has no filter, and every run it lists is under exactly one.
 */
export const TRACE_FILTERS = ['all', 'pass', 'partial', 'fail', 'pending'] as const satisfies readonly (
  | 'all'
  | Outcome
)[];
export type TraceFilter = (typeof TRACE_FILTERS)[number];

/** Whether a run shows under `filter` and matches the search `query`. */
export function traceShown(episode: JobEpisode, filter: TraceFilter, query: string): boolean {
  return (
    (filter === 'all' || outcome(episode) === filter) &&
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

export const TRACE_SORTS = ['environment', 'score', 'duration', 'newest'] as const;
export type TraceSort = (typeof TRACE_SORTS)[number];

/** Order by `value`, ascending or descending, with missing values last whichever way. */
const missingLast =
  (value: (episode: JobEpisode) => number | null, direction: 1 | -1) =>
  (a: JobEpisode, b: JobEpisode): number => {
    const [x, y] = [value(a), value(b)];
    if (x === null || y === null) return Number(x === null) - Number(y === null);
    return (x - y) * direction;
  };

const SORTS: Record<Exclude<TraceSort, 'environment'>, (a: JobEpisode, b: JobEpisode) => number> = {
  score: missingLast((episode) => episode.score, 1),
  duration: missingLast((episode) => episode.duration_ms, -1),
  newest: missingLast((episode) => (episode.started_at ? Date.parse(episode.started_at) : null), -1),
};

/**
 * Episodes in `sort` order: as the job lists them (environment, then repeat), lowest score first,
 * longest first or newest first. A missing score, time or start sorts last, never as zero.
 */
export function sortEpisodes<T extends JobEpisode>(episodes: T[], sort: TraceSort): T[] {
  return sort === 'environment' ? episodes : episodes.toSorted(SORTS[sort]);
}

/** Whether a job's agent drives a desktop, so its traces hold screenshots. */
export const isComputerUse = (job: Pick<JobSummary, 'agent'>): boolean => job.agent.endsWith('-computer');

/** API path of the screen trace `traceId` showed after step `step` (step 0: its first screen). */
export const stepScreenPath = (traceId: string, step: number): string =>
  `/traces/${encodeURIComponent(traceId)}/steps/${step}/screenshot`;

/**
 * API path of the screenshot that stands for an episode: its last screen when the step count is
 * known, else its first (step 0 is the first screen). Null without a trace, and while a run of
 * unknown step count is going: it may have no screen yet, and a card keeps the answer it got.
 */
export const thumbnailPath = (episode: JobEpisode): string | null =>
  episode.trace_id && (typeof episode.steps === 'number' || !isActive(episode))
    ? stepScreenPath(episode.trace_id, episode.steps ?? 0)
    : null;

/**
 * Cost and tokens for display. Not recorded is a dash, never zero. When part of the usage is
 * missing (`usage_complete` false) what is there is a lower bound and says so: in words, or with
 * the `bound` a narrow table cell passes ("≥ ").
 */
export function spendText(
  spend: Spend,
  bound = 'at least ',
): { cost: string; tokens: string; recorded: boolean } {
  const tokens = totalTokens(spend.usage);
  const cost = spend.cost_usd ?? null;
  const atLeast = (text: string, known: boolean) =>
    known && spend.usage_complete === false ? `${bound}${text}` : text;
  return {
    cost: atLeast(formatCost(cost), cost !== null),
    tokens: atLeast(formatTokens(tokens), tokens !== null),
    recorded: cost !== null || tokens !== null,
  };
}

/** Whether the job, one of its environments or one of its runs recorded tokens or a cost. */
export const usageRecorded = (job: JobDetail): boolean =>
  [job, ...job.environment_stats, ...job.episodes].some((item) => spendText(item).recorded);
