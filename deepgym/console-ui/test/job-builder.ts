/**
 * Builds a made-up job from a plan of its runs, for `jobs.ts`: each run's outcome, steps, usage and
 * cost, and the job's and each environment's totals counted from the runs the way the server
 * counts them.
 */

import type { AgentKind, JobDetail, JobEnvironmentStats, JobEpisode, JobTotals, Usage } from '@/lib/types';

/** What one run came to. */
interface Outcome {
  score: number | null;
  passed: boolean | null;
  /** Set while the run has not finished, and on one that raised before it could be graded. */
  status?: 'queued' | 'running' | 'failed';
  /** Set on a run nothing judged. */
  error_type?: string;
  error?: string;
  /** Steps the agent took; a run that never reached the model has none, and no usage either. */
  steps?: number;
}

export const PASS = { score: 1, passed: true } satisfies Outcome;
export const fail = (score: number, steps: number): Outcome => ({ score, passed: false, steps });
export const noVerdict = (error_type: string, error: string, steps?: number): Outcome => ({
  score: null,
  passed: null,
  error_type,
  error,
  steps,
});
export const RUNNING = { score: null, passed: null, status: 'running' } satisfies Outcome;
export const QUEUED = { score: null, passed: null, status: 'queued' } satisfies Outcome;

/** A run's tokens, in proportion to its steps: a long cached prompt, short replies. */
const usage = (steps: number): Usage => ({
  input_tokens: 1_850 * steps,
  output_tokens: 240 * steps,
  cache_read_tokens: 6_400 * steps,
  cache_write_tokens: 3_100,
  reasoning_tokens: 90 * steps,
});

const tokens = (item: Usage) =>
  item.input_tokens + item.output_tokens + item.cache_read_tokens + item.cache_write_tokens;

const sum = (values: number[]) => values.reduce((total, value) => total + value, 0);

/**
 * Add up the usage and cost the server would report for `episodes`. A finished episode with no
 * usage of its own makes the totals a lower bound (`usage_complete` false).
 */
function spend(
  episodes: JobEpisode[],
  finished: number,
): Pick<JobTotals, 'usage' | 'cost_usd' | 'usage_complete'> {
  const used = episodes.flatMap((episode) => (episode.usage ? [episode.usage] : []));
  if (!used.length) return { usage: null, cost_usd: null, usage_complete: finished === 0 };
  return {
    usage: {
      input_tokens: sum(used.map((item) => item.input_tokens)),
      output_tokens: sum(used.map((item) => item.output_tokens)),
      cache_read_tokens: sum(used.map((item) => item.cache_read_tokens)),
      cache_write_tokens: sum(used.map((item) => item.cache_write_tokens)),
      reasoning_tokens: sum(used.map((item) => item.reasoning_tokens ?? 0)),
    },
    cost_usd: sum(episodes.map((episode) => episode.cost_usd ?? 0)),
    usage_complete: used.length === finished,
  };
}

/** A job's or an environment's totals, counted from its episodes. */
function totals(episodes: JobEpisode[], recorded: boolean): JobTotals {
  const judged = episodes.filter((episode) => episode.has_verdict);
  const unjudged = episodes.filter((episode) => episode.has_verdict === false);
  const passed = judged.filter((episode) => episode.passed).length;
  const finished = judged.length + unjudged.length;
  const count = (status: JobEpisode['status']) =>
    episodes.filter((episode) => episode.status === status).length;
  const reasons = Object.groupBy(unjudged, (episode) => episode.error_type ?? 'unknown');
  return {
    episode_count: episodes.length,
    finished,
    running: count('running'),
    queued: count('queued'),
    cancelled: count('cancelled'),
    judged: judged.length,
    passed,
    no_verdict: unjudged.length,
    mean_score: judged.length ? sum(judged.map((episode) => episode.score ?? 0)) / judged.length : null,
    pass_at_1: judged.length ? passed / judged.length : null,
    // Counted from the episodes, so the server sends them for every job.
    partial: judged.filter((episode) => !episode.passed && (episode.score ?? 0) > 0).length,
    no_verdict_reasons: Object.entries(reasons)
      .map(([error_type, group]) => ({ error_type, count: group?.length ?? 0 }))
      .toSorted((a, b) => b.count - a.count || a.error_type.localeCompare(b.error_type)),
    // A job stored before usage was recorded leaves these out.
    ...(recorded && spend(episodes, finished)),
  };
}

interface Plan {
  /** Twelve hex characters, as the server makes job ids. */
  id: string;
  name: string;
  agent: AgentKind;
  created_at: string;
  /** Each run in environment then repeat order; an environment listed k times ran k times. */
  runs: [environment: string, outcome: Outcome][];
  /** False for a job stored before steps, usage and cost were kept. */
  recorded?: boolean;
}

export function job({ id, name, agent, created_at, runs, recorded = true }: Plan): JobDetail {
  const start = Date.parse(created_at);
  const repeats = new Map<string, number>();
  const episodes = runs.map(([environment, outcome], index): JobEpisode => {
    const repeat = repeats.get(environment) ?? 0;
    repeats.set(environment, repeat + 1);
    const finished = outcome.status !== 'queued' && outcome.status !== 'running';
    const started = outcome.status === 'queued' ? null : start + index * 2_000;
    const duration_ms = finished ? 4_200 + (outcome.steps ?? 0) * 730 : null;
    const kept = recorded && outcome.steps !== undefined;
    // Why the agent stopped; an episode that raised (failed) or has not finished has no such reason.
    const stopped = outcome.error_type === 'provider_error' ? 'provider_error' : 'completed';
    return {
      environment,
      repeat,
      status: outcome.status ?? 'completed',
      // Thirty-two hex characters, as the server makes trace ids, and no two of a job start alike:
      // a list shows the first eight. A queued run has no trace yet.
      trace_id:
        started === null
          ? null
          : `${(((index + 1) * 0x9e3779b1) >>> 0).toString(16).padStart(8, '0')}${id}${'0'.repeat(12)}`,
      termination: outcome.status ? null : stopped,
      score: outcome.score,
      passed: outcome.passed,
      error_type: outcome.error_type ?? null,
      error: outcome.error ?? null,
      duration_ms,
      started_at: started === null ? null : new Date(started).toISOString(),
      finished_at:
        started !== null && duration_ms !== null ? new Date(started + duration_ms).toISOString() : null,
      has_verdict: finished ? outcome.passed !== null : null,
      ...(kept && {
        steps: outcome.steps,
        usage: usage(outcome.steps ?? 0),
        cost_usd: tokens(usage(outcome.steps ?? 0)) / 250_000,
        usage_complete: true,
      }),
    };
  });
  const environments = [...repeats.keys()];
  const all = totals(episodes, recorded);
  return {
    id,
    name,
    environments,
    agent,
    model: 'demo-model-a',
    repeats: Math.max(...repeats.values()),
    mode: 'docker',
    provider: 'docker',
    max_seconds: null,
    created_at,
    cancelled_at: null,
    status: all.running ? 'running' : all.finished ? 'completed' : 'queued',
    ...all,
    episodes,
    environment_stats: environments.map(
      (environment): JobEnvironmentStats => ({
        environment,
        ...totals(
          episodes.filter((episode) => episode.environment === environment),
          recorded,
        ),
      }),
    ),
  };
}
