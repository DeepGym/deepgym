/**
 * Made-up jobs for the jobs pages' tests and screenshots: one with every outcome, a computer-use
 * job, one nothing judged, one still queued, and the list that holds them. Each job's totals are
 * counted from its episodes the way the server counts them, so the strips and rates on screen are
 * real arithmetic over made-up runs.
 */

import type { JobDetail, JobPage, JobSummary } from '@/lib/types';
import { fail, job, noVerdict, PASS, QUEUED, RUNNING } from '@/test/job-builder';

/** Still running, with every outcome: pass, partial, fail, no verdict for two reasons, running and queued. */
export const MIXED = job({
  id: '7c1e5a0b93d4',
  name: 'nightly coding',
  agent: 'anthropic-tool',
  created_at: '2026-12-02T09:20:00Z',
  runs: [
    ['coin_change', { ...PASS, steps: 9 }],
    ['coin_change', { ...PASS, steps: 11 }],
    ['coin_change', fail(0.6, 14)],
    ['two_sum', { ...PASS, steps: 6 }],
    ['two_sum', fail(0, 20)],
    // The provider refused the first call: no step, no usage, and so a lower bound for the job.
    ['two_sum', noVerdict('provider_error', '529 overloaded: the model provider had no capacity')],
    // The sandbox died mid-run, so the episode failed: it has steps and usage, and still no verdict.
    [
      'merge_intervals',
      {
        ...noVerdict('sandbox_error', 'SandboxError: the sandbox exited before the verifier ran', 7),
        status: 'failed',
      },
    ],
    ['merge_intervals', fail(0.4, 17)],
    ['merge_intervals', { ...PASS, steps: 12 }],
    ['fizzbuzz', { ...PASS, steps: 4 }],
    ['fizzbuzz', RUNNING],
    ['fizzbuzz', QUEUED],
  ],
});

/** A finished computer-use job: its cards show the last screen of each run. */
export const DESKTOP = job({
  id: '2f9b64d1c07a',
  name: 'desktop tasks',
  agent: 'anthropic-computer',
  created_at: '2026-12-01T16:05:00Z',
  runs: [
    ['settings_tabs', { ...PASS, steps: 14 }],
    ['settings_tabs', { ...PASS, steps: 16 }],
    ['todo_list', fail(0, 40)],
    ['todo_list', { ...PASS, steps: 22 }],
    ['expense_sheet', fail(0.5, 31)],
    ['expense_sheet', noVerdict('verifier_error', 'the verifier printed no JSON', 27)],
  ],
});

/** Finished with nothing judged, and stored before steps, usage and cost were kept. */
export const UNJUDGED = job({
  id: 'e40d8a7716b2',
  name: '',
  agent: 'anthropic-completion',
  created_at: '2026-11-30T11:42:00Z',
  recorded: false,
  runs: [
    ['two_sum', noVerdict('provider_error', '401: the model provider rejected the API key')],
    ['two_sum', noVerdict('provider_error', '401: the model provider rejected the API key')],
    ['coin_change', noVerdict('provider_error', '401: the model provider rejected the API key')],
    ['coin_change', noVerdict('sandbox_error', 'SandboxError: the image could not be pulled')],
  ],
});

/** Just created: nothing has started. */
export const WAITING = job({
  id: 'a95c3e2f480d',
  name: 'regression sweep',
  agent: 'anthropic-tool',
  created_at: '2026-12-02T10:01:00Z',
  runs: [
    ['binary_search', QUEUED],
    ['binary_search', QUEUED],
    ['valid_parentheses', QUEUED],
    ['valid_parentheses', QUEUED],
  ],
});

const without = <T extends object>(from: T, fields: readonly string[]): T =>
  Object.fromEntries(Object.entries(from).filter(([field]) => !fields.includes(field))) as T;

const TOTALS_NOT_SENT = ['usage', 'cost_usd', 'usage_complete', 'partial', 'no_verdict_reasons'];
const EPISODE_NOT_SENT = ['steps', 'usage', 'cost_usd', 'usage_complete'];

/**
 * A job as the server sends it today: without the step counts, usage, cost, partial count and no
 * verdict reasons the jobs above carry for the day it sends them (`lib/types.ts` marks each).
 */
export const asSent = (job: JobDetail): JobDetail => ({
  ...without(job, TOTALS_NOT_SENT),
  episodes: job.episodes.map((episode) => without(episode, EPISODE_NOT_SENT)),
  environment_stats: job.environment_stats.map((stats) => without(stats, TOTALS_NOT_SENT)),
});

export const summary = ({ episodes: _episodes, environment_stats: _stats, ...job }: JobDetail): JobSummary =>
  job;

/** The jobs list, newest first. */
export const JOBS = {
  jobs: [WAITING, MIXED, DESKTOP, UNJUDGED].map(summary),
  total: 4,
} satisfies JobPage;

export const JOBS_PATH = '/api/jobs?offset=0&limit=25';
/** Every job, which the list's headline adds up. */
export const ALL_JOBS_PATH = '/api/jobs';
export const jobPath = (job: JobSummary) => `/api/jobs/${job.id}`;

/**
 * Screenshot scene: each API path the jobs list and the job page request for these jobs, and its
 * JSON. A computer-use card also asks for `/api/traces/<trace id>/steps/<n>/screenshot`, which is
 * a PNG and so is not here; nor are the newest traces the list asks for, which are not jobs.
 */
export const scene = {
  [JOBS_PATH]: JOBS,
  [ALL_JOBS_PATH]: JOBS,
  ...Object.fromEntries([WAITING, MIXED, DESKTOP, UNJUDGED].map((job) => [jobPath(job), job])),
} satisfies Record<string, JobPage | JobDetail>;
