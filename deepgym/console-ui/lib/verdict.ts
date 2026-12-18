/** Pure helpers behind the verdict views: statuses, colour bands and headlines. */

import { formatCount, plural } from './format';
import type { AttemptRow, CaseResult, EpisodeStatus, Grade, RunStatus, RunSummary } from './types';

export type Tone = 'good' | 'warn' | 'bad';

/** Colour band of a value in [0, 1] (a score or a pass rate): good from 0.8, warn from 0.5, bad below. */
export const scoreTone = (value: number): Tone => (value >= 0.8 ? 'good' : value >= 0.5 ? 'warn' : 'bad');

/** Which tenth a score in [0, 1] is in, 0 to 9: [0.0, 0.1) ... [0.9, 1.0], so a 1 is in the last. */
export const scoreTenth = (score: number): number => Math.min(Math.floor(score * 10), 9);

/** Whether a run, a run of a job or an attempt is still queued or running. */
export const isActive = <T extends { status: RunStatus | EpisodeStatus | AttemptRow['status'] }>(
  run: T,
): run is T & { status: 'queued' | 'running' } => run.status === 'queued' || run.status === 'running';

export type TaskStatus = 'failed' | 'inconclusive' | 'running' | 'queued' | 'done';

/** A run's row status: in flight as is, else its verdict; no verdict is inconclusive, never failed. */
export function runTaskStatus(run: RunSummary): TaskStatus {
  if (isActive(run)) return run.status;
  return run.has_verdict ? (run.passed ? 'done' : 'failed') : 'inconclusive';
}

/** How many runs passed, failed, finished with no verdict, or are still queued or running. */
interface VerdictCounts {
  passed: number;
  failed: number;
  noVerdict: number;
  active: number;
}

/** Count runs by verdict; one that finished without a verdict is its own count, never a failure. */
export function countVerdicts(runs: Pick<RunSummary, 'passed' | 'has_verdict'>[]): VerdictCounts {
  const counts: VerdictCounts = { passed: 0, failed: 0, noVerdict: 0, active: 0 };
  for (const run of runs) {
    if (run.has_verdict === null) counts.active += 1;
    else if (!run.has_verdict) counts.noVerdict += 1;
    else counts[run.passed ? 'passed' : 'failed'] += 1;
  }
  return counts;
}

/**
 * An eval's verdict and headline. Passes are counted over the graded runs; runs with no verdict
 * are named apart, and hold the eval's verdict back (null) when nothing else failed.
 */
export function evalHeadline(counts: VerdictCounts): { passed: boolean | null; text: string } {
  const { passed, failed, noVerdict, active } = counts;
  const graded = passed + failed;
  const total = graded + noVerdict + active;
  if (active)
    return {
      passed: null,
      text: `Eval running: ${formatCount(total - active)} of ${plural(total, 'run')} done`,
    };
  if (failed) {
    const line = verdictLine('Eval', false, passed, graded, noVerdict ? 'graded run' : 'run');
    return { passed: false, text: noVerdict ? `${line}, ${formatCount(noVerdict)} with no verdict` : line };
  }
  if (noVerdict) {
    const have = total === 1 ? 'has' : 'have';
    return {
      passed: null,
      text: `No eval verdict: ${formatCount(noVerdict)} of ${plural(total, 'run')} ${have} no verdict`,
    };
  }
  return { passed: true, text: verdictLine('Eval', true, total, total, 'run') };
}

const ATTENTION: Record<TaskStatus, number> = {
  failed: 0,
  inconclusive: 1,
  running: 2,
  queued: 3,
  done: 4,
};

/** Rows that need attention first: failed, inconclusive, running, queued, then passed; order kept within each. */
export const failuresFirst = <T>(rows: T[], status: (row: T) => TaskStatus): T[] =>
  rows.toSorted((a, b) => ATTENTION[status(a)] - ATTENTION[status(b)]);

/**
 * Headline for a verdict banner: the verdict, then how many passed out of how many, e.g.
 * "Run failed: 8 of 25 cases passed". It counts passes whatever the verdict, so the number is
 * never read as the failures. `noun` is singular; it gets an "s" when `total` isn't 1.
 */
export function verdictLine(
  subject: string,
  passed: boolean,
  passing: number,
  total: number,
  noun: string,
): string {
  const verdict = `${subject} ${passed ? 'passed' : 'failed'}`;
  return total === 0 ? verdict : `${verdict}: ${formatCount(passing)} of ${plural(total, noun)} passed`;
}

/** What a case goes by: its id, or its place among the run's cases when it has none. */
export const caseName = (item: CaseResult, index: number): string => item.id || `case ${index + 1}`;

/** Why a case passed or failed, in one line: its error, else what was expected and what came back. */
export function caseReason(item: CaseResult): string {
  if (item.error) return item.error;
  if (item.passed || !item.expected_summary) return item.actual_summary;
  return `expected ${item.expected_summary}, got ${item.actual_summary || 'nothing'}`;
}

/**
 * Whether a run passed with full marks; only a run with a verdict has a score. Then no check that
 * did not pass lowered its score or failed the run, so the pages call such a check not scored,
 * never failed. A run its verifier failed keeps its failed checks, whatever its score.
 */
export const fullMarks = (grade: Pick<Grade, 'score' | 'passed'>): boolean =>
  grade.passed === true && grade.score === 1;
