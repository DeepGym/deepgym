/** Pure helpers behind the environment catalog and detail: each environment's newest QA report and its attempts. */

import type { QAReport, RunSummary, Solver, TraceRow } from '@/lib/types';

/** Each environment's newest QA report, from reports listed newest first. */
export const latestReports = (reports: QAReport[]): Map<string, QAReport> =>
  // Set oldest first, so the newest wins.
  new Map(reports.toReversed().map((report) => [report.environment, report]));

/** One try at an environment: a traced episode, or a finished console run of the reference or a pasted solution. */
export interface Attempt {
  solver: Solver;
  /** False when the verifier or sandbox failed instead of judging, or nothing scored it. */
  has_verdict: boolean;
  /** Null without a verdict. */
  score: number | null;
  passed: boolean | null;
  /** Why there is no verdict, when the run says. */
  error_type: string | null;
  /** Actions taken; null for console runs. */
  steps: number | null;
  started_at: string;
  /** The trace it was recorded in; null for console runs. */
  trace_id: string | null;
  /** Where it opens: its trace or its console run. */
  href: string;
}

/** A solver keyed like the server's Solver.id (src/deepgym/console/schemas.py). */
const solver = (kind: Solver['kind'], agent: string | null = null, model: string | null = null): Solver => ({
  kind,
  agent,
  model,
  id: JSON.stringify([kind, agent, model]),
});

/** Who made an attempt, in a few words: the model (or agent) a trace names, or which solution ran. */
export const solverLabel = (who: Solver): string =>
  who.kind === 'reference'
    ? 'reference solution'
    : who.kind === 'pasted'
      ? 'pasted solution'
      : (who.model ?? who.agent ?? 'unnamed agent');

/** The last part of a registry id: the folder a trace may name its environment by. */
const folder = (id: string) => id.slice(id.lastIndexOf('/') + 1);

/**
 * The query that narrows the traces, the API's list or the Traces page, to environment `id` under
 * every name a trace may give it: the id, and its folder when that differs.
 */
export const tracesQuery = (id: string): string =>
  [...new Set([id, folder(id)])].map((name) => `environment=${encodeURIComponent(name)}`).join('&');

const newestFirst = (a: Attempt, b: Attempt) => Date.parse(b.started_at) - Date.parse(a.started_at);

/**
 * The id each name stands for, as collect_attempts in src/deepgym/console/leaderboard.py reads
 * them: a trace, a run or a link names an environment by its id or by its folder, and a folder two
 * ids share stands for neither.
 */
export function idsByName(ids: string[]): Map<string, string> {
  const byName = new Map<string, string>();
  for (const [name, owners] of Map.groupBy(ids, folder)) if (owners.length === 1) byName.set(name, owners[0]);
  for (const id of ids) byName.set(id, id);
  return byName;
}

/**
 * Each environment's attempts, newest first, keyed by id: the traces and runs that name it
 * (`idsByName`). Unfinished runs are left out.
 */
export function attemptsByEnvironment(
  ids: string[],
  traces: TraceRow[],
  runs: RunSummary[],
): Map<string, Attempt[]> {
  const byName = idsByName(ids);
  const attempts = new Map<string, Attempt[]>(ids.map((id) => [id, []]));
  for (const trace of traces) {
    const id = byName.get(trace.environment ?? '');
    if (id === undefined) continue;
    attempts.get(id)?.push({
      solver: solver('model', trace.agent, trace.model),
      has_verdict: trace.has_verdict,
      score: trace.has_verdict ? trace.score : null,
      passed: trace.has_verdict ? trace.passed : null,
      error_type: trace.error_type,
      steps: trace.steps,
      started_at: trace.started_at,
      trace_id: trace.id,
      href: `/traces/detail/?id=${encodeURIComponent(trace.id)}`,
    });
  }
  for (const run of runs) {
    const id = byName.get(run.environment);
    // Null while the run is queued or running.
    if (id === undefined || run.has_verdict === null) continue;
    attempts.get(id)?.push({
      solver: solver(run.reference ? 'reference' : 'pasted'),
      has_verdict: run.has_verdict,
      score: run.has_verdict ? run.score : null,
      passed: run.passed,
      error_type: run.error_type,
      steps: null,
      started_at: run.created_at,
      trace_id: null,
      href: `/runs/detail/?id=${run.id}`,
    });
  }
  return new Map([...attempts].map(([id, list]) => [id, list.toSorted(newestFirst)]));
}

/**
 * The agent name the traces of the QA gate's control answers carry (reference, empty, shortcut),
 * as scripts/console_demo.py records them. ponytail: no API field marks a control yet
 * (api-requests.md); match a field once the server sends one.
 */
const CONTROL_AGENT = /^QA control(?::|$)/;

/** A traced run of one of the QA gate's control answers, not an agent attempting the task. */
export const isControl = (attempt: Attempt): boolean =>
  attempt.trace_id !== null && CONTROL_AGENT.test(attempt.solver.agent ?? '');

/**
 * An agent's own attempt: a trace that is not a QA control. Console solution runs (the reference
 * or a pasted answer) are left out, since the API cannot tell a pasted control answer from any
 * other; they stay on the Runs tab.
 */
const agentRun = (attempt: Attempt) => attempt.trace_id !== null && !isControl(attempt);

/** An environment's agent attempts, newest first: what its last judged run is drawn from. */
export const agentRuns = (attempts: Attempt[]): Attempt[] => attempts.filter(agentRun);

/** The newest judged agent attempt, if any was judged; never a QA control or a console solution run. */
export const lastJudged = (attempts: Attempt[]): Attempt | undefined =>
  attempts.find((a) => agentRun(a) && a.has_verdict);

/** The newest passing trace, else the newest judged one, else the newest. */
const bestOf = (traces: Attempt[]): Attempt | undefined =>
  traces.find((a) => a.passed) ?? traces.find((a) => a.has_verdict) ?? traces[0];

/**
 * The trace that shows the environment solved, an agent's before a QA control's (check with
 * isControl to label one): the newest passing, else judged, else newest. Every attempt stays on
 * the Runs tab whichever this picks.
 */
export const sampleTrace = (attempts: Attempt[]): Attempt | undefined =>
  bestOf(agentRuns(attempts)) ?? bestOf(attempts.filter(isControl));

/** One solver's attempts at an environment; those without a verdict are counted, never scored. */
export interface SolverTotals {
  id: string;
  solver: Solver;
  attempts: number;
  judged: number;
  passed: number;
  /** Mean score of the judged attempts only. */
  mean_score: number | null;
  /** Share of the judged attempts that passed. */
  pass_rate: number | null;
  /** Mean steps of the traced attempts; null for console runs. */
  mean_steps: number | null;
  no_verdict: number;
  last_at: string;
}

const mean = (values: number[]) =>
  values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;

/**
 * Solvers of `attempts` (newest first) ranked like the server's leaderboard: best judged mean
 * first, those without one last, ties by id.
 */
export function rankSolvers(attempts: Attempt[]): SolverTotals[] {
  const rows = [...Map.groupBy(attempts, (attempt) => attempt.solver.id).values()].map(
    (mine): SolverTotals => {
      const judged = mine.filter((attempt) => attempt.has_verdict);
      const passed = judged.filter((attempt) => attempt.passed).length;
      return {
        id: mine[0].solver.id,
        solver: mine[0].solver,
        attempts: mine.length,
        judged: judged.length,
        passed,
        mean_score: mean(judged.flatMap((attempt) => (attempt.score === null ? [] : [attempt.score]))),
        pass_rate: judged.length ? passed / judged.length : null,
        mean_steps: mean(mine.flatMap((attempt) => (attempt.steps === null ? [] : [attempt.steps]))),
        no_verdict: mine.length - judged.length,
        last_at: mine[0].started_at,
      };
    },
  );
  return rows.toSorted(
    (a, b) =>
      Number(a.mean_score === null) - Number(b.mean_score === null) ||
      (b.mean_score ?? 0) - (a.mean_score ?? 0) ||
      // By code point, as Python compares the ids, never by locale.
      (a.id < b.id ? -1 : a.id > b.id ? 1 : 0),
  );
}
