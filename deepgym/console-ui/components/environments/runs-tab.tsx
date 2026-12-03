'use client';

import type { ColumnDef } from '@tanstack/react-table';
import { useRouter } from 'next/navigation';
import { Button } from '@/components/affect/button-clean';
import { solutionRunsHref } from '@/components/runs/href';
import { Card } from '@/components/ui/card';
import { Dash } from '@/components/ui/dash';
import { DataTable, NAME_CELL } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { NameLine } from '@/components/ui/name-column';
import { TableLoadError } from '@/components/ui/not-loaded';
import { Notice } from '@/components/ui/notice';
import { ScoreBar } from '@/components/ui/score-bar';
import { VerdictBadge } from '@/components/ui/status-badge';
import { formatCount, formatPercent, formatScore, plural, timeAgo } from '@/lib/format';
import { sharedRanks } from '@/lib/rank';
import { cx } from '@/utils/cx';
import { type Attempt, rankSolvers, type SolverTotals, solverLabel, tracesQuery } from './evidence';

/** A solver's totals with its rank; none for a solver with nothing judged. */
type BoardRow = SolverTotals & { rank: number | null };

/** The solvers of `attempts`, best judged score first; those with the same score share a rank. */
function boardRows(attempts: Attempt[]): BoardRow[] {
  const solvers = rankSolvers(attempts);
  const ranks = sharedRanks(solvers.map((solver) => solver.mean_score));
  return solvers.map((solver, index) => ({ ...solver, rank: ranks[index] }));
}

/** One list at every width: a table short of room keeps who and the judged score. */
const columns: ColumnDef<BoardRow>[] = [
  {
    id: 'solver',
    header: 'Model',
    enableSorting: false,
    cell: ({ row }) => {
      const { rank, solver, attempts, no_verdict: noVerdict } = row.original;
      return (
        <span className="flex items-start gap-2">
          <span className="w-5 shrink-0 text-caption-1-regular tabular-nums text-text-tertiary">{rank}</span>
          <span className="flex min-w-0 flex-col">
            {/* Mono for a model's id; a solution run is named in words. */}
            <NameLine
              text={solverLabel(solver)}
              className={cx('text-body-2-medium text-text-primary', solver.kind === 'model' && 'font-mono')}
            />
            {/* The no-verdict count rides with the name, so it shows at every width. */}
            <NameLine
              text={[
                // The agent, unless it already names the row (a trace without a model).
                solver.kind === 'model' && solver.model ? solver.agent : null,
                plural(attempts, 'attempt'),
                noVerdict ? `${formatCount(noVerdict)} no verdict` : null,
              ]
                .filter(Boolean)
                .join(' · ')}
              className="text-caption-1-regular text-text-tertiary"
            />
          </span>
        </span>
      );
    },
    meta: { className: NAME_CELL },
  },
  {
    id: 'mean_score',
    accessorFn: (row) => row.mean_score ?? undefined,
    sortUndefined: 'last',
    header: 'Judged score',
    cell: ({ row }) => <ScoreBar score={row.original.mean_score} />,
    meta: { className: 'whitespace-nowrap' },
  },
  {
    id: 'pass_rate',
    accessorFn: (row) => row.pass_rate ?? undefined,
    sortUndefined: 'last',
    header: 'pass@1',
    cell: ({ row }) =>
      row.original.pass_rate === null ? (
        <Dash />
      ) : (
        <span>
          {formatPercent(row.original.pass_rate)}{' '}
          <span className="text-caption-1-regular text-text-tertiary">
            {row.original.passed}/{row.original.judged}
          </span>
        </span>
      ),
    meta: {
      align: 'end',
      className: 'min-w-24 whitespace-nowrap tabular-nums text-text-primary',
      hideBelow: '40rem',
    },
  },
  {
    id: 'steps',
    accessorFn: (row) => row.mean_steps ?? undefined,
    sortUndefined: 'last',
    header: 'Steps',
    cell: ({ row }) => row.original.mean_steps?.toFixed(1) ?? <Dash />,
    meta: { align: 'end', className: 'min-w-16 tabular-nums text-text-secondary', hideBelow: '40rem' },
  },
  {
    id: 'last',
    accessorFn: (row) => Date.parse(row.last_at),
    header: 'Last run',
    cell: ({ row }) => timeAgo(row.original.last_at),
    meta: {
      align: 'end',
      className: 'min-w-28 whitespace-nowrap text-text-secondary',
      hideBelow: '40rem',
    },
  },
];

/** An attempt as a table row: where it opens is its own, so it is the row's id. */
type AttemptRow = Attempt & { id: string };

/** How many attempts a page of the list holds; the pager under it leads to the rest. */
const ATTEMPTS_PER_PAGE = 10;

/**
 * The newest first, as they come: the leaderboard above is what ranks them. A table short of room
 * keeps who and the verdict.
 */
const attemptColumns: ColumnDef<AttemptRow>[] = [
  {
    id: 'solver',
    header: 'Model',
    enableSorting: false,
    cell: ({ row: { original: attempt } }) => (
      <NameLine
        text={solverLabel(attempt.solver)}
        className={cx('block', attempt.solver.kind === 'model' && 'font-mono')}
      />
    ),
    meta: { className: `${NAME_CELL} text-text-primary` },
  },
  {
    id: 'verdict',
    header: 'Verdict',
    enableSorting: false,
    cell: ({ row }) => <VerdictBadge verdict={row.original} />,
    meta: { className: 'min-w-28' },
  },
  {
    id: 'score',
    header: 'Score',
    enableSorting: false,
    // An attempt without a verdict has no score: a dash, never a 0.
    cell: ({ row }) => (row.original.score === null ? <Dash /> : formatScore(row.original.score)),
    meta: {
      align: 'end',
      className: 'min-w-16 font-mono tabular-nums text-text-primary',
      hideBelow: '40rem',
    },
  },
  {
    id: 'steps',
    header: 'Steps',
    enableSorting: false,
    cell: ({ row }) => row.original.steps ?? <Dash />,
    meta: { align: 'end', className: 'min-w-16 tabular-nums text-text-secondary', hideBelow: '40rem' },
  },
  {
    id: 'started',
    header: 'Started',
    enableSorting: false,
    cell: ({ row }) => timeAgo(row.original.started_at),
    meta: {
      align: 'end',
      className: 'min-w-28 whitespace-nowrap tabular-nums text-text-tertiary',
      hideBelow: '40rem',
    },
  },
];

/**
 * How many attempts took more steps than the environment's step limit, when any did. A trace counts
 * its steps and not the limit it ran under, so the environment's may not be the one a run was held to.
 */
function OverLimitNote({ attempts, stepLimit }: { attempts: Attempt[]; stepLimit: number }) {
  const over = attempts.filter((attempt) => (attempt.steps ?? 0) > stepLimit).length;
  if (over === 0) return null;
  return (
    <p className="text-caption-1-regular text-text-tertiary">
      {plural(over, 'attempt')} took more steps than this environment's step limit of {formatCount(stepLimit)}
      . A run can be started with another limit or none, and a trace does not record which.
    </p>
  );
}

interface RunsTabProps {
  id: string;
  /** Newest first; undefined while loading. */
  attempts: Attempt[] | undefined;
  error: string | undefined;
  unreadable: number;
  /** The environment's step limit; null without one. */
  stepLimit: number | null;
}

/**
 * Who has attempted this environment, ranked by judged score, then every attempt, newest first,
 * each opening its trace or its run. Attempts without a verdict are counted, never scored.
 */
export function RunsTab({ id, attempts, error, unreadable, stepLimit }: RunsTabProps) {
  const router = useRouter();
  const judged = attempts?.filter((attempt) => attempt.has_verdict).length ?? 0;
  return (
    <div className="flex flex-col gap-3">
      {unreadable > 0 && (
        <Notice tone="warning">
          {plural(unreadable, 'trace file')} could not be read and {unreadable === 1 ? 'is' : 'are'} left out;
          the server log names each one.
        </Notice>
      )}
      {attempts && (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <p className="text-body-2-regular text-text-secondary">
            {plural(attempts.length, 'attempt')}, {formatCount(judged)} judged,{' '}
            {formatCount(attempts.length - judged)} without a verdict.
          </p>
          <span className="ms-auto flex gap-2">
            <Button size="sm" variant="secondary" onClick={() => router.push(`/traces/?${tracesQuery(id)}`)}>
              Traces
            </Button>
            <Button
              size="sm"
              variant="secondary"
              onClick={() => router.push(solutionRunsHref({ environment: id }))}
            >
              Solution runs
            </Button>
          </span>
        </div>
      )}
      <div className="flex flex-col gap-2">
        <Card title="Leaderboard" flush>
          <DataTable
            label="Leaderboard"
            data={attempts ? boardRows(attempts) : []}
            columns={columns}
            empty={
              attempts ? (
                <EmptyState title="Not yet run.">
                  Start a job on this environment, record a trace with dg.trace, or run a solution.
                </EmptyState>
              ) : error ? (
                <TableLoadError what="traces and runs" error={error} />
              ) : (
                <Loading label="Loading runs" />
              )
            }
          />
        </Card>
        <p className="text-caption-1-regular text-text-tertiary">
          Judged score and pass@1 count judged attempts only. An attempt the verifier or sandbox failed to
          judge is counted as no verdict, never scored. Rows with the same judged score share a rank, and the
          order among them is not a ranking. Steps are the mean actions per traced attempt.
        </p>
        {attempts && stepLimit !== null && <OverLimitNote attempts={attempts} stepLimit={stepLimit} />}
      </div>
      {attempts && attempts.length > 0 && (
        <Card title="Attempts" flush>
          <DataTable
            label="Attempts"
            data={attempts.map((attempt) => ({ ...attempt, id: attempt.href }))}
            columns={attemptColumns}
            pageSize={ATTEMPTS_PER_PAGE}
            onRowAction={(attempt) => router.push(attempt.href)}
          />
        </Card>
      )}
    </div>
  );
}
