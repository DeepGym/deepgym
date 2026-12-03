import { RiArrowRightSLine } from '@remixicon/react';
import type { ColumnDef } from '@tanstack/react-table';
import { Amount } from '@/components/jobs/spend';
import { ColumnHead } from '@/components/ui/column-head';
import { NAME_CELL } from '@/components/ui/data-table';
import { NameLine } from '@/components/ui/name-column';
import { ScoreBar } from '@/components/ui/score-bar';
import { NoVerdictCount } from '@/components/ui/status-badge';
import { formatCost, formatCount, formatPercent, formatScore, plural } from '@/lib/format';
import { passAtK } from '@/lib/stats';
import type { AttemptTotals, Leaderboard, Solver } from '@/lib/types';
import { cx } from '@/utils/cx';
import { NotedFigure } from './noted-figure';
import { SolverName } from './solver-name';

/** A solver's row, or one environment's row under it once expanded. */
export type BoardRow = { id: string; totals: AttemptTotals } & (
  | {
      kind: 'solver';
      /** Its place among the models; null for a solver that takes none. */
      rank: number | null;
      solver: Solver;
      covered: number;
      of: number;
      environments: BoardRow[];
    }
  | { kind: 'environment'; environment: string }
);

const K_VALUES = [1, 3, 5, 10] as const;

/** Environments with at least one judged attempt: what pass@1 averages over. */
const judgedEnvironments = (totals: AttemptTotals) => passAtK(totals, 1)?.environments ?? 0;

const passAtTip = (k: number) =>
  k === 1
    ? 'Share of judged attempts that pass, per environment, averaged over the environments with one.'
    : `Chance that at least one of ${k} attempts passes (unbiased estimator, Chen et al. 2021), per environment with at least ${k} judged attempts, averaged over those. A dash when none has ${k}.`;

const passAtColumns: ColumnDef<BoardRow>[] = K_VALUES.map((k) => ({
  id: `pass_at_${k}`,
  accessorFn: (row) => passAtK(row.totals, k)?.value ?? undefined,
  sortUndefined: 'last',
  header: () => <ColumnHead label={`pass@${k}`} tip={passAtTip(k)} />,
  cell: ({ row }) => {
    const { totals } = row.original;
    const estimate = passAtK(totals, k);
    if (!estimate || estimate.value === null) return <span className="text-text-tertiary">-</span>;
    const fewer = row.original.kind === 'solver' && estimate.environments < judgedEnvironments(totals);
    // How many of the environments with a judged attempt the estimate covers, when not all of them.
    const covers = fewer && `over ${estimate.environments} of ${judgedEnvironments(totals)}`;
    return <NotedFigure note={covers}>{formatPercent(estimate.value)}</NotedFigure>;
  },
  meta: {
    align: 'end',
    className: 'tabular-nums whitespace-nowrap text-text-primary',
    // A narrow table keeps pass@1; the estimates for more attempts come back with room.
    hideBelow: k === 1 ? undefined : '56rem',
  },
}));

const columns: ColumnDef<BoardRow>[] = [
  {
    id: 'solver',
    header: 'Model',
    enableSorting: false,
    cell: ({ row }) => {
      const board = row.original;
      if (board.kind === 'environment') {
        return (
          // Indented to start under the solver's name: past the mark, the rank and their gaps.
          <NameLine
            text={board.environment}
            className="block ps-10.5 font-mono text-caption-1-medium text-text-secondary"
          />
        );
      }
      const expanded = row.getIsExpanded();
      const mean = board.totals.mean_score;
      return (
        <>
          <span className="flex min-w-0 items-center gap-1.5">
            {/* The one mark on these rows: whether the row is open. */}
            <RiArrowRightSLine
              aria-hidden
              className={cx(
                'size-3.5 shrink-0 text-text-tertiary transition-transform',
                expanded && 'rotate-90',
              )}
            />
            <span className="sr-only">{expanded ? 'Hide' : 'Show'} per-environment results.</span>
            <span className="w-4 shrink-0 text-caption-1-medium text-text-tertiary tabular-nums">
              {board.rank}
            </span>
            <SolverName solver={board.solver} />
          </span>
          {/* A narrow table has no room for the mean's column, and the mean is what orders the rows. */}
          {mean !== null && (
            <span className="hidden ps-10.5 text-caption-1-regular text-text-tertiary tabular-nums @max-[40rem]:block">
              mean {formatScore(mean)}
            </span>
          )}
        </>
      );
    },
    // The model and its agent, a line each or wrapped (`NameLine`), and in a narrow table the mean
    // under them. The cell pads them.
    meta: { className: cx(NAME_CELL, 'py-1.5') },
  },
  ...passAtColumns,
  {
    id: 'mean_score',
    accessorFn: (row) => row.totals.mean_score ?? undefined,
    sortUndefined: 'last',
    header: () => (
      <ColumnHead
        label="Mean score"
        tip="Mean verifier score over judged attempts. Attempts without a verdict are left out, never counted as 0."
      />
    ),
    cell: ({ row }) => <ScoreBar score={row.original.totals.mean_score} />,
    meta: { hideBelow: '40rem' },
  },
  {
    id: 'mean_steps',
    accessorFn: (row) => row.totals.mean_steps ?? undefined,
    sortUndefined: 'last',
    header: () => (
      <ColumnHead
        label="Steps"
        tip="Mean actions per traced attempt. Direct runs take no steps. A dash means none was recorded, never that it was zero."
      />
    ),
    cell: ({ row }) => <Amount>{row.original.totals.mean_steps?.toFixed(1) ?? '-'}</Amount>,
    meta: { align: 'end', className: 'tabular-nums text-text-secondary', hideBelow: '56rem' },
  },
  {
    id: 'mean_cost',
    accessorFn: (row) => row.totals.mean_cost_usd ?? undefined,
    sortUndefined: 'last',
    header: () => (
      <ColumnHead
        label="Cost"
        tip="Mean cost of a traced attempt that recorded its usage, in US dollars. A dash means it was not recorded, never that it was zero."
      />
    ),
    cell: ({ row }) => <Amount>{formatCost(row.original.totals.mean_cost_usd)}</Amount>,
    meta: { align: 'end', className: 'tabular-nums text-text-secondary', hideBelow: '56rem' },
  },
  {
    id: 'attempts',
    accessorFn: (row) => row.totals.attempts,
    header: () => (
      <ColumnHead
        label="Attempts"
        tip="Every attempt: judged ones and those without a verdict. After it, how many of the set's environments it attempted, when not all of them."
      />
    ),
    cell: ({ row }) => {
      const board = row.original;
      const some = board.kind === 'solver' && board.covered < board.of;
      const attempted = some && `${formatCount(board.covered)} of ${plural(board.of, 'environment')}`;
      return <NotedFigure note={attempted}>{formatCount(board.totals.attempts)}</NotedFigure>;
    },
    meta: {
      align: 'end',
      className: 'tabular-nums whitespace-nowrap text-text-secondary',
      hideBelow: '40rem',
    },
  },
  {
    id: 'no_verdict',
    accessorFn: (row) => row.totals.no_verdict,
    header: () => (
      <ColumnHead
        label="No verdict"
        tip="Attempts the verifier or sandbox failed to judge, or that were never scored: the count, then its share of the runs. Kept apart, never averaged into a score."
      />
    ),
    cell: ({ row }) => {
      const { no_verdict: count, no_verdict_rate: rate } = row.original.totals;
      return <NoVerdictCount count={count} rate={rate} />;
    },
    meta: { align: 'end', className: 'tabular-nums whitespace-nowrap' },
  },
];

/**
 * The columns with something to show: pass@k for a k that no solver has enough judged attempts
 * for, and the steps and the cost while no attempt recorded one, would be a dash on every row, so
 * they are left out. pass@1 always shows. While the board loads it is the columns of a board with
 * nothing in it.
 */
export function shownColumns(board: Leaderboard | undefined): ColumnDef<BoardRow>[] {
  const totals = (board?.rows ?? []).flatMap((row) => [
    row.totals,
    ...row.environments.map((env) => env.totals),
  ]);
  const empty = new Set<string>([
    ...K_VALUES.filter((k) => k > 1 && totals.every((each) => passAtK(each, k)?.value == null)).map(
      (k) => `pass_at_${k}`,
    ),
    ...(totals.some((each) => typeof each.mean_steps === 'number') ? [] : ['mean_steps']),
    ...(totals.some((each) => typeof each.mean_cost_usd === 'number') ? [] : ['mean_cost']),
  ]);
  return columns.filter((column) => !empty.has(column.id ?? ''));
}
