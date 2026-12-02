'use client';

import { RiArrowRightSLine, RiTrophyLine } from '@remixicon/react';
import type { ColumnDef } from '@tanstack/react-table';
import { DataTable } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { InfoTip } from '@/components/ui/info-tip';
import { ScoreBar } from '@/components/ui/score-bar';
import { formatPercent } from '@/lib/format';
import { passAtK } from '@/lib/stats';
import type { AttemptTotals, Leaderboard, Solver } from '@/lib/types';
import { cx } from '@/utils/cx';
import { SolverName } from './solver-name';

/** A solver's row, or one environment's row under it once expanded. */
type BoardRow = { id: string; totals: AttemptTotals } & (
  | { kind: 'solver'; rank: number; solver: Solver; covered: number; of: number; environments: BoardRow[] }
  | { kind: 'environment'; environment: string }
);

const K_VALUES = [1, 3, 5, 10] as const;

function Metric({ label, tip }: { label: string; tip: string }) {
  return (
    <span className="inline-flex items-center gap-1">
      {label}
      <InfoTip label={label}>{tip}</InfoTip>
    </span>
  );
}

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
  header: () => <Metric label={`pass@${k}`} tip={passAtTip(k)} />,
  cell: ({ row }) => {
    const { totals } = row.original;
    const estimate = passAtK(totals, k);
    if (!estimate || estimate.value === null) return <span className="text-text-tertiary">-</span>;
    const fewer = row.original.kind === 'solver' && estimate.environments < judgedEnvironments(totals);
    return (
      <span className="inline-flex flex-col items-end">
        {formatPercent(estimate.value)}
        {fewer && (
          <span className="text-caption-2-medium text-text-tertiary">
            {estimate.environments}/{judgedEnvironments(totals)} env
          </span>
        )}
      </span>
    );
  },
  meta: { align: 'end', className: 'font-mono text-text-primary' },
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
          <span className="block ps-12 font-mono text-caption-1-medium text-text-secondary">
            {board.environment}
          </span>
        );
      }
      const expanded = row.getIsExpanded();
      return (
        <span className="flex min-w-0 items-center gap-2">
          <RiArrowRightSLine
            aria-hidden
            className={cx(
              'size-4 shrink-0 text-foreground-icon-tertiary transition-transform',
              expanded && 'rotate-90',
            )}
          />
          <span className="sr-only">{expanded ? 'Hide' : 'Show'} per-environment results.</span>
          <span className="w-5 shrink-0 font-mono text-caption-1-medium text-text-tertiary">
            {board.rank}
          </span>
          <SolverName solver={board.solver} />
        </span>
      );
    },
    meta: { className: 'min-w-64' },
  },
  {
    id: 'mean_score',
    accessorFn: (row) => row.totals.mean_score ?? undefined,
    sortUndefined: 'last',
    header: () => (
      <Metric
        label="Mean score"
        tip="Mean verifier score over judged attempts. Attempts without a verdict are left out, never counted as 0."
      />
    ),
    cell: ({ row }) => <ScoreBar score={row.original.totals.mean_score} />,
  },
  ...passAtColumns,
  {
    id: 'mean_steps',
    accessorFn: (row) => row.totals.mean_steps ?? undefined,
    sortUndefined: 'last',
    header: () => <Metric label="Steps" tip="Mean actions per traced attempt. Console runs take no steps." />,
    cell: ({ row }) => row.original.totals.mean_steps?.toFixed(1) ?? '-',
    meta: { align: 'end', className: 'font-mono text-text-secondary' },
  },
  {
    id: 'attempts',
    accessorFn: (row) => row.totals.attempts,
    header: () => <Metric label="Attempts" tip="Every attempt: judged ones and those without a verdict." />,
    meta: { align: 'end', className: 'font-mono text-text-secondary' },
  },
  {
    id: 'covered',
    accessorFn: (row) => (row.kind === 'solver' ? row.covered : undefined),
    sortUndefined: 'last',
    header: () => <Metric label="Envs" tip="Environments of the set it attempted, of all of them." />,
    cell: ({ row }) => (row.original.kind === 'solver' ? `${row.original.covered}/${row.original.of}` : ''),
    meta: { align: 'end', className: 'font-mono text-text-secondary' },
  },
  {
    id: 'no_verdict',
    accessorFn: (row) => row.totals.no_verdict_rate ?? undefined,
    sortUndefined: 'last',
    header: () => (
      <Metric
        label="No verdict"
        tip="Attempts the verifier or sandbox failed to judge, or that were never scored. Shown here, never averaged into a score."
      />
    ),
    cell: ({ row }) => {
      const { no_verdict: count, no_verdict_rate: rate } = row.original.totals;
      if (rate === null) return <span className="text-text-tertiary">-</span>;
      return (
        <span className={count ? 'text-status-yellow-text' : 'text-text-tertiary'}>
          {formatPercent(rate)} <span className="text-caption-1-medium">({count})</span>
        </span>
      );
    },
    meta: { align: 'end', className: 'font-mono whitespace-nowrap' },
  },
];

/** The API's ranked rows as table rows, each with its per-environment rows. */
function boardRows(board: Leaderboard): BoardRow[] {
  return board.rows.map((row, index) => ({
    id: row.solver.id,
    kind: 'solver',
    rank: index + 1,
    solver: row.solver,
    totals: row.totals,
    covered: row.environments_covered,
    of: row.environments.length,
    environments: row.environments.map((env) => ({
      id: `${row.solver.id}/${env.environment}`,
      kind: 'environment',
      environment: env.environment,
      totals: env.totals,
    })),
  }));
}

interface LeaderboardTableProps {
  board: Leaderboard | undefined;
  error?: string;
}

/** Models (and the reference and pasted solutions) ranked by mean score; Enter or click shows a row's environments. */
export function LeaderboardTable({ board, error }: LeaderboardTableProps) {
  return (
    <DataTable
      label="Leaderboard"
      data={board ? boardRows(board) : []}
      columns={columns}
      getSubRows={(row) => (row.kind === 'solver' ? row.environments : undefined)}
      empty={
        <EmptyState
          icon={RiTrophyLine}
          title={error ? 'Could not load the leaderboard' : board ? 'No attempts yet' : 'Loading leaderboard'}
        >
          {error ??
            (board
              ? 'Trace episodes of these environments with dg.trace(env, AgentMeta(name=..., model=...)), or run a reference or pasted solution from Runs.'
              : null)}
        </EmptyState>
      }
    />
  );
}
