'use client';

import type { ColumnDef } from '@tanstack/react-table';
import { solutionRunsHref } from '@/components/runs/href';
import { DataTable, NAME_CELL } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { NameLine } from '@/components/ui/name-column';
import { TableLoadError } from '@/components/ui/not-loaded';
import { SCORE_FILL, ScoreBar } from '@/components/ui/score-bar';
import { NoVerdictCount } from '@/components/ui/status-badge';
import { TextLink } from '@/components/ui/text-link';
import { formatPercent, timeAgo } from '@/lib/format';
import { scoreTone } from '@/lib/verdict';
import { cx } from '@/utils/cx';
import { NotedFigure } from './noted-figure';
import type { Counts, TaskResults } from './without-solutions';

/**
 * Judged attempts per score tenth as ten small bars, tinted by the score band each covers; a tenth
 * with none is a neutral sliver. Attempts with no verdict have no score, so they are in no bar: the
 * No verdict column counts them. With nothing judged there is no bar at all, only a dash: ten empty
 * bars would read as ten zeros.
 */
function DistributionBar({ bins }: { bins: number[] }) {
  const tallest = Math.max(...bins);
  if (tallest === 0) return <span className="text-text-tertiary">-</span>;
  const described = bins
    .flatMap((count, index) =>
      count ? [`${count} at ${(index / 10).toFixed(1)} to ${((index + 1) / 10).toFixed(1)}`] : [],
    )
    .join(', ');
  return (
    <div role="img" aria-label={`Scores: ${described}`} className="flex h-6 w-24 items-end gap-px">
      {bins.map((count, index) => (
        <div
          key={index}
          className={cx(
            'flex-1',
            count ? SCORE_FILL[scoreTone(index / 10)] : 'bg-background-tertiary-default',
          )}
          style={{ height: count ? `${Math.max((count / tallest) * 100, 12)}%` : '2px' }}
        />
      ))}
    </div>
  );
}

/** A task with the id the table keys its rows by. */
type Row = TaskResults & { id: string };

/** Some runs in words: "1 of 2 passed, 1 no verdict". */
const runsInWords = ({ judged, passed, no_verdict }: Counts): string =>
  [judged ? `${passed} of ${judged} passed` : '', no_verdict ? `${no_verdict} no verdict` : '']
    .filter(Boolean)
    .join(', ');

/**
 * The runs of the solutions run directly on an environment, a line each: no model column counts
 * them. The reference's line is in the pass color when every judged run of it passed. A pasted
 * solution's takes no verdict color: it may be a wrong answer meant to fail.
 */
function SolutionRuns({ task: { reference, pasted } }: { task: TaskResults }) {
  const passing = reference !== null && reference.judged > 0 && reference.passed === reference.judged;
  return (
    <span className="flex flex-col text-caption-1-regular">
      {reference && (
        <span className={cx(passing && 'text-verdict-pass')}>reference {runsInWords(reference)}</span>
      )}
      {pasted && <span>pasted {runsInWords(pasted)}</span>}
    </span>
  );
}

const columns: ColumnDef<Row>[] = [
  {
    id: 'environment',
    accessorKey: 'environment',
    header: 'Environment',
    // The name is the link to the environment, in the text color: the accent is for the links at the end.
    cell: ({ row }) => (
      <>
        <TextLink
          href={`/environments/?env=${encodeURIComponent(row.original.environment)}`}
          className="block text-text-primary"
        >
          <NameLine text={row.original.environment} className="block" />
        </TextLink>
        {/* A table too narrow for the Solutions column says them here: they show whether the gym works. */}
        {(row.original.reference || row.original.pasted) && (
          <span className="hidden font-sans whitespace-normal text-text-secondary @max-[56rem]:block">
            <SolutionRuns task={row.original} />
          </span>
        )}
      </>
    ),
    meta: { className: `${NAME_CELL} font-mono text-body-2-medium @max-[56rem]:py-1.5` },
  },
  {
    id: 'attempts',
    accessorFn: (task) => task.totals.attempts,
    header: 'Model attempts',
    meta: { align: 'end', className: 'tabular-nums text-text-secondary', hideBelow: '40rem' },
  },
  {
    id: 'no_verdict',
    accessorFn: (task) => task.totals.no_verdict,
    header: 'No verdict',
    cell: ({ row }) => <NoVerdictCount count={row.original.totals.no_verdict} />,
    meta: { align: 'end', className: 'tabular-nums' },
  },
  {
    id: 'mean_score',
    accessorFn: (task) => task.totals.mean_score ?? undefined,
    sortUndefined: 'last',
    header: 'Mean score',
    cell: ({ row }) => <ScoreBar score={row.original.totals.mean_score} />,
    meta: { hideBelow: '40rem' },
  },
  {
    id: 'pass_rate',
    accessorFn: ({ totals }) => (totals.judged ? totals.passed / totals.judged : undefined),
    sortUndefined: 'last',
    header: 'Pass rate',
    // Passed of judged, with the two counts beside the rate: attempts with no verdict are in neither.
    cell: ({ row }) => {
      const { totals } = row.original;
      if (!totals.judged) return <span className="text-text-tertiary">-</span>;
      return (
        <NotedFigure note={`${totals.passed} of ${totals.judged}`}>
          {formatPercent(totals.passed / totals.judged)}
        </NotedFigure>
      );
    },
    meta: { align: 'end', className: 'tabular-nums whitespace-nowrap text-text-secondary' },
  },
  {
    id: 'distribution',
    header: 'Scores',
    enableSorting: false,
    cell: ({ row }) => (
      <span className="flex items-end gap-2">
        <DistributionBar bins={row.original.score_bins} />
        {row.original.bins_hold_solutions && (
          <span className="text-caption-2-medium whitespace-nowrap text-text-tertiary">with solutions</span>
        )}
      </span>
    ),
    meta: { hideBelow: '56rem' },
  },
  {
    // The reference is the gym's own answer and a pasted solution is no model's, so their runs are
    // in no count to its left.
    id: 'solutions',
    header: 'Solutions',
    enableSorting: false,
    cell: ({ row }) =>
      row.original.reference || row.original.pasted ? (
        <SolutionRuns task={row.original} />
      ) : (
        <span className="text-text-tertiary">-</span>
      ),
    meta: { className: 'tabular-nums whitespace-nowrap text-text-secondary', hideBelow: '56rem' },
  },
  {
    id: 'last',
    accessorFn: (task) => task.last_attempt_at ?? undefined,
    sortUndefined: 'last',
    header: 'Last run',
    cell: ({ row }) => (row.original.last_attempt_at ? timeAgo(row.original.last_attempt_at) : '-'),
    meta: { align: 'end', className: 'whitespace-nowrap text-text-secondary', hideBelow: '56rem' },
  },
  {
    id: 'links',
    header: 'Open',
    enableSorting: false,
    cell: ({ row }) => {
      const env = encodeURIComponent(row.original.environment);
      return (
        <span className="flex gap-3 text-caption-1-medium whitespace-nowrap">
          <TextLink href={`/traces/?environment=${env}`}>Traces</TextLink>
          <TextLink href={solutionRunsHref({ environment: row.original.environment })}>Runs</TextLink>
        </span>
      );
    },
    meta: { hideBelow: '40rem' },
  },
];

/**
 * A task set's environments in its order, each totalled across the models' attempts, with the
 * reference's and the pasted solutions' runs in a column apart. `tasks` is undefined while they load,
 * and when they did not: `error` then says why.
 */
export function TasksTable({ tasks, error }: { tasks: TaskResults[] | undefined; error?: string }) {
  return (
    <DataTable
      label="Environments"
      data={(tasks ?? []).map((task) => ({ ...task, id: task.environment }))}
      columns={columns}
      empty={
        tasks ? (
          <EmptyState title="This task set has no environments yet">Edit it to add some.</EmptyState>
        ) : error ? (
          <TableLoadError what="environments" error={error} />
        ) : (
          <Loading label="Loading environments" />
        )
      }
    />
  );
}
