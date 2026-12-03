'use client';

import type { ColumnDef } from '@tanstack/react-table';
import { DataTable, NAME_CELL, type Paging } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { NameLine } from '@/components/ui/name-column';
import { TableLoadError } from '@/components/ui/not-loaded';
import { StatusBadge } from '@/components/ui/status-badge';
import { formatPercent, formatScore, timeAgo } from '@/lib/format';
import { isWorking, jobTitle, spendText } from '@/lib/job-stats';
import type { JobSummary } from '@/lib/types';
import { totalColumns } from './spend';
import { VerdictStrip } from './verdict-strip';

/** The second fact of a cell, after the one the column is named for. */
const QUIET = 'shrink-0 text-caption-1-regular text-text-tertiary';
/**
 * The agent gives way in a narrow table, where it stays for screen readers and in the cell's
 * tooltip: it shows from a 72rem table (a 1440 window). A 1280 window leaves the table about 990px.
 * The table is the container these widths measure (components/ui/data-table.tsx).
 */
const AGENT = `${QUIET} @max-6xl:sr-only`;

/** A phone keeps the job's name and its verdicts; the other columns come back with room. */
const columns: ColumnDef<JobSummary>[] = [
  {
    id: 'job',
    header: 'Job',
    cell: ({ row }) => {
      const title = jobTitle(row.original);
      return <NameLine text={title} className="block" />;
    },
    meta: { className: `${NAME_CELL} text-body-2-medium` },
  },
  {
    id: 'model',
    header: 'Model',
    // The cell is capped, and a long model id is the part that is cut short: the agent stays whole.
    cell: ({ row }) => (
      <span
        title={`${row.original.model}, ${row.original.agent}`}
        className="flex max-w-56 items-baseline gap-1.5 whitespace-nowrap @max-6xl:max-w-24"
      >
        <span className="min-w-0 truncate font-mono text-text-secondary">{row.original.model}</span>
        <span className={AGENT}>{row.original.agent}</span>
      </span>
    ),
    meta: { hideBelow: '56rem' },
  },
  {
    id: 'status',
    header: 'Status',
    // While a job works, how many of its runs finished follows its status.
    cell: ({ row }) => {
      const job = row.original;
      return (
        <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
          <StatusBadge status={job.status} />
          {isWorking(job) && (
            <span className={`${QUIET} tabular-nums`}>
              {job.finished}/{job.episode_count}
              <span className="sr-only"> runs finished</span>
            </span>
          )}
        </span>
      );
    },
    meta: { hideBelow: '40rem' },
  },
  {
    id: 'verdicts',
    header: 'Verdicts',
    cell: ({ row }) => <VerdictStrip totals={row.original} className="w-10" />,
  },
  {
    id: 'pass',
    header: 'pass@1',
    cell: ({ row }) => formatPercent(row.original.pass_at_1),
    meta: { align: 'end', className: 'whitespace-nowrap tabular-nums', hideBelow: '40rem' },
  },
  {
    id: 'mean',
    header: 'Mean',
    cell: ({ row }) => formatScore(row.original.mean_score),
    meta: { align: 'end', className: 'whitespace-nowrap tabular-nums', hideBelow: '40rem' },
  },
  // A lower bound reads "≥" in this table; the job page says "at least".
  ...totalColumns<JobSummary>('≥ ').map((column) => ({
    ...column,
    meta: { ...column.meta, hideBelow: '56rem' as const },
  })),
  {
    id: 'created',
    header: 'Created',
    cell: ({ row }) => timeAgo(row.original.created_at),
    meta: { align: 'end', className: 'whitespace-nowrap text-text-secondary', hideBelow: '56rem' },
  },
];

interface JobsTableProps {
  /** The page of jobs; undefined until one loads. */
  jobs: JobSummary[] | undefined;
  paging: Paging;
  /** Why the last request failed. The table says it only while no page has loaded. */
  error?: string;
  onOpen: (job: JobSummary) => void;
}

/**
 * One server page of jobs, newest first; Enter or click opens the job. The strip shows each job's
 * verdicts, and the done count follows the status while the job works; pass@1 and the mean score
 * count graded episodes only, and episodes without a verdict are counted apart. Tokens and cost
 * have their columns once a job on the page recorded either: a column of dashes says nothing. Every
 * row is one line: in a 1280 window the agent leaves the screen first, then a long model id and a
 * long job name are cut short.
 */
export function JobsTable({ jobs, paging, error, onOpen }: JobsTableProps) {
  const recorded = jobs?.some((job) => spendText(job).recorded);
  const shown = recorded ? columns : columns.filter(({ id }) => id !== 'tokens' && id !== 'cost');
  return (
    <DataTable
      label="Jobs"
      data={jobs ?? []}
      columns={shown}
      onRowAction={onOpen}
      serverPaging={paging}
      empty={
        jobs ? (
          <EmptyState title="No jobs yet">
            Run a model or agent over environments with New job (press N).
          </EmptyState>
        ) : error ? (
          <TableLoadError what="jobs" error={error} />
        ) : (
          <Loading label="Loading jobs" />
        )
      }
    />
  );
}
