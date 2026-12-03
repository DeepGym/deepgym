'use client';

import type { ColumnDef } from '@tanstack/react-table';
import { useRouter } from 'next/navigation';
import { traceHref } from '@/components/jobs/results-grid';
import { Dash } from '@/components/ui/dash';
import { DataTable, NAME_CELL, type Paging } from '@/components/ui/data-table';
import { NameLine } from '@/components/ui/name-column';
import { ScoreBar } from '@/components/ui/score-bar';
import { TraceStatusBadge } from '@/components/ui/status-badge';
import { formatDuration, timeAgo } from '@/lib/format';
import { noVerdictHint } from '@/lib/trace';
import type { TraceRow } from '@/lib/types';
import { cx } from '@/utils/cx';
import { agentName, TraceNameCell } from './trace-name';
import { NoVerdictType, TraceVerdictBadge } from './trace-verdict';

/**
 * The most room an agent's and a model's name get, so a long model id is cut instead of pushing
 * the columns after it out of the card. It is what the table (the container, 100cqw) has left
 * after the columns that cannot give and the least width of the name.
 */
// ponytail: 45rem and 32rem are today's other columns, with nine and with six of them shown.
// Measure the table again when a column is added or widened.
const AGENT_ROOM = 'max-w-[calc((100cqw-45rem)*0.45)]';
const MODEL_ROOM = 'max-w-[calc(100cqw-32rem)] @min-[56rem]:max-w-[calc((100cqw-45rem)*0.55)]';

/**
 * A name cut with an ellipsis at the room `className` gives it, hover showing the whole of it: a
 * `NameLine`, whose column is gone before a table is narrow enough to wrap it.
 */
const oneLine = (value: string | null, className: string) =>
  value === null ? <Dash /> : <NameLine text={value} className={cx('block', className)} />;

/**
 * The name takes the room the other columns leave. A table short of room keeps the name and the
 * verdict: under 56rem the agent, status and duration go, under 40rem every other column too.
 * No header sorts: the order is the one the list's Sort control gave the rows.
 */
const columns: ColumnDef<TraceRow>[] = [
  {
    id: 'environment',
    accessorKey: 'environment',
    header: 'Environment',
    enableSorting: false,
    cell: ({ row }) => <TraceNameCell trace={row.original} />,
    meta: { className: `${NAME_CELL} font-mono text-text-primary` },
  },
  {
    id: 'agent',
    accessorKey: 'agent',
    header: 'Agent',
    enableSorting: false,
    // In words, not as the class path a script may record: Provenance and the Info tab have that.
    cell: ({ row }) => oneLine(agentName(row.original.agent), AGENT_ROOM),
    meta: { hideBelow: '56rem' },
  },
  {
    id: 'model',
    accessorKey: 'model',
    header: 'Model',
    enableSorting: false,
    cell: ({ row }) => oneLine(row.original.model, `font-mono ${MODEL_ROOM}`),
    meta: { className: 'text-text-secondary', hideBelow: '40rem' },
  },
  {
    id: 'verdict',
    accessorKey: 'verdict',
    header: 'Verdict',
    enableSorting: false,
    // The badge alone, so the row stays one line: the Score column says why nothing judged a trace.
    cell: ({ row: { original: trace } }) => (
      <span title={noVerdictHint(trace) ?? undefined}>
        <TraceVerdictBadge trace={trace} />
      </span>
    ),
    meta: { className: 'whitespace-nowrap' },
  },
  {
    id: 'status',
    accessorKey: 'status',
    header: 'Status',
    enableSorting: false,
    cell: ({ row }) => <TraceStatusBadge status={row.original.status} />,
    meta: { className: 'whitespace-nowrap', hideBelow: '56rem' },
  },
  {
    id: 'score',
    accessorKey: 'score',
    header: 'Score',
    enableSorting: false,
    // A trace nothing judged has no score: its error type stands where the score would, in the
    // dash's own quiet type and no wider than a score, so it reads without a hover. A judged
    // score takes the color of the verdict beside it.
    cell: ({ row: { original: trace } }) =>
      !trace.has_verdict && trace.error_type ? (
        <NoVerdictType errorType={trace.error_type} className="block max-w-27" />
      ) : (
        <ScoreBar score={trace.score} tone={trace.passed ? 'good' : 'bad'} />
      ),
    meta: { hideBelow: '40rem' },
  },
  {
    id: 'steps',
    accessorKey: 'steps',
    header: 'Steps',
    enableSorting: false,
    meta: { align: 'end', className: 'font-mono', hideBelow: '40rem' },
  },
  {
    id: 'duration',
    accessorKey: 'duration_ms',
    header: 'Duration',
    enableSorting: false,
    cell: ({ row }) => formatDuration(row.original.duration_ms),
    meta: { align: 'end', className: 'whitespace-nowrap font-mono text-text-secondary', hideBelow: '56rem' },
  },
  {
    id: 'started',
    accessorKey: 'started_at',
    header: 'Started',
    enableSorting: false,
    cell: ({ row }) => timeAgo(row.original.started_at),
    meta: { align: 'end', className: 'whitespace-nowrap text-text-secondary', hideBelow: '40rem' },
  },
];

interface TracesTableProps {
  traces: TraceRow[];
  /** Set when `traces` is one server page of several; without it they are every row. */
  paging?: Paging;
}

/** Traces as rows, in the order given; Enter or click opens the trace's page. */
export function TracesTable({ traces, paging }: TracesTableProps) {
  const router = useRouter();
  return (
    <DataTable
      label="Traces"
      data={traces}
      columns={columns}
      onRowAction={(trace) => router.push(traceHref(trace.id))}
      serverPaging={paging}
    />
  );
}
