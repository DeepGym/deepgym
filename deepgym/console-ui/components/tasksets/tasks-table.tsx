'use client';

import { RiStackLine } from '@remixicon/react';
import type { ColumnDef } from '@tanstack/react-table';
import Link from 'next/link';
import { DataTable } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { ScoreBar } from '@/components/ui/score-bar';
import { formatPercent, timeAgo } from '@/lib/format';
import type { TaskStats } from '@/lib/types';
import { scoreTone, type Tone } from '@/lib/verdict';
import { cx } from '@/utils/cx';

const BAR: Record<Tone, string> = {
  good: 'bg-status-lime-text',
  warn: 'bg-status-yellow-text',
  bad: 'bg-status-rose-text',
};

/** Judged attempts per score tenth as ten small bars, tinted by the score band each covers. */
function DistributionBar({ bins }: { bins: number[] }) {
  const tallest = Math.max(...bins);
  if (tallest === 0) return <span className="text-text-tertiary">-</span>;
  const described = bins
    .flatMap((count, index) => (count ? [`${count} at ${(index / 10).toFixed(1)}`] : []))
    .join(', ');
  return (
    <div role="img" aria-label={`Scores: ${described}`} className="flex h-6 w-24 items-end gap-px">
      {bins.map((count, index) => (
        <div
          key={index}
          className={cx('flex-1', count ? BAR[scoreTone(index / 10)] : 'bg-background-tertiary-default')}
          style={{ height: count ? `${Math.max((count / tallest) * 100, 12)}%` : '2px' }}
        />
      ))}
    </div>
  );
}

/** A task with the id the table keys its rows by. */
type TaskRow = TaskStats & { id: string };

const linkClass =
  'rounded-lg text-text-secondary underline-offset-2 outline-none hover:text-text-primary hover:underline focus-visible:ring-2 focus-visible:ring-border-focus-ring';

const columns: ColumnDef<TaskRow>[] = [
  {
    id: 'environment',
    accessorKey: 'environment',
    header: 'Environment',
    cell: ({ row }) => (
      <span className="font-mono text-body-2-medium text-text-primary">{row.original.environment}</span>
    ),
  },
  {
    id: 'attempts',
    accessorFn: (task) => task.totals.attempts,
    header: 'Attempts',
    meta: { align: 'end', className: 'font-mono text-text-secondary' },
  },
  {
    id: 'judged',
    accessorFn: (task) => task.totals.judged,
    header: 'Judged',
    meta: { align: 'end', className: 'font-mono text-text-secondary' },
  },
  {
    id: 'no_verdict',
    accessorFn: (task) => task.totals.no_verdict,
    header: 'No verdict',
    cell: ({ row }) => {
      const count = row.original.totals.no_verdict;
      return <span className={count ? 'text-status-yellow-text' : 'text-text-tertiary'}>{count}</span>;
    },
    meta: { align: 'end', className: 'font-mono' },
  },
  {
    id: 'mean_score',
    accessorFn: (task) => task.totals.mean_score ?? undefined,
    sortUndefined: 'last',
    header: 'Mean score',
    cell: ({ row }) => <ScoreBar score={row.original.totals.mean_score} />,
  },
  {
    id: 'pass_rate',
    accessorFn: (task) => task.pass_rate ?? undefined,
    sortUndefined: 'last',
    header: 'Pass rate',
    cell: ({ row }) => formatPercent(row.original.pass_rate),
    meta: { align: 'end', className: 'font-mono text-text-secondary' },
  },
  {
    id: 'distribution',
    header: 'Scores',
    enableSorting: false,
    cell: ({ row }) => <DistributionBar bins={row.original.score_bins} />,
  },
  {
    id: 'last',
    accessorFn: (task) => task.last_attempt_at ?? undefined,
    sortUndefined: 'last',
    header: 'Last attempt',
    cell: ({ row }) => (row.original.last_attempt_at ? timeAgo(row.original.last_attempt_at) : '-'),
    meta: { align: 'end', className: 'whitespace-nowrap text-text-secondary' },
  },
  {
    id: 'links',
    header: 'Open',
    enableSorting: false,
    cell: ({ row }) => {
      const env = encodeURIComponent(row.original.environment);
      return (
        <span className="flex gap-3 text-caption-1-medium whitespace-nowrap">
          <Link href={`/environments/?env=${env}`} className={linkClass}>
            Environment
          </Link>
          <Link href={`/traces/?environment=${env}`} className={linkClass}>
            Traces
          </Link>
          <Link href={`/runs/?environment=${env}`} className={linkClass}>
            Runs
          </Link>
        </span>
      );
    },
  },
];

interface TasksTableProps {
  tasks: TaskStats[] | undefined;
  error?: string;
}

/** A task set's environments in its order, each totalled across every model and console run. */
export function TasksTable({ tasks, error }: TasksTableProps) {
  return (
    <DataTable
      label="Environments"
      data={(tasks ?? []).map((task) => ({ ...task, id: task.environment }))}
      columns={columns}
      empty={
        <EmptyState icon={RiStackLine} title={error ? 'Could not load environments' : 'Loading environments'}>
          {error}
        </EmptyState>
      }
    />
  );
}
