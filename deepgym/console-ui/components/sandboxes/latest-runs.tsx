'use client';

import type { ColumnDef } from '@tanstack/react-table';
import { useRouter } from 'next/navigation';
import { AllLink } from '@/components/ui/all-link';
import { Card } from '@/components/ui/card';
import { DataTable, NAME_CELL } from '@/components/ui/data-table';
import { NameLine } from '@/components/ui/name-column';
import { TableLoadError } from '@/components/ui/not-loaded';
import { RunVerdictBadge } from '@/components/ui/status-badge';
import { formatDuration, timeAgo } from '@/lib/format';
import type { RunPage, RunSummary } from '@/lib/types';

/** How many of the newest runs the card lists; its link says so and leads to every one of them. */
export const LISTED_RUNS = 8;

/**
 * The newest first, as the API sends them: sorting eight rows would only hide that order. A phone
 * keeps the name and the verdict: with the provider beside them the name would have no room.
 */
const columns: ColumnDef<RunSummary>[] = [
  {
    id: 'environment',
    header: 'Environment',
    enableSorting: false,
    cell: ({ row }) => <NameLine text={row.original.environment} className="block" />,
    meta: { className: `${NAME_CELL} font-mono text-text-primary` },
  },
  {
    id: 'provider',
    accessorKey: 'provider',
    header: 'Provider',
    enableSorting: false,
    meta: { className: 'font-mono whitespace-nowrap text-text-secondary', hideBelow: '40rem' },
  },
  {
    id: 'verdict',
    header: 'Verdict',
    enableSorting: false,
    cell: ({ row }) => <RunVerdictBadge run={row.original} />,
    meta: { className: 'min-w-28' },
  },
  {
    id: 'duration',
    header: 'Duration',
    enableSorting: false,
    cell: ({ row }) => formatDuration(row.original.duration_ms),
    meta: {
      align: 'end',
      className: 'min-w-24 whitespace-nowrap text-text-secondary tabular-nums',
      hideBelow: '40rem',
    },
  },
  {
    id: 'started',
    header: 'Started',
    enableSorting: false,
    cell: ({ row }) => timeAgo(row.original.created_at),
    meta: {
      align: 'end',
      className: 'min-w-28 whitespace-nowrap text-text-tertiary tabular-nums',
      hideBelow: '40rem',
    },
  },
];

interface LatestRunsProps {
  /** The newest runs, newest first; undefined while loading. */
  page: RunPage | undefined;
  error?: string;
}

/**
 * The newest runs with the provider each one ran on: a run has a sandbox of its own, so this is
 * where the last sandboxes went. A row opens its run. Before the first run there is no card: the
 * usage card above already says so.
 */
export function LatestRuns({ page, error }: LatestRunsProps) {
  const router = useRouter();
  const runs = page?.runs ?? [];
  if (!runs.length && !error) return null;
  return (
    <Card
      title="Latest runs"
      flush={runs.length > 0}
      actions={<AllLink href="/runs/?kind=solutions" noun="runs" listed={runs.length} total={page?.total} />}
    >
      {runs.length ? (
        <DataTable
          label="Latest runs"
          data={runs}
          columns={columns}
          onRowAction={(run) => router.push(`/runs/detail/?id=${run.id}`)}
        />
      ) : (
        error && <TableLoadError what="runs" error={error} />
      )}
    </Card>
  );
}
