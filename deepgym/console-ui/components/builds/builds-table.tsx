'use client';

import type { ColumnDef } from '@tanstack/react-table';
import { CopyButton } from '@/components/ui/copy-button';
import { DataTable, NAME_CELL, type Paging, RowControl } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { NameLine } from '@/components/ui/name-column';
import { TableLoadError } from '@/components/ui/not-loaded';
import { formatDuration } from '@/lib/format';
import { agentLabel, buildDuration, buildTitle } from './build';
import { BuildStatusBadge } from './build-status-badge';
import { ShortId } from './short-id';
import { TimeAgo } from './time-ago';
import type { BuildSummary } from './types';

/**
 * The gym has the room the other columns leave. A phone keeps the gym and the status; the agent
 * and the times come back with room, and the source with more.
 */
const columns: ColumnDef<BuildSummary>[] = [
  {
    id: 'gym',
    header: 'Gym',
    cell: ({ row: { original: build } }) =>
      build.gym ? (
        <>
          <NameLine text={build.gym} className="font-mono text-body-2-medium" />{' '}
          <ShortId value={build.id} className="ms-1 text-text-tertiary" />
        </>
      ) : (
        // Named by its id alone. Where the cell is too narrow, the words are cut and the id stays whole.
        <span className="flex items-center gap-2">
          <NameLine text={buildTitle(build)} className="min-w-0 text-text-tertiary" />
          {/* The whole id is on a button: a touch screen has no tooltip. */}
          <span className="flex shrink-0 items-center gap-1">
            <ShortId value={build.id} className="text-text-tertiary" />
            <RowControl>
              <CopyButton text={build.id} label="Copy build id" />
            </RowControl>
          </span>
        </span>
      ),
    meta: { className: NAME_CELL },
  },
  {
    id: 'status',
    header: 'Status',
    cell: ({ row }) => <BuildStatusBadge status={row.original.status} />,
    meta: { className: 'whitespace-nowrap' },
  },
  {
    id: 'source',
    header: 'Source',
    cell: ({ row }) => (
      // Cut at 20rem, so a long source never takes the gym's room, and cut from its start: sources
      // share their first folders, and the end tells them apart. The whole of it is in the title.
      <span title={row.original.source} dir="rtl" className="block max-w-80 truncate text-left">
        <bdi dir="ltr">{row.original.source}</bdi>
      </span>
    ),
    meta: { className: 'font-mono text-text-secondary', hideBelow: '56rem' },
  },
  {
    id: 'agent',
    header: 'Agent',
    cell: ({ row }) => agentLabel(row.original.agent),
    meta: { className: 'whitespace-nowrap text-text-secondary', hideBelow: '40rem' },
  },
  {
    id: 'started',
    header: 'Started',
    cell: ({ row }) => <TimeAgo at={row.original.started_at} />,
    meta: { align: 'end', className: 'whitespace-nowrap text-text-secondary', hideBelow: '40rem' },
  },
  {
    id: 'took',
    header: 'Took',
    cell: ({ row }) => formatDuration(buildDuration(row.original)),
    meta: {
      align: 'end',
      className: 'whitespace-nowrap tabular-nums text-text-secondary',
      hideBelow: '40rem',
    },
  },
];

interface BuildsTableProps {
  /** The page of builds; undefined until the first answer for it. */
  builds: BuildSummary[] | undefined;
  paging: Paging;
  /** Why the last request failed; it stands in for the rows only until a page has loaded. */
  error?: string;
  onOpen: (build: BuildSummary) => void;
}

/**
 * One server page of builds, newest first; Enter or click opens the build. Until the page is in,
 * the rows' place says it is loading, or why it did not load; a page with no rows says that no
 * build has the picked status.
 */
export function BuildsTable({ builds, paging, error, onOpen }: BuildsTableProps) {
  return (
    <DataTable
      label="Builds"
      data={builds ?? []}
      columns={columns}
      onRowAction={onOpen}
      serverPaging={paging}
      empty={
        builds ? (
          <EmptyState title="No builds match">Change the status filter.</EmptyState>
        ) : error ? (
          <TableLoadError what="builds" error={error} />
        ) : (
          <Loading label="Loading builds" />
        )
      }
    />
  );
}
