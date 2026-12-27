'use client';

import type { ColumnDef } from '@tanstack/react-table';
import { useRouter } from 'next/navigation';
import { DIFFICULTY_TIP } from '@/components/environments/difficulty';
import { envHref } from '@/components/environments/link';
import { AllLink } from '@/components/ui/all-link';
import { Card } from '@/components/ui/card';
import { ColumnHead } from '@/components/ui/column-head';
import { DataTable, NAME_CELL } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { NameLine } from '@/components/ui/name-column';
import { TableLoadError } from '@/components/ui/not-loaded';
import { KindBadge } from '@/components/ui/status-badge';
import type { EnvironmentSummary } from '@/lib/types';

/** How many environments the card names; its link says so and leads to every one of them. */
const LISTED = 14;

/** A phone keeps the id and the kind; the rest come back with room, the name that repeats the id last. */
const columns: ColumnDef<EnvironmentSummary>[] = [
  {
    id: 'id',
    accessorKey: 'id',
    header: 'Environment',
    cell: ({ row }) => <NameLine text={row.original.id} className="block" />,
    meta: { className: `${NAME_CELL} font-mono text-text-primary` },
  },
  {
    id: 'name',
    accessorKey: 'name',
    header: 'Name',
    meta: { className: 'text-text-secondary whitespace-nowrap', hideBelow: '56rem' },
  },
  {
    id: 'kind',
    accessorKey: 'kind',
    header: 'Kind',
    cell: ({ row }) => <KindBadge kind={row.original.kind} />,
    meta: { className: 'min-w-36' },
  },
  {
    id: 'domain',
    accessorKey: 'domain',
    header: 'Domain',
    meta: { className: 'min-w-32 whitespace-nowrap text-text-secondary', hideBelow: '40rem' },
  },
  {
    id: 'difficulty',
    accessorKey: 'difficulty',
    header: () => <ColumnHead label="Difficulty" tip={DIFFICULTY_TIP} />,
    meta: { className: 'min-w-28 whitespace-nowrap text-text-secondary', hideBelow: '40rem' },
  },
  {
    id: 'variants',
    accessorKey: 'variants',
    header: 'Tasks',
    meta: { align: 'end', className: 'min-w-24 tabular-nums', hideBelow: '40rem' },
  },
];

interface EnvironmentListProps {
  /** Undefined while loading. */
  environments: EnvironmentSummary[] | undefined;
  error?: string;
}

/** The environments of an install that has run nothing yet; a row opens the environment. */
export function EnvironmentList({ environments, error }: EnvironmentListProps) {
  const router = useRouter();
  const listed = environments?.slice(0, LISTED) ?? [];
  return (
    <Card
      title="Environments"
      flush={listed.length > 0}
      actions={
        <AllLink
          href="/environments/"
          noun="environments"
          listed={listed.length}
          total={environments?.length}
        />
      }
    >
      {listed.length ? (
        <DataTable
          label="Environments"
          data={listed}
          columns={columns}
          onRowAction={(env) => router.push(envHref(env.id))}
        />
      ) : error ? (
        <TableLoadError what="environments" error={error} />
      ) : environments ? (
        <EmptyState title="No environments yet">The first gym you build shows up here.</EmptyState>
      ) : (
        <Loading label="Loading environments" />
      )}
    </Card>
  );
}
