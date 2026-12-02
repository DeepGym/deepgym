'use client';

import { RiAddLine, RiCompass3Line, RiFolderDownloadLine, RiListCheck3 } from '@remixicon/react';
import type { ColumnDef } from '@tanstack/react-table';
import { useRouter } from 'next/navigation';
import { Button, ButtonLink } from '@/components/base/buttons/button';
import { Card } from '@/components/ui/card';
import { DataTable } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { PageHeader } from '@/components/ui/page-header';
import { ScoreChip } from '@/components/ui/status-badge';
import { timeAgo } from '@/lib/format';
import type { TaskSetPage, TaskSetSummary } from '@/lib/types';
import { useHotkey } from '@/lib/use-hotkey';
import { usePagedApi } from '@/lib/use-paged-api';
import { useQueryParam } from '@/lib/use-query-param';
import { HarborImportDialog } from './harbor-import-dialog';
import { SolverName } from './solver-name';
import { TaskSetDialog } from './taskset-dialog';

const columns: ColumnDef<TaskSetSummary>[] = [
  {
    id: 'name',
    header: 'Task set',
    cell: ({ row }) => (
      <div className="flex min-w-0 flex-col">
        <span
          title={row.original.name}
          className="block max-w-96 truncate text-body-2-medium text-text-primary"
        >
          {row.original.name}
        </span>
        {row.original.description && (
          <span
            title={row.original.description}
            className="block max-w-96 truncate text-caption-1-medium text-text-tertiary"
          >
            {row.original.description}
          </span>
        )}
      </div>
    ),
    meta: { className: 'min-w-56' },
  },
  {
    id: 'environments',
    header: 'Environments',
    cell: ({ row }) => row.original.environments.length,
    meta: { align: 'end', className: 'font-mono text-text-secondary' },
  },
  {
    id: 'attempts',
    header: 'Attempts',
    cell: ({ row }) => row.original.attempts,
    meta: { align: 'end', className: 'font-mono text-text-secondary' },
  },
  {
    id: 'best',
    header: 'Best model',
    cell: ({ row }) => {
      const { best_model: best, best_mean_score: score } = row.original;
      if (!best || score === null) return <span className="text-text-tertiary">-</span>;
      return (
        <span className="flex min-w-0 items-center gap-2">
          <ScoreChip score={score} />
          <SolverName solver={best} />
        </span>
      );
    },
    meta: { className: 'min-w-48' },
  },
  {
    id: 'updated',
    header: 'Updated',
    cell: ({ row }) => timeAgo(row.original.updated_at),
    meta: { align: 'end', className: 'whitespace-nowrap text-text-secondary' },
  },
];

/** Ways to start a task set: import Harbor tasks, or browse the environments to pick some. */
function GetStarted({ onImport }: { onImport: () => void }) {
  return (
    <div className="flex flex-col items-center gap-3">
      <p>Import a folder of Harbor tasks as one, or pick environments with New task set (press N).</p>
      <div className="flex flex-wrap justify-center gap-2">
        <Button size="small" leadingIcon={RiFolderDownloadLine} onClick={onImport}>
          Import from Harbor
        </Button>
        <ButtonLink size="small" variant="secondary" leadingIcon={RiCompass3Line} href="/environments/">
          Browse environments
        </ButtonLink>
      </div>
    </div>
  );
}

/**
 * Task sets a server page at a time, each with its best model. New task set (?new=) groups
 * environments; Import from Harbor (?import=) makes one from a local folder of Harbor tasks.
 */
export function TaskSetsPage() {
  const router = useRouter();
  const [creating, setCreating] = useQueryParam('new');
  const [importing, setImporting] = useQueryParam('import');
  useHotkey('n', () => setCreating('1'), creating === null && importing === null);
  const { data, error, paging } = usePagedApi<TaskSetPage>('/tasksets', 10_000);
  const open = (taskset: { id: string }) => router.push(`/tasksets/detail/?id=${taskset.id}`);

  return (
    <>
      <PageHeader
        title="Task sets"
        description="Group environments, then rank the models that attempted them. Reference and pasted runs show as their own rows."
        actions={
          <>
            <Button
              variant="secondary"
              leadingIcon={RiFolderDownloadLine}
              onClick={() => setImporting('harbor')}
            >
              Import from Harbor
            </Button>
            <Button leadingIcon={RiAddLine} onClick={() => setCreating('1')}>
              New task set
            </Button>
          </>
        }
      />
      <Card flush>
        <DataTable
          label="Task sets"
          data={data?.tasksets ?? []}
          columns={columns}
          serverPaging={paging}
          onRowAction={open}
          empty={
            !data && !error ? (
              <Loading label="Loading task sets" />
            ) : (
              <EmptyState icon={RiListCheck3} title={error ? 'Could not load task sets' : 'No task sets yet'}>
                {error ?? <GetStarted onImport={() => setImporting('harbor')} />}
              </EmptyState>
            )
          }
        />
      </Card>
      <TaskSetDialog open={creating !== null} onClose={() => setCreating(null)} onSaved={open} />
      <HarborImportDialog open={importing !== null} onClose={() => setImporting(null)} onImported={open} />
    </>
  );
}
