'use client';

import { useRouter } from 'next/navigation';
import { useId, useState } from 'react';
import { Button } from '@/components/affect/button-clean';
import { SegmentedControl } from '@/components/affect/segmented-control-clean';
import { Card } from '@/components/ui/card';
import { ConfirmDialog } from '@/components/ui/confirm-dialog';
import { EmptyState } from '@/components/ui/empty-state';
import { LoadError, NotLoaded } from '@/components/ui/not-loaded';
import { Notice } from '@/components/ui/notice';
import { PageHeader } from '@/components/ui/page-header';
import { api, useApi } from '@/lib/api';
import { plural, timeAgo } from '@/lib/format';
import type { Leaderboard, TaskSet, TaskSetTasks } from '@/lib/types';
import { useQueryParam, useUrlTab } from '@/lib/use-query-param';
import { LeaderboardKpis } from './leaderboard-kpis';
import { LeaderboardTable } from './leaderboard-table';
import { TasksTable } from './tasks-table';
import { TaskSetDialog } from './taskset-dialog';
import { withoutSolutions } from './without-solutions';

const POLL_MS = 10_000;

/** The page's tabs, in order; the first is the one shown when the URL names none. */
const TABS = [
  { value: 'tasks', label: 'Environments' },
  { value: 'leaderboard', label: 'Leaderboard' },
  { value: 'description', label: 'Description' },
] as const;

/** Says how many trace files the totals leave out because they could not be read. */
function UnreadableNote({ count }: { count: number | undefined }) {
  if (!count) return null;
  return (
    <Notice tone="warning">
      {plural(count, 'trace file')} could not be read and {count === 1 ? 'is' : 'are'} left out; the DeepGym
      log names each one.
    </Notice>
  );
}

function TasksTab({ id }: { id: string }) {
  const tasks = useApi<TaskSetTasks>(`/tasksets/${id}/tasks`, POLL_MS);
  // The leaderboard has each solver's totals per environment, which sets the reference's runs apart.
  const board = useApi<Leaderboard>(`/tasksets/${id}/leaderboard`, POLL_MS);
  const rows = tasks.data && board.data && withoutSolutions(tasks.data.environments, board.data);
  const error = tasks.error ?? board.error;
  return (
    <>
      {rows && <LoadError what="the environments" error={error} stale />}
      <UnreadableNote count={tasks.data?.unreadable_traces} />
      <Card flush>
        <TasksTable tasks={rows} error={error} />
      </Card>
    </>
  );
}

function LeaderboardTab({ id }: { id: string }) {
  const { data, error } = useApi<Leaderboard>(`/tasksets/${id}/leaderboard`, POLL_MS);
  return (
    <>
      {data && <LoadError what="the leaderboard" error={error} stale />}
      <UnreadableNote count={data?.unreadable_traces} />
      {/* Totals that did not load have no dashes to wait behind: the table says why under them. */}
      {(data || !error) && <LeaderboardKpis board={data} />}
      <Card flush>
        <LeaderboardTable board={data} error={error} />
      </Card>
    </>
  );
}

function DescriptionTab({ taskset }: { taskset: TaskSet }) {
  return (
    <Card>
      {taskset.description ? (
        <p className="text-body-2-regular break-words whitespace-pre-wrap text-text-primary">
          {taskset.description}
        </p>
      ) : (
        <EmptyState title="No description yet">Edit the task set to add one.</EmptyState>
      )}
      <dl className="mt-3 grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1.5 border-t border-separator-border pt-3 text-caption-1-regular">
        <dt className="text-text-tertiary">Id</dt>
        <dd className="font-mono break-all text-text-primary">{taskset.id}</dd>
        <dt className="text-text-tertiary">Created</dt>
        <dd className="text-text-primary">{timeAgo(taskset.created_at)}</dd>
        <dt className="text-text-tertiary">Updated</dt>
        <dd className="text-text-primary">{timeAgo(taskset.updated_at)}</dd>
      </dl>
    </Card>
  );
}

/** One task set (?id=): its environments, its leaderboard and its description, as tabs (?tab=). */
export function TaskSetDetailPage() {
  const router = useRouter();
  const [id] = useQueryParam('id');
  const [tab, setTab] = useUrlTab('tab', TABS);
  const [editing, setEditing] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const panelId = useId();
  const {
    data: taskset,
    error,
    notFound,
    reload,
  } = useApi<TaskSet>(id ? `/tasksets/${encodeURIComponent(id)}` : null);

  if (!taskset || notFound) {
    return (
      <NotLoaded
        title="Task set"
        list={{ label: 'Task sets', href: '/tasksets/' }}
        id={id}
        error={error}
        notFound={notFound}
      />
    );
  }

  const count = taskset.environments.length;
  return (
    <>
      <PageHeader
        breadcrumb={[
          { label: 'Task sets', href: '/tasksets/' },
          { label: <span className="font-mono">{taskset.id}</span> },
        ]}
        title={taskset.name}
        description={`${plural(count, 'environment')}, updated ${timeAgo(taskset.updated_at)}`}
        actions={
          <>
            <Button variant="secondary" size="sm" onClick={() => setEditing(true)}>
              Edit
            </Button>
            <Button variant="secondary" size="sm" onClick={() => setDeleting(true)}>
              Delete
            </Button>
          </>
        }
        tabs={
          <SegmentedControl
            variant="underline"
            kind="tabs"
            aria-label="Task set"
            options={TABS.map((option) => ({
              ...option,
              count: option.value === 'tasks' ? count : undefined,
              controls: panelId,
            }))}
            value={tab.value}
            onChange={setTab}
          />
        }
      />
      <div role="tabpanel" id={panelId} aria-label={tab.label} className="flex flex-col gap-3">
        {/* A reload after an edit that fails keeps the set as it last loaded. */}
        <LoadError what="this task set" error={error} stale />
        {/* Keyed by the last edit, so a changed set of environments is fetched at once. */}
        {tab.value === 'tasks' && <TasksTab key={taskset.updated_at} id={taskset.id} />}
        {tab.value === 'leaderboard' && <LeaderboardTab key={taskset.updated_at} id={taskset.id} />}
        {tab.value === 'description' && <DescriptionTab taskset={taskset} />}
      </div>
      <TaskSetDialog
        open={editing}
        taskset={taskset}
        onClose={() => setEditing(false)}
        onSaved={() => {
          setEditing(false);
          void reload();
        }}
      />
      <ConfirmDialog
        isOpen={deleting}
        title="Delete task set"
        confirmLabel="Delete"
        onClose={() => setDeleting(false)}
        onConfirm={async () => {
          await api(`/tasksets/${taskset.id}`, { method: 'DELETE' });
          router.push('/tasksets/');
        }}
      >
        Delete <span className="text-text-primary">{taskset.name}</span>? Its traces and runs stay; only the
        grouping goes.
      </ConfirmDialog>
    </>
  );
}
