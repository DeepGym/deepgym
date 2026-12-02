'use client';

import { RiDeleteBinLine, RiEditLine, RiListCheck3 } from '@remixicon/react';
import { useRouter } from 'next/navigation';
import { useState } from 'react';
import { Button, ButtonLink } from '@/components/base/buttons/button';
import { Tab, TabPanel, Tabs } from '@/components/base/tabs/tabs';
import { Card } from '@/components/ui/card';
import { ConfirmDialog } from '@/components/ui/confirm-dialog';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { Notice } from '@/components/ui/notice';
import { PageHeader } from '@/components/ui/page-header';
import { TabStrip } from '@/components/ui/tab-strip';
import { api, useApi } from '@/lib/api';
import { timeAgo } from '@/lib/format';
import type { Leaderboard, TaskSet, TaskSetTasks } from '@/lib/types';
import { useQueryParam } from '@/lib/use-query-param';
import { LeaderboardKpis } from './leaderboard-kpis';
import { LeaderboardTable } from './leaderboard-table';
import { TasksTable } from './tasks-table';
import { TaskSetDialog } from './taskset-dialog';

const POLL_MS = 10_000;

/** Says how many trace files the totals leave out because they could not be read. */
function UnreadableNote({ count }: { count: number | undefined }) {
  if (!count) return null;
  return (
    <Notice tone="warning" className="mb-3">
      {count} trace file{count === 1 ? '' : 's'} could not be read and {count === 1 ? 'is' : 'are'} left out;
      the console log names each one.
    </Notice>
  );
}

function TasksTab({ id }: { id: string }) {
  const { data, error } = useApi<TaskSetTasks>(`/tasksets/${id}/tasks`, POLL_MS);
  return (
    <>
      <UnreadableNote count={data?.unreadable_traces} />
      <Card flush>
        <TasksTable tasks={data?.environments} error={error} />
      </Card>
    </>
  );
}

function LeaderboardTab({ id }: { id: string }) {
  const { data, error } = useApi<Leaderboard>(`/tasksets/${id}/leaderboard`, POLL_MS);
  return (
    <>
      <UnreadableNote count={data?.unreadable_traces} />
      <LeaderboardKpis board={data} />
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
        <p className="text-body-regular break-words whitespace-pre-wrap text-text-primary">
          {taskset.description}
        </p>
      ) : (
        <p className="text-body-regular text-text-tertiary">
          No description yet; edit the task set to add one.
        </p>
      )}
      <dl className="mt-4 grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1.5 text-caption-1-medium">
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
  const [tab, setTab] = useQueryParam('tab');
  const [editing, setEditing] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const { data: taskset, error, reload } = useApi<TaskSet>(id ? `/tasksets/${id}` : null);

  if (!id || error) {
    return (
      <EmptyState icon={RiListCheck3} title={id ? 'Task set not found' : 'No task set selected'}>
        {error && <p className="mb-3">{error}</p>}
        <ButtonLink size="small" variant="secondary" href="/tasksets/">
          Back to task sets
        </ButtonLink>
      </EmptyState>
    );
  }
  if (!taskset) return <Loading label={`Loading task set ${id}`} />;

  const count = taskset.environments.length;
  return (
    <>
      <PageHeader
        breadcrumb={[
          { label: 'Task sets', href: '/tasksets/' },
          { label: <span className="font-mono">{taskset.id}</span> },
        ]}
        title={taskset.name}
        description={`${count} environment${count === 1 ? '' : 's'}, updated ${timeAgo(taskset.updated_at)}`}
        actions={
          <>
            <Button variant="secondary" leadingIcon={RiEditLine} onClick={() => setEditing(true)}>
              Edit
            </Button>
            <Button variant="secondary" leadingIcon={RiDeleteBinLine} onClick={() => setDeleting(true)}>
              Delete
            </Button>
          </>
        }
      />
      <Tabs
        selectedKey={tab ?? 'tasks'}
        onSelectionChange={(key) => setTab(key === 'tasks' ? null : String(key))}
      >
        <TabStrip aria-label="Task set">
          <Tab id="tasks" count={count}>
            Tasks
          </Tab>
          <Tab id="leaderboard">Leaderboard</Tab>
          <Tab id="description">Description</Tab>
        </TabStrip>
        {/* Keyed by the last edit, so a changed set of environments is fetched at once. */}
        <TabPanel id="tasks">
          <TasksTab key={taskset.updated_at} id={taskset.id} />
        </TabPanel>
        <TabPanel id="leaderboard">
          <LeaderboardTab key={taskset.updated_at} id={taskset.id} />
        </TabPanel>
        <TabPanel id="description">
          <DescriptionTab taskset={taskset} />
        </TabPanel>
      </Tabs>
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
