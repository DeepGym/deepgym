'use client';

import { RiAddLine } from '@remixicon/react';
import { useRouter } from 'next/navigation';
import { Button } from '@/components/base/buttons/button';
import { Card } from '@/components/ui/card';
import { PageHeader } from '@/components/ui/page-header';
import type { JobPage } from '@/lib/types';
import { useHotkey } from '@/lib/use-hotkey';
import { usePagedApi } from '@/lib/use-paged-api';
import { useQueryParam } from '@/lib/use-query-param';
import { JobsTable } from './jobs-table';
import { NewJobDialog } from './new-job-dialog';

/** The jobs table, a server page at a time, and the New job dialog (?new=). */
export function JobsPage() {
  const router = useRouter();
  const [newJob, setNewJob] = useQueryParam('new');
  useHotkey('n', () => setNewJob('1'), newJob === null);
  const { data, error, paging } = usePagedApi<JobPage>('/jobs', 2500);

  return (
    <>
      <PageHeader
        title="Jobs"
        description="Run a model or agent over environments, k times each, and compare verdicts. Updates live."
        actions={
          <Button leadingIcon={RiAddLine} onClick={() => setNewJob('1')}>
            New job
          </Button>
        }
      />
      <Card flush>
        <JobsTable
          jobs={data?.jobs ?? []}
          paging={paging}
          loading={!data && !error}
          error={error}
          onOpen={(job) => router.push(`/jobs/detail/?id=${job.id}`)}
        />
      </Card>
      <NewJobDialog
        open={newJob !== null}
        onClose={() => setNewJob(null)}
        onCreated={(job) => router.push(`/jobs/detail/?id=${job.id}`)}
      />
    </>
  );
}
