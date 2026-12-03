'use client';

import { useRouter } from 'next/navigation';
import { useState } from 'react';
import { Card } from '@/components/ui/card';
import { CommandLine } from '@/components/ui/command-line';
import { EmptyState } from '@/components/ui/empty-state';
import { LoadError } from '@/components/ui/not-loaded';
import { PageHeader } from '@/components/ui/page-header';
import { usePagedApi } from '@/lib/use-paged-api';
import { useQueryParam } from '@/lib/use-query-param';
import { buildHref, LIST_REFRESH_MS, START_COMMAND } from './build';
import { BuildStatusFilter } from './build-status-filter';
import { BuildsTable } from './builds-table';
import type { BuildPage } from './types';

/**
 * The builds table, a server page at a time, under a status filter kept in the address (?status=).
 * With no build at all, the page is one line with the command that starts one from a terminal.
 */
export function BuildsPage() {
  const router = useRouter();
  const [status, setStatus] = useQueryParam('status');
  const query = status ? new URLSearchParams({ status }).toString() : '';
  const { data, error, paging } = usePagedApi<BuildPage>('/builds', LIST_REFRESH_MS, query);
  // The counts of the last list that sent any: a newly picked status starts with no list, and the
  // filter must not leave the page while that one loads.
  const [counts, setCounts] = useState(data?.counts);
  if (data?.counts && data.counts !== counts) setCounts(data.counts);
  // No build at all. Under a status an empty list only says that no build has it.
  const none = data?.total === 0 && !status;

  return (
    <>
      {/* No action in the bar: a build starts from a terminal, and a command line is no short button. */}
      <PageHeader
        title="Builds"
        description={
          <>
            Gyms written by Claude Code or Codex with <code className="font-mono">deepgym build</code>, then
            checked by the QA gate. Updates live.
          </>
        }
      />
      {data && <LoadError what="builds" error={error} stale className="mb-3" />}
      {none ? (
        <Card>
          <EmptyState title="No builds yet">
            Start one with <CommandLine text={START_COMMAND} />
          </EmptyState>
        </Card>
      ) : (
        <Card flush>
          <BuildStatusFilter counts={counts} picked={status || null} onPick={setStatus} />
          <BuildsTable
            builds={data?.builds}
            paging={paging}
            error={error}
            onOpen={(build) => router.push(buildHref(build.id))}
          />
        </Card>
      )}
    </>
  );
}
