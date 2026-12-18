'use client';

import { RiPlayLine } from '@remixicon/react';
import type { ColumnDef } from '@tanstack/react-table';
import { useRouter } from 'next/navigation';
import { useState } from 'react';
import { Button } from '@/components/affect/button-clean';
import { compareHref } from '@/components/compare/compare';
import { Card } from '@/components/ui/card';
import { CopyButton } from '@/components/ui/copy-button';
import { DataTable } from '@/components/ui/data-table';
import { environmentColumn } from '@/components/ui/name-column';
import { LoadError, NotLoaded } from '@/components/ui/not-loaded';
import { Notice, verdictTone } from '@/components/ui/notice';
import { PageHeader } from '@/components/ui/page-header';
import { JudgedScore, RunVerdictBadge } from '@/components/ui/status-badge';
import { TextLink } from '@/components/ui/text-link';
import { api, errorText, useApi } from '@/lib/api';
import { plural, timeAgo } from '@/lib/format';
import type { RunDetail, RunPage, RunSummary } from '@/lib/types';
import { useQueryParam } from '@/lib/use-query-param';
import { countVerdicts, evalHeadline, failuresFirst, isActive, runTaskStatus } from '@/lib/verdict';
import { RunProgress } from './run-progress';
import { RunSource } from './run-source';
import { RunSummary as RunSummaryStrip } from './run-summary';
import { ScoreBreakdown } from './score-breakdown';

/** An eval's runs in their one order, failures first: sorting by a header would only hide it. */
const evalColumns: ColumnDef<RunSummary>[] = [
  { ...environmentColumn<RunSummary>(), enableSorting: false },
  {
    id: 'verdict',
    header: 'Verdict',
    enableSorting: false,
    // The score follows its badge, as on a job's cards: the list is 22rem wide beside the run, and
    // a column for the score would cut the name or the reason. A run nothing judged has no score.
    cell: ({ row }) => (
      <span className="flex items-center gap-2">
        <RunVerdictBadge run={row.original} />
        <JudgedScore run={row.original} />
      </span>
    ),
    // At least 9rem (144px): a "no verdict" badge (77px), 39px for its reason and this cell's insets
    // (28px), which is what the cap leaves this cell in the narrowest list, 18rem wide. A reason is
    // cut with an ellipsis where the list is short of room (`VerdictBadge`), so the list never
    // scrolls sideways. With no column for the score, the rest of a row keeps less here than in
    // other tables, 10.75rem (172px): a name of 110px, the score and its gap (34px) and the insets.
    // The reason has what a score column would take.
    meta: { className: 'min-w-36 [--verdict-rest:10.75rem]' },
  },
];

function GroupRuns({ run }: { run: RunDetail }) {
  const router = useRouter();
  const { data: page, error } = useApi<RunPage>(
    `/runs?group_id=${encodeURIComponent(run.group_id)}`,
    2500,
    ({ runs }) => runs.some(isActive),
  );
  const data = page?.runs;
  // Whether this run is part of an eval is not known, which is not the same as it being alone.
  if (!data && error) return <LoadError what="this run's eval" error={error} />;
  if (!data || data.length < 2) return null;
  const headline = evalHeadline(countVerdicts(data));
  const rows = failuresFirst(data, runTaskStatus);
  return (
    <Card
      title={`Eval ${run.group_id}, ${plural(data.length, 'run')}`}
      actions={<TextLink href={compareHref(run.group_id)}>Compare</TextLink>}
      flush
    >
      <div className="px-4 pb-3">
        <Notice tone={verdictTone(headline.passed)}>{headline.text}</Notice>
      </div>
      {/* The open run keeps the fill and the accent mark of a table's current row, in both themes. */}
      <DataTable
        label="Runs of this eval"
        data={rows}
        columns={evalColumns}
        currentId={run.id}
        onRowAction={(item) => router.push(`/runs/detail/?id=${item.id}`)}
      />
    </Card>
  );
}

interface IdentifierProps {
  name: string;
  value: string;
  /** Names the button that copies the value. Without it there is no button. */
  copyLabel?: string;
}

function Identifier({ name, value, copyLabel }: IdentifierProps) {
  return (
    <>
      <dt className="text-text-tertiary">{name}</dt>
      <dd className="flex items-start gap-1 font-mono break-all text-text-primary">
        {value}
        {copyLabel && (
          // As tall as a line of the value, so the button makes the row no taller.
          <span className="flex h-4 shrink-0 items-center">
            <CopyButton text={value} label={copyLabel} />
          </span>
        )}
      </dd>
    </>
  );
}

/** What the run is found by elsewhere: its id, its eval's, its sandbox's and its environment's hash. */
function Identifiers({ run }: { run: RunDetail }) {
  const hash = run.environment_sha256;
  return (
    <Card title="Identifiers">
      <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1.5 text-caption-1-medium">
        <Identifier name="Run" value={run.id} />
        <Identifier name="Eval" value={run.group_id} copyLabel="Copy eval id" />
        <Identifier name="Sandbox" value={run.result?.sandbox_id ?? '-'} />
        <Identifier
          name="Environment hash"
          value={hash ?? 'not recorded'}
          copyLabel={hash ? 'Copy environment hash' : undefined}
        />
      </dl>
    </Card>
  );
}

/** One run: headline facts, per-case results, solution and verifier output. Polls until it finishes. */
export function RunDetailPage() {
  const router = useRouter();
  const [id] = useQueryParam('id');
  const {
    data: run,
    error,
    notFound,
  } = useApi<RunDetail>(id ? `/runs/${encodeURIComponent(id)}` : null, 1500, isActive);
  const [rerunning, setRerunning] = useState(false);
  // Kept with the run it was for, since the page stays mounted when ?id= changes.
  const [rerunError, setRerunError] = useState<{ id: string; message: string }>();

  // A run the API has since left out (it stopped on an error) reads not found, not a stale page.
  if (!run || notFound) {
    return (
      <NotLoaded
        title="Run"
        list={{ label: 'Runs', href: '/runs/' }}
        id={id}
        error={error}
        notFound={notFound}
      />
    );
  }

  const rerun = async () => {
    setRerunning(true);
    setRerunError(undefined);
    try {
      const body = {
        environments: [run.environment],
        mode: run.mode,
        solution: run.reference ? null : run.solution,
      };
      const [created] = await api<RunSummary[]>('/runs', { method: 'POST', body: JSON.stringify(body) });
      router.push(`/runs/detail/?id=${created.id}`);
    } catch (caught) {
      setRerunError({ id: run.id, message: errorText(caught) });
    } finally {
      setRerunning(false);
    }
  };

  return (
    <>
      <PageHeader
        breadcrumb={[
          { label: 'Runs', href: '/runs/' },
          { label: <span className="font-mono">{run.id}</span> },
        ]}
        title={run.environment}
        description={`${run.reference ? 'Reference' : 'Custom'} solution, started ${timeAgo(run.created_at)}`}
        actions={
          <>
            <Button
              variant="secondary"
              size="sm"
              onClick={() => router.push(`/environments/?env=${encodeURIComponent(run.environment)}`)}
            >
              Environment
            </Button>
            <Button size="sm" icon={<RiPlayLine />} disabled={rerunning || isActive(run)} onClick={rerun}>
              Run again
            </Button>
          </>
        }
      />
      <div className="flex flex-col gap-3">
        <LoadError what="this run" error={error} stale />
        {rerunError?.id === run.id && <Notice tone="error">Could not run again: {rerunError.message}</Notice>}
        <RunSummaryStrip run={run} />
        {isActive(run) && <RunProgress run={run} />}
        {run.error && (
          <Card title="Error">
            {/* Not in the fail color: a run that stopped on an error was not judged, so it did not fail. */}
            <pre className="scrollbar-thin max-h-80 overflow-auto rounded-md bg-background-secondary-default px-3 py-2 font-mono text-body-2-regular break-words whitespace-pre-wrap text-text-primary">
              {run.error}
            </pre>
          </Card>
        )}
        <div className="grid grid-cols-1 items-start gap-3 xl:grid-cols-[minmax(0,1fr)_22rem]">
          <div className="flex min-w-0 flex-col gap-3">
            {run.result && <ScoreBreakdown result={run.result} />}
            <RunSource run={run} />
          </div>
          <div className="flex min-w-0 flex-col gap-3">
            <GroupRuns run={run} />
            <Identifiers run={run} />
          </div>
        </div>
      </div>
    </>
  );
}
