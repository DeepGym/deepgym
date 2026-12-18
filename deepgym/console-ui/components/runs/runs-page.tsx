'use client';

import { useRouter } from 'next/navigation';
import type { ReactNode } from 'react';
import { Button } from '@/components/affect/button-clean';
import { compareHref } from '@/components/compare/compare';
import { traceHref } from '@/components/jobs/results-grid';
import { LeftOutNotice } from '@/components/traces/trace-list';
import { Card } from '@/components/ui/card';
import { CountFilter } from '@/components/ui/count-filter';
import { EmptyState } from '@/components/ui/empty-state';
import { FilterChip } from '@/components/ui/filter-chip';
import { FilterSelect } from '@/components/ui/filter-select';
import { LoadError } from '@/components/ui/not-loaded';
import { PageHeader } from '@/components/ui/page-header';
import { type AttemptPage, type AttemptRow, RUN_PROVIDERS, type Solver } from '@/lib/types';
import { useHotkey } from '@/lib/use-hotkey';
import { usePagedApi } from '@/lib/use-paged-api';
import { usePhone } from '@/lib/use-phone';
import { oneOf, useQueryLists, useQueryParam } from '@/lib/use-query-param';
import { NewRunDialog } from './new-run-dialog';
import { RunsTable } from './runs-table';

/** The lists the chips pick: the solver kinds each holds, and what it says before it has any. */
const LISTS = {
  model: {
    label: 'Model runs',
    kinds: ['model'],
    none: <EmptyState title="No model runs yet">Run a job, or record an episode with dg.trace.</EmptyState>,
  },
  solutions: {
    label: 'Solutions',
    kinds: ['reference', 'pasted'],
    none: (
      <EmptyState title="No solution runs yet">
        Start one with New run (press N), or run a reference from an environment.
      </EmptyState>
    ),
  },
  all: {
    label: 'All',
    kinds: ['model', 'reference', 'pasted'],
    none: (
      <EmptyState title="No runs yet">Run a job, or start a solution run with New run (press N).</EmptyState>
    ),
  },
} satisfies Record<string, { label: string; kinds: Solver['kind'][]; none: ReactNode }>;

type List = keyof typeof LISTS;
const LIST_NAMES = Object.keys(LISTS) as List[];

/**
 * The statuses a listed run can have, in words. The API leaves out a run that stopped on an error
 * and a trace that never ended: nothing judged them.
 */
const STATUS_WORDS = {
  queued: 'Queued',
  running: 'Running',
  completed: 'Completed',
} satisfies Partial<Record<AttemptRow['status'], string>>;

const PROVIDERS: string[] = [...RUN_PROVIDERS];

const NO_MATCH = <EmptyState title="No runs match">Clear a filter above to see more.</EmptyState>;

/** A model's run opens as its trace, a solution's as its run. */
const runHref = (run: AttemptRow) =>
  run.trace_id === null ? `/runs/detail/?id=${run.run_id}` : traceHref(run.trace_id);

/**
 * Every run as one list, a server page at a time: models' runs (their traces), and the reference
 * and pasted solutions scored directly. Chips with counts pick which (?kind=); it opens on model
 * runs, or on solutions when the address names an eval group, which only solutions belong to.
 * Status and provider selects narrow it (?status=, ?provider=), environment and eval-group
 * filters come from links, and New run opens its dialog (?new=).
 */
export function RunsPage() {
  const router = useRouter();
  const [kind, setKind] = useQueryParam('kind');
  const [status, setStatus] = useQueryParam('status');
  const [provider, setProvider] = useQueryParam('provider');
  const [environment, setEnvironment] = useQueryParam('environment');
  const [group] = useQueryParam('group');
  // Two setters in a row would each write over the other's change, so the group and the list go in one.
  const [, setGroupAndKind] = useQueryLists(['group', 'kind']);
  const [newRun, setNewRun] = useQueryParam('new');
  useHotkey('n', () => setNewRun('1'), newRun === null);

  const opensOn: List = group ? 'solutions' : 'model';
  const list = kind === null ? opensOn : oneOf(LIST_NAMES, kind);
  const filters = new URLSearchParams();
  if (list !== 'all') for (const each of LISTS[list].kinds) filters.append('kind', each);
  if (status) filters.set('status', status);
  if (provider) filters.set('provider', provider);
  if (environment) filters.set('environment', environment);
  if (group) filters.set('group_id', group);
  // The list reads every stored trace on each request, so it polls as the Traces page does.
  const { data, error, paging } = usePagedApi<AttemptPage>('/attempts', 5000, filters.toString());
  const counts = data?.counts;

  // A phone's top bar has room for the one button, so there the way to a comparison leads the page.
  const phone = usePhone();
  // The eval being filtered on becomes the baseline.
  const compare = (
    <Button variant="secondary" size="sm" onClick={() => router.push(compareHref(group))}>
      {group ? 'Compare this eval' : 'Compare evals'}
    </Button>
  );

  return (
    <>
      <PageHeader
        title="Runs"
        description="Every run, newest first: a model's episode, or a reference or pasted solution scored directly. Updates live."
        actions={
          <>
            {!phone && compare}
            <Button size="sm" onClick={() => setNewRun('1')}>
              New run
            </Button>
          </>
        }
      />
      <div className="flex flex-col gap-3">
        {phone && <div>{compare}</div>}
        {/* A refresh that fails keeps the last rows shown under the reason. */}
        {data && <LoadError what="the runs" error={error} stale />}
        <LeftOutNotice page={data} />
        <Card flush>
          <div className="flex flex-wrap items-center gap-2 p-3">
            {/* Each count is the rows its chip lists under the other filters; none before they arrive. */}
            <CountFilter
              label="Who ran"
              options={LIST_NAMES.map((value) => ({
                value,
                label: LISTS[value].label,
                count: counts && LISTS[value].kinds.reduce((sum, each) => sum + counts[each], 0),
              }))}
              value={list}
              onChange={(next) => setKind(next === opensOn ? null : next)}
            />
            <FilterSelect
              label="statuses"
              value={status}
              options={Object.keys(STATUS_WORDS)}
              format={(option) => STATUS_WORDS[option as keyof typeof STATUS_WORDS]}
              onChange={setStatus}
            />
            {/* A provider from a link that the list of providers lacks is still the one shown. */}
            <FilterSelect
              label="providers"
              value={provider}
              options={provider && !PROVIDERS.includes(provider) ? [...PROVIDERS, provider] : PROVIDERS}
              onChange={setProvider}
            />
            {environment && <FilterChip label={environment} onClear={() => setEnvironment(null)} />}
            {/* Without the group the page would open on model runs: the list shown stays. */}
            {group && (
              <FilterChip
                label={`eval ${group}`}
                onClear={() => setGroupAndKind({ group: [], kind: list === 'model' ? [] : [list] })}
              />
            )}
          </div>
          <RunsTable
            runs={data?.attempts}
            paging={paging}
            none={status || provider || environment || group ? NO_MATCH : LISTS[list].none}
            error={error}
            onOpen={(run) => router.push(runHref(run))}
          />
        </Card>
      </div>
      <NewRunDialog
        open={newRun !== null}
        initialEnv={newRun && newRun !== '1' ? newRun : null}
        onClose={() => setNewRun(null)}
        onCreated={(created) =>
          created.length === 1
            ? router.push(`/runs/detail/?id=${created[0].id}`)
            : router.replace(`/runs/?group=${created[0].group_id}`)
        }
      />
    </>
  );
}
