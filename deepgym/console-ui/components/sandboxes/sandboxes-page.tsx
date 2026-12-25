'use client';

import { useRouter } from 'next/navigation';
import { useCallback, useEffect, useState } from 'react';
import { Badge } from '@/components/affect/badge-clean';
import { Button } from '@/components/affect/button-clean';
import { solutionRunsHref } from '@/components/runs/href';
import { Card } from '@/components/ui/card';
import { EmptyState } from '@/components/ui/empty-state';
import { type HealthRow, HealthTable } from '@/components/ui/health-table';
import { Loading } from '@/components/ui/loading';
import { Notice } from '@/components/ui/notice';
import { PageHeader } from '@/components/ui/page-header';
import { api, errorText, useApi } from '@/lib/api';
import {
  type ProviderSandboxes,
  RUN_PROVIDERS,
  type RunningSandbox,
  type RunPage,
  type RunStats,
} from '@/lib/types';
import { KillDialog } from './kill-dialog';
import { LatestRuns, LISTED_RUNS } from './latest-runs';
import { SandboxTable } from './sandbox-table';

export interface KillTarget {
  provider: ProviderSandboxes['provider'];
  sandbox: RunningSandbox;
}

/**
 * The totals of every solution run ever started, by the provider it ran on, most used first: a
 * provider with no run is left out. A model's run is a trace, which the stats route does not count.
 * The stats route answers for one provider at a time, so each is asked.
 */
function useProviderRuns() {
  const [usage, setUsage] = useState<{ rows?: HealthRow[]; error?: string }>({});
  const reload = useCallback(async () => {
    try {
      const stats = await Promise.all(
        RUN_PROVIDERS.map((provider) => api<RunStats>(`/runs/stats?provider=${provider}`)),
      );
      const rows = stats
        .map(({ current }, index) => ({ ...current, id: RUN_PROVIDERS[index] }))
        .filter((row) => row.runs > 0)
        .toSorted((a, b) => b.runs - a.runs);
      setUsage({ rows });
    } catch (caught) {
      setUsage({ error: errorText(caught) });
    }
  }, []);
  useEffect(() => void reload(), [reload]);
  return { ...usage, reload };
}

const PROVIDER_NAMES: Record<ProviderSandboxes['provider'], string> = {
  apple: 'Apple container',
  docker: 'Docker',
};

/** A provider whose CLI could not list containers: a calm note, with the CLI's own error on request. */
function NotRunning({ name, error }: { name: string; error: string | null }) {
  return (
    <div className="flex flex-col gap-2">
      <p className="text-body-2-regular text-text-secondary">
        {name} isn&apos;t running on this machine, or isn&apos;t installed, so there are no sandboxes to list.
        Start it to see DeepGym&apos;s containers here.
      </p>
      {error && (
        <details>
          <summary className="w-fit cursor-pointer rounded-md text-caption-1-medium text-text-tertiary outline-none hover:text-text-secondary focus-visible:ring-2 focus-visible:ring-border-focus-ring">
            Show the {name} error
          </summary>
          <pre className="scrollbar-thin mt-2 max-h-60 overflow-auto rounded-md bg-background-secondary-default px-3 py-2 font-mono text-caption-1-medium break-words whitespace-pre-wrap text-text-tertiary">
            {error}
          </pre>
        </details>
      )}
    </div>
  );
}

/**
 * Live DeepGym sandboxes per local container CLI, refreshed every few seconds, with kill; then
 * where the runs so far went, by provider, and the newest of them. A sandbox lives for one run,
 * so the first list is often empty: the rest says which providers are in use, how their runs go
 * and where the last ones ran. Those two load once, and again on Refresh.
 */
export function SandboxesPage() {
  const router = useRouter();
  const { data, error, reload, loading } = useApi<ProviderSandboxes[]>('/sandboxes', 5000);
  const usage = useProviderRuns();
  const latest = useApi<RunPage>(`/runs?limit=${LISTED_RUNS}`);
  const [target, setTarget] = useState<KillTarget | null>(null);

  const kill = async ({ provider, sandbox }: KillTarget) => {
    await api(`/sandboxes/${provider}/${sandbox.id}`, { method: 'DELETE' });
    await reload();
  };

  return (
    <>
      <PageHeader
        title="Sandboxes"
        description="Containers DeepGym started on this machine (named deepgym-*)."
        actions={
          <Button
            variant="secondary"
            size="sm"
            disabled={loading}
            onClick={() => {
              void reload();
              void usage.reload();
              void latest.reload();
            }}
          >
            Refresh
          </Button>
        }
      />
      {error && (
        <Notice tone="error" className="mb-3">
          Could not list sandboxes: {error}
        </Notice>
      )}
      <div className="flex flex-col gap-3">
        {!data && !error && (
          <Card>
            <Loading label="Checking Docker and Apple container" />
          </Card>
        )}
        {(data ?? []).map((group) => (
          <Card
            key={group.provider}
            flush={group.sandboxes.length > 0}
            title={PROVIDER_NAMES[group.provider]}
            actions={
              group.available ? (
                <Badge tone={group.sandboxes.length ? 'info' : 'neutral'}>
                  {group.sandboxes.length} live
                </Badge>
              ) : (
                <Badge>not running</Badge>
              )
            }
          >
            {!group.available ? (
              <NotRunning name={PROVIDER_NAMES[group.provider]} error={group.error} />
            ) : group.sandboxes.length ? (
              <SandboxTable
                sandboxes={group.sandboxes}
                onKill={(sandbox) => setTarget({ provider: group.provider, sandbox })}
              />
            ) : (
              <EmptyState title="No DeepGym sandboxes running" />
            )}
          </Card>
        ))}
        <p className="px-4 text-caption-1-regular text-text-tertiary">
          Cloud sandboxes (Daytona, Modal, E2B) are not listed here. Use each provider&apos;s dashboard;
          DeepGym deletes them when a run or session ends.
        </p>
        <HealthTable
          title="Runs by provider"
          subject="Provider"
          rows={usage.rows}
          error={usage.error}
          empty={{
            title: 'No solution runs yet',
            hint: 'Model runs are not counted here: the Runs page lists them with their provider.',
          }}
          onOpen={(provider) => router.push(solutionRunsHref({ provider }))}
        />
        <LatestRuns page={latest.data} error={latest.error} />
      </div>
      <KillDialog target={target} onClose={() => setTarget(null)} onConfirm={kill} />
    </>
  );
}
