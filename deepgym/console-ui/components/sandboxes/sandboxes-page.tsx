'use client';

import { RiRefreshLine } from '@remixicon/react';
import { useState } from 'react';
import { Chip } from '@/components/base/badges/chip';
import { Button } from '@/components/base/buttons/button';
import { Card } from '@/components/ui/card';
import { Loading } from '@/components/ui/loading';
import { Notice } from '@/components/ui/notice';
import { PageHeader } from '@/components/ui/page-header';
import { api, useApi } from '@/lib/api';
import type { ProviderSandboxes, RunningSandbox } from '@/lib/types';
import { KillDialog } from './kill-dialog';
import { SandboxTable } from './sandbox-table';

export interface KillTarget {
  provider: ProviderSandboxes['provider'];
  sandbox: RunningSandbox;
}

const PROVIDER_NAMES: Record<ProviderSandboxes['provider'], string> = {
  apple: 'Apple container',
  docker: 'Docker',
};

/** A provider whose CLI could not list containers: a calm note, with the CLI's own error on request. */
function NotRunning({ name, error }: { name: string; error: string | null }) {
  return (
    <div className="flex flex-col gap-2 px-4 pb-4">
      <p className="text-body-2-regular text-text-secondary">
        {name} isn&apos;t running on this machine, or isn&apos;t installed, so there are no sandboxes to list.
        Start it to see DeepGym&apos;s containers here.
      </p>
      {error && (
        <details>
          <summary className="w-fit cursor-pointer rounded-lg text-caption-1-medium text-text-tertiary outline-none hover:text-text-secondary focus-visible:ring-2 focus-visible:ring-border-focus-ring">
            Show the {name} error
          </summary>
          <pre className="scrollbar-thin mt-2 max-h-60 overflow-auto rounded-xl bg-background-secondary-default px-3 py-2 font-mono text-caption-1-medium break-words whitespace-pre-wrap text-text-tertiary">
            {error}
          </pre>
        </details>
      )}
    </div>
  );
}

/** Live DeepGym sandboxes per local container CLI, refreshed every few seconds, with kill. */
export function SandboxesPage() {
  const { data, error, reload, loading } = useApi<ProviderSandboxes[]>('/sandboxes', 5000);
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
            leadingIcon={RiRefreshLine}
            disabled={loading}
            onClick={() => void reload()}
          >
            Refresh
          </Button>
        }
      />
      {error && (
        <Notice tone="error" className="mb-4">
          Could not list sandboxes: {error}
        </Notice>
      )}
      <div className="flex flex-col gap-4">
        {!data && !error && (
          <Card>
            <Loading label="Checking Docker and Apple container" />
          </Card>
        )}
        {(data ?? []).map((group) => (
          <Card
            key={group.provider}
            flush
            title={PROVIDER_NAMES[group.provider]}
            actions={
              group.available ? (
                <Chip variant="caption" color="lime">
                  {group.sandboxes.length} live
                </Chip>
              ) : (
                <Chip variant="caption" color="neutral">
                  not running
                </Chip>
              )
            }
          >
            {group.available ? (
              <SandboxTable
                sandboxes={group.sandboxes}
                onKill={(sandbox) => setTarget({ provider: group.provider, sandbox })}
              />
            ) : (
              <NotRunning name={PROVIDER_NAMES[group.provider]} error={group.error} />
            )}
          </Card>
        ))}
        <Notice tone="neutral">
          Cloud sandboxes (Daytona, Modal, E2B) are not listed here. Use each provider&apos;s dashboard;
          DeepGym deletes them when a run or session ends.
        </Notice>
      </div>
      <KillDialog target={target} onClose={() => setTarget(null)} onConfirm={kill} />
    </>
  );
}
