'use client';

import { useRouter } from 'next/navigation';
import { useState } from 'react';
import { Button } from '@/components/affect/button-clean';
import { ConfirmDialog } from '@/components/ui/confirm-dialog';
import { api } from '@/lib/api';
import { agentLabel, buildHref } from './build';
import type { BuildDetail, BuildSummary } from './types';

/** Start the same build again, after asking: it starts a model run on the builder's own sign-in. */
export function RunAgain({ build }: { build: BuildDetail }) {
  const router = useRouter();
  const [open, setOpen] = useState(false);
  const agent = agentLabel(build.agent);
  const start = async () => {
    const path = `/builds/${encodeURIComponent(build.id)}/rerun`;
    const next = await api<BuildSummary>(path, { method: 'POST', body: '{}' });
    router.push(buildHref(next.id));
  };
  return (
    <>
      <Button variant="secondary" size="sm" onClick={() => setOpen(true)}>
        Run again
      </Button>
      <ConfirmDialog
        isOpen={open}
        title="Run this build again?"
        confirmLabel="Start build"
        danger={false}
        onClose={() => setOpen(false)}
        onConfirm={start}
      >
        {agent} writes a new gym from the same source, without a terminal, signed in as you are in the {agent}{' '}
        CLI. This build stays as it is.
      </ConfirmDialog>
    </>
  );
}
