'use client';

import { useState } from 'react';
import { Button } from '@/components/affect/button-clean';
import { Popover } from '@/components/affect/popover-clean';
import { CopyButton } from '@/components/ui/copy-button';
import type { Provenance } from '@/lib/types';
import { type Fact, FactList } from './fact-list';
import { judgedAgainst } from './provenance-facts';

/** The DeepGym build that ran the episode: its version, then its commit and whether it had local changes. */
function deepgymBuild({ deepgym_version, deepgym_commit, deepgym_dirty }: Provenance): Fact {
  const commit = [deepgym_commit, deepgym_dirty && 'with uncommitted changes'].filter(Boolean).join(', ');
  return {
    label: 'DeepGym',
    value: commit ? `${deepgym_version} (${commit})` : deepgym_version,
    copy: true,
  };
}

/**
 * The hashes a run was judged against, each with Copy, behind one header button, and a last line
 * that copies the whole provenance record as JSON.
 */
export function ProvenancePopover({ provenance }: { provenance: Provenance }) {
  const [open, setOpen] = useState(false);
  return (
    // The popover attaches to its parent, so the trigger and the popover share one element.
    <span className="inline-flex">
      <Button
        size="sm"
        variant="secondary"
        aria-haspopup="dialog"
        aria-expanded={open}
        onClick={() => setOpen((value) => !value)}
      >
        Provenance
      </Button>
      <Popover
        open={open}
        onClose={() => setOpen(false)}
        align="end"
        // Wide enough for a hash on one or two lines, and never wider than a phone.
        width="min(27.5rem, calc(100vw - 1.5rem))"
        title="Provenance"
        description="What this run was judged against. Runs with the same hashes share an environment, task and verifier."
      >
        <div className="mt-3 flex flex-col gap-2">
          <FactList facts={[...judgedAgainst(provenance), deepgymBuild(provenance)]} />
          {/* Words beside the button: the record as the trace holds it, the agent and the start
              time with the hashes. */}
          <div className="flex items-center justify-between gap-2 border-t border-separator-border pt-2 text-caption-1-medium text-text-tertiary">
            The whole record, as JSON
            <CopyButton text={JSON.stringify(provenance, null, 2)} label="Copy provenance JSON" />
          </div>
        </div>
      </Popover>
    </span>
  );
}
