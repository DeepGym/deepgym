import type { ReactNode } from 'react';
import { traceHref } from '@/components/jobs/results-grid';
import { Card } from '@/components/ui/card';
import { CommandLine } from '@/components/ui/command-line';
import { CopyButton } from '@/components/ui/copy-button';
import { TextLink } from '@/components/ui/text-link';
import { formatDuration } from '@/lib/format';
import { agentLabel, buildDuration, isBuilding } from './build';
import { TimeAgo } from './time-ago';
import type { BuildDetail } from './types';

/** One fact of the build, a row of the details grid: its label, then its value. */
function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <>
      <dt className="text-text-tertiary">{label}</dt>
      <dd className="min-w-0 text-text-primary">{children}</dd>
    </>
  );
}

/** A value to copy whole (an id, a path): in mono, with the button that copies it beside it. */
function Copyable({ value, label }: { value: string; label: string }) {
  return (
    <span className="flex items-center gap-1">
      <span className="min-w-0 font-mono break-all">{value}</span>
      {/* The button is taller than a line of text: the margin keeps its row as tall as the others. */}
      <span className="-my-1 inline-flex">
        <CopyButton text={value} label={label} />
      </span>
    </span>
  );
}

/** What was built from what, when, and what it left: the command, the workspace, the gym and the session's own trace. */
export function BuildFacts({ build }: { build: BuildDetail }) {
  const traceId = build.session?.trace_id;
  const building = isBuilding(build);
  // A build that ended without a finish time has no duration to show: the page never makes one up.
  const duration = building ? Date.now() - Date.parse(build.started_at) : buildDuration(build);
  const recorded = build.session ? true : build.headless;
  return (
    <Card title="Build details">
      {/* The grid the other detail pages list their facts in; each label sits on its value's first line. */}
      <dl className="grid grid-cols-[auto_minmax(0,1fr)] items-baseline gap-x-4 gap-y-1.5 text-caption-1-medium">
        <Fact label="Build">
          <Copyable value={build.id} label="Copy build id" />
        </Fact>
        <Fact label="Source">
          <Copyable value={build.source} label="Copy source" />
        </Fact>
        <Fact label="Agent">{agentLabel(build.agent)}</Fact>
        <Fact label="Started">
          <TimeAgo at={build.started_at} />
        </Fact>
        <Fact label={building ? 'Running for' : 'Took'}>
          {duration === null ? (
            <span className="text-text-secondary">Not recorded</span>
          ) : (
            formatDuration(duration)
          )}
        </Fact>
        <Fact label="Command">
          <CommandLine text={build.command} />
        </Fact>
        {typeof build.exit_code === 'number' && (
          <Fact label="Exit code">
            <span className="font-mono tabular-nums">{build.exit_code}</span>
          </Fact>
        )}
        <Fact label="Workspace">
          <Copyable value={build.workspace} label="Copy workspace path" />
        </Fact>
        {/* The copy the gate checked, not the folder in the workspace: that copy is the one to approve. */}
        {build.gym_path && (
          <Fact label="Gym folder">
            <Copyable value={build.gym_path} label="Copy gym folder path" />
          </Fact>
        )}
        <Fact label="Session">
          {traceId ? (
            <TextLink href={traceHref(traceId)}>Open session trace</TextLink>
          ) : (
            <span className="text-text-secondary">
              {recorded ? `Recorded, no trace saved${building ? ' yet' : ''}` : 'Not recorded'}
            </span>
          )}
        </Fact>
      </dl>
    </Card>
  );
}
