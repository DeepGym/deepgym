'use client';

import { useEffect, useRef } from 'react';
import { Button } from '@/components/affect/button-clean';
import { type TaskRow, TaskRows } from '@/components/primitives/task-rows';
import { Card } from '@/components/ui/card';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { LoadError } from '@/components/ui/not-loaded';
import { RunVerdictBadge } from '@/components/ui/status-badge';
import { useApi } from '@/lib/api';
import { formatScore, plural } from '@/lib/format';
import type { CompareTask, RunPage, RunSummary } from '@/lib/types';
import { runTaskStatus } from '@/lib/verdict';
import { CaseComparison } from './case-comparison';

const HEADING = 'px-4 pt-3 pb-1 text-section-label text-text-tertiary';

const runRow = (run: RunSummary): TaskRow => ({
  key: run.id,
  label: (
    <span className="flex flex-wrap items-baseline gap-x-2">
      {/* A run has no name: the first 8 characters of its id, the whole of it on hover and in the link. */}
      <span title={run.id} className="font-mono">
        {run.id.slice(0, 8)}
      </span>
      <span className="inline-flex items-baseline gap-1 text-caption-1-medium text-text-tertiary">
        {run.environment_sha256 ? (
          // The hash is shortened by the layout only: the whole of it is in the page and on hover.
          <>
            environment{' '}
            <span title={run.environment_sha256} className="max-w-24 truncate font-mono">
              {run.environment_sha256}
            </span>
          </>
        ) : (
          // One string: two pieces of text side by side in a flex row would close up.
          'environment hash not recorded'
        )}
      </span>
    </span>
  ),
  meta: formatScore(run.score),
  status: runTaskStatus(run),
  // The row is a link to the run, whose own page explains the reason.
  badge: <RunVerdictBadge run={run} inLink />,
  href: `/runs/detail/?id=${run.id}`,
});

interface SideRunsProps {
  side: 'A' | 'B';
  group: string;
  runs: RunSummary[] | undefined;
  error: string | undefined;
}

/** One side's runs of the task, each a link to its own page. */
function SideRuns({ side, group, runs, error }: SideRunsProps) {
  return (
    <section className="border-t border-separator-border">
      <h3 className={HEADING}>
        {side} <span className="font-mono">{group}</span>
      </h3>
      {error ? (
        <div className="px-4 pb-3">
          <LoadError what={`the runs of ${side}`} error={error} />
        </div>
      ) : !runs ? (
        <div className="px-4">
          <Loading label={`Loading the runs of ${side}`} />
        </div>
      ) : runs.length === 0 ? (
        <div className="px-4">
          <EmptyState title={`This task did not run in ${side}`} />
        </div>
      ) : (
        <TaskRows rows={runs.map(runRow)} />
      )}
    </section>
  );
}

interface TaskChecksProps {
  task: CompareTask;
  a: string;
  b: string;
  onClose: () => void;
}

/**
 * One task's runs on each side and, when each side ran it once, its cases side by side.
 * Loaded when the task is opened, never for every row. Where the page has room it sits beside the
 * table, stays under the top bar and scrolls inside its card; where it has not, it takes the
 * table's place. The breakpoints are the page's (compare-page.tsx), not the window's.
 */
export function TaskChecks({ task, a, b, onClose }: TaskChecksProps) {
  const query = (group: string) => `/runs?${new URLSearchParams({ group_id: group, environment: task.key })}`;
  const sideA = useApi<RunPage>(query(a));
  const sideB = useApi<RunPage>(query(b));
  const [runsA, runsB] = [sideA.data?.runs, sideB.data?.runs];

  const panel = useRef<HTMLDivElement>(null);
  // The checks can open out of sight of the row that opened them. In braces, so the effect returns
  // nothing: scrollIntoView returns a promise in newer browsers, and React would call it as the cleanup.
  useEffect(() => {
    panel.current?.scrollIntoView({ block: 'nearest' });
  }, []);

  return (
    // The top bar sticks, so the panel stops, and scrolls into view, below it: 44px of bar on a wide
    // screen, two rows of it on a narrow one.
    <div
      ref={panel}
      className="min-w-0 scroll-mt-24 @min-[72rem]:sticky @min-[72rem]:top-15 @min-[72rem]:scroll-mt-15 @min-[72rem]:self-start"
    >
      <Card
        title={<span className="font-mono">{task.key}</span>}
        actions={
          <Button size="sm" variant="secondary" onClick={onClose}>
            Close
          </Button>
        }
        flush
      >
        {/* The card keeps its title and Close in view; a long list of cases scrolls under them. */}
        <div className="scrollbar-thin @min-[72rem]:max-h-[calc(100dvh-9rem)] @min-[72rem]:overflow-y-auto">
          {/* With the page to itself, the two sides stand next to each other. */}
          <div className="@container">
            <div className="grid @min-[48rem]:grid-cols-2 @min-[48rem]:divide-x @min-[48rem]:divide-separator-border">
              <SideRuns side="A" group={a} runs={runsA} error={sideA.error} />
              <SideRuns side="B" group={b} runs={runsB} error={sideB.error} />
            </div>
          </div>
          {runsA && runsB && (
            <section className="border-t border-separator-border">
              <h3 className={HEADING}>Cases, A against B</h3>
              {runsA.length === 1 && runsB.length === 1 ? (
                <CaseComparison a={runsA[0]} b={runsB[0]} changed={task.status === 'changed'} />
              ) : (
                <div className="px-4">
                  <EmptyState title="Cases are compared when each side ran the task once">
                    Here A has {plural(runsA.length, 'run')} and B has {plural(runsB.length, 'run')}; open a
                    run to see its own cases.
                  </EmptyState>
                </div>
              )}
            </section>
          )}
        </div>
      </Card>
    </div>
  );
}
