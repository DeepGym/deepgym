'use client';

import type { ReactNode } from 'react';
import { reportHref, shortcutGapReason, skippedShortcutChecks } from '@/components/qa/gate';
import { SkippedChecks } from '@/components/qa/gate-rows';
import { ENV_HASHES } from '@/components/traces/info-tab';
import { Card } from '@/components/ui/card';
import { CopyButton } from '@/components/ui/copy-button';
import { VerdictBadge } from '@/components/ui/status-badge';
import { TextLink } from '@/components/ui/text-link';
import { useApi } from '@/lib/api';
import { formatScore, plural, timeAgo } from '@/lib/format';
import type { EnvironmentDetail, QAReport, TraceDetail } from '@/lib/types';
import { type Attempt, isControl, solverLabel } from './evidence';
import { GateTicks } from './gate-ticks';
import { envHref } from './link';
import { TaskText } from './task-text';

/** What the grader reads for each kind of environment, in one sentence. */
const GRADER: Record<EnvironmentDetail['kind'], string> = {
  'single-turn':
    'verifier.py runs the submitted solution and returns a score from 0 to 1, a pass flag and, when it reports them, per-case results.',
  'multi-turn':
    'When the agent says done or reaches the step limit, the final verifier checks the state the episode left and returns a score from 0 to 1 and a pass flag.',
  'computer-use':
    'When the agent says done or reaches the step limit, the final verifier reads the state the app saved, not screenshots, and returns a score from 0 to 1 and a pass flag.',
};

const REWARD =
  'The score is the reward. What the policy causes (a wrong answer, a crash, a hang) scores 0; an infrastructure failure gives no verdict, never 0, and stays out of judged scores.';

/** What the sample trace recorded of the environment: its file hashes, then its image's digest. */
const HASHES = [...ENV_HASHES, ['image_digest', 'image digest']] as const;

const quiet = 'text-text-tertiary';

function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="grid gap-x-4 gap-y-0.5 sm:grid-cols-[8rem_minmax(0,1fr)]">
      <dt className="text-caption-1-regular text-text-tertiary sm:pt-0.5">{label}</dt>
      <dd className="min-w-0 break-words text-body-2-regular text-text-primary">{children}</dd>
    </div>
  );
}

/** The sample trace in one line: its verdict, score, who, when, and the link to it. */
function SampleLine({ sample, error }: { sample: Attempt | null | undefined; error: string | undefined }) {
  if (error) return <span className="text-verdict-fail">Could not load traces: {error}</span>;
  if (sample === undefined) return <span className={quiet}>Loading</span>;
  if (sample === null)
    return <span className={quiet}>None yet. Run a job on this environment to record one.</span>;
  return (
    <span className="inline-flex flex-wrap items-center gap-x-2 gap-y-1">
      <VerdictBadge verdict={sample} />
      {sample.score !== null && <span className="tabular-nums">score {formatScore(sample.score)}</span>}
      <span className={quiet}>
        {[
          solverLabel(sample.solver),
          sample.steps !== null && plural(sample.steps, 'step'),
          timeAgo(sample.started_at),
        ]
          .filter(Boolean)
          .join(', ')}
      </span>
      <TextLink href={sample.href}>Open trace</TextLink>
      {/* Only picked when no agent has a trace here yet, and said so. */}
      {isControl(sample) && (
        <span className={quiet}>A QA control run: no agent has a trace of this environment yet.</span>
      )}
    </span>
  );
}

/**
 * The QA gate in one line: its three controls, what was skipped where no shortcut check backs the
 * report, when it was checked, and the link to every check; with no report, the link to the tab
 * that says how to get one.
 */
function GateLine({
  id,
  report,
  error,
}: {
  id: string;
  report: QAReport | null | undefined;
  error: string | undefined;
}) {
  if (error) return <span className="text-verdict-fail">Could not load QA reports: {error}</span>;
  if (report === undefined) return <span className={quiet}>Loading</span>;
  const reason = report && shortcutGapReason(report);
  const skipped = report ? skippedShortcutChecks(report) : [];
  return (
    <span className="inline-flex flex-wrap items-center gap-x-2 gap-y-1">
      <GateTicks report={report ?? undefined} />
      {reason && <span className={quiet}>{skipped.length ? <SkippedChecks names={skipped} /> : reason}</span>}
      {report && <span className={quiet}>checked {timeAgo(report.created_at)}</span>}
      {report ? (
        <TextLink href={reportHref(id)}>Every check</TextLink>
      ) : (
        <TextLink href={`${envHref(id)}&tab=qa`}>How to check it</TextLink>
      )}
    </span>
  );
}

/** The hashes the sample trace recorded, each with Copy. */
function Hashes({ traceId }: { traceId: string }) {
  const { data, error } = useApi<TraceDetail>(`/trace-files/${encodeURIComponent(traceId)}`);
  const env = data?.trace.provenance.env;
  if (error) return <span className="text-verdict-fail">Could not load the sample trace: {error}</span>;
  if (!env) return <span className={quiet}>Loading</span>;
  const shown = HASHES.flatMap(([key, label]) => (env[key] ? [{ label, value: String(env[key]) }] : []));
  if (!shown.length) return <span className={quiet}>The sample trace recorded none.</span>;
  return (
    <dl className="flex flex-col">
      {shown.map(({ label, value }) => (
        <div key={label} className="flex min-w-0 items-center gap-2">
          <dt className="w-24 shrink-0 text-caption-1-regular text-text-tertiary">{label}</dt>
          <dd title={value} className="min-w-0 flex-1 truncate font-mono text-caption-1-regular">
            {value}
          </dd>
          <CopyButton text={value} label={`Copy ${label} hash`} className="shrink-0" />
        </div>
      ))}
    </dl>
  );
}

interface OverviewTabProps {
  env: EnvironmentDetail;
  /** Null without a trace; undefined while loading. */
  sample: Attempt | null | undefined;
  /** Why the traces could not be loaded. */
  error: string | undefined;
  /** Null without a report; undefined while loading or after it failed. */
  report: QAReport | null | undefined;
  /** Why the QA reports could not be loaded. */
  reportError: string | undefined;
}

/** Every fact about the environment once, in one card, then the first task's statement as prose. */
export function OverviewTab({ env, sample, error, report, reportError }: OverviewTabProps) {
  const agent = env.kind !== 'single-turn';
  return (
    <div className="flex flex-col gap-3">
      <Card>
        <dl className="flex flex-col gap-2.5">
          <Fact label="Sample trace">
            <SampleLine sample={sample} error={error} />
          </Fact>
          <Fact label="QA gate">
            <GateLine id={env.id} report={report} error={reportError} />
          </Fact>
          <Fact label="Grader">{GRADER[env.kind]}</Fact>
          <Fact label="Reward">{REWARD}</Fact>
          {agent && (
            <Fact label="Agent">
              <span className="font-mono">{env.allowed_actions.join(', ') || 'no actions declared'}</span>
              <span className={quiet}>, step limit {env.max_steps ?? 'none'}</span>
            </Fact>
          )}
          {sample?.trace_id && (
            <Fact label="Hashes">
              <Hashes traceId={sample.trace_id} />
            </Fact>
          )}
        </dl>
      </Card>
      <Card title={env.variants > 1 ? `Task 1 of ${env.variants}` : 'Task'}>
        <TaskText source={env.task} />
      </Card>
    </div>
  );
}
