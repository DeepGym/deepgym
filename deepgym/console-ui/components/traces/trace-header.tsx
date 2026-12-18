'use client';

import type { ReactNode } from 'react';
import { gateVerdict, reportHref } from '@/components/qa/gate';
import { CopyButton } from '@/components/ui/copy-button';
import { ErrorTypeName } from '@/components/ui/explained-name';
import { PageHeader } from '@/components/ui/page-header';
import { JudgedScore, TraceStatusBadge, VerdictBadge } from '@/components/ui/status-badge';
import { TextLink } from '@/components/ui/text-link';
import { hiddenOnPage } from '@/lib/account';
import { useApi } from '@/lib/api';
import { billedPlan } from '@/lib/billing';
import { formatCost, formatCount, formatDuration, plural } from '@/lib/format';
import { listedFailures, noVerdictReason } from '@/lib/trace';
import type { QAReport, QAStatus, Trace, TraceDetail } from '@/lib/types';
import { ProvenancePopover } from './provenance-popover';
import { traceTitle } from './trace-name';

/** The trace list, as the first crumb of every trace page. */
export const TRACES_CRUMB = { label: 'Traces', href: '/traces/' };

/** A word or two of the top bar that reads as it does for a reason, given on hover. */
interface Said {
  text: string;
  why?: string;
}

/**
 * What the run cost, only when the trace says it in full: the plan its model calls were billed to,
 * or the bill. A partial sum would read as the whole cost. A trace that says neither leaves the
 * cost out, and the Info tab says so.
 */
function cost(trace: Trace): Said | null {
  const plan = billedPlan(trace);
  if (plan) return { text: plan, why: `Billed to the ${plan}, not per token` };
  if (!trace.usage_complete) {
    return {
      text: 'cost incomplete',
      why: 'Some model calls reported no usage, so part of the bill is unknown',
    };
  }
  return trace.cost_usd === null ? null : { text: formatCost(trace.cost_usd) };
}

interface HeadlineProps {
  detail: TraceDetail;
  /** What the environment is called (`traceTitle`). */
  name: string;
}

/**
 * The trace in one line, after the name of what ran it: where it ran, the verdict (never a 0 or a
 * fail when nothing judged the run), its steps and how many failed, how long it took and what it
 * cost. A fact the trace does not have is left out, never shown as a zero. On a narrow bar the
 * line wraps, and no line starts with a separator: each one stays with the fact before it, and
 * the first fact follows the name after the bar's gap.
 */
function Headline({ detail, name }: HeadlineProps) {
  const { trace, environment } = detail;
  const failed = listedFailures(detail).length;
  const bill = cost(trace);
  const facts: ReactNode[] = [
    environment ? (
      <TextLink key="environment" href={`/traces/?environment=${encodeURIComponent(environment)}`}>
        {name}
      </TextLink>
    ) : (
      name
    ),
    <span key="verdict" className="flex min-w-0 items-center gap-1.5">
      <VerdictBadge verdict={detail} />
      <JudgedScore run={detail} className="text-body-2-medium" />
    </span>,
    `${plural(detail.steps, 'step')}${failed > 0 ? `, ${formatCount(failed)} failed` : ''}`,
    // Without an end event nothing says how long the episode ran; the line under the task says why.
    detail.duration_ms !== null && formatDuration(detail.duration_ms),
    bill && <span title={bill.why}>{bill.text}</span>,
  ].filter(Boolean);
  return (
    <span className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 text-body-2-regular text-text-secondary">
      {facts.map((fact, at) => (
        // The facts keep one order, so a fact's place is its key.
        <span key={at} className="flex min-w-0 items-center gap-x-2">
          {fact}
          {at < facts.length - 1 && <span aria-hidden>·</span>}
        </span>
      ))}
    </span>
  );
}

/** The QA gate verdicts a run's page names: the two that say whether its grade can be trusted. */
const SETTLED: Partial<Record<QAStatus, Said>> = {
  pass: { text: 'QA passed', why: 'Its environment passed the QA gate' },
  fail: { text: 'QA failed', why: "Its environment failed the QA gate, so this grade can't be trusted" },
};

/**
 * The newest QA gate verdict of the trace's environment, linked to its report, when it is passed or
 * failed: the verdict the gate stands behind (`gateVerdict`), so a stored pass that no shortcut
 * check backs says nothing. A gate not run, one that could not decide and a report that did not load
 * are the QA page's to show: here they would read as a check skipped or broken. In words: the
 * trace's own verdict is the one colored badge of the row.
 */
function QAGate({ environment }: { environment: string }) {
  const { data } = useApi<QAReport[]>(`/qa?environment=${encodeURIComponent(environment)}`);
  const settled = data?.[0] && SETTLED[gateVerdict(data[0])];
  return settled ? (
    <TextLink href={reportHref(environment)} title={settled.why} className="text-caption-1-medium">
      {settled.text}
    </TextLink>
  ) : null;
}

/** The task the agent was given: its first line, opening to the whole prompt. */
function Task({ task }: { task: string }) {
  return (
    <details className="group text-body-2-regular">
      {/* A plain summary keeps the browser's own disclosure marker. */}
      <summary className="cursor-pointer truncate rounded-md text-body-medium text-text-primary outline-none focus-visible:ring-2 focus-visible:ring-border-focus-ring">
        <span className="text-section-label text-text-tertiary">Task</span>{' '}
        <span className="group-open:hidden">{task}</span>
      </summary>
      <div className="mt-1 flex items-start gap-2">
        <p className="min-w-0 flex-1 whitespace-pre-wrap break-words text-text-primary">{task}</p>
        <CopyButton text={task} label="Copy task" />
      </div>
    </details>
  );
}

interface TraceHeaderProps {
  detail: TraceDetail;
  /** The page's tab row. */
  tabs: ReactNode;
}

/**
 * The top of a trace page: the bar that says the run in one line (`Headline`), with the QA gate
 * verdict of its environment when it passed or failed, its provenance and its id to copy, then the
 * task it was given and, when nothing judged the run, why. Ids and paths stay off the page: they
 * are copied, or read in Info.
 */
export function TraceHeader({ detail, tabs }: TraceHeaderProps) {
  const { trace, environment } = detail;
  const named = traceTitle(detail);
  // An unjudged result's score and passed are placeholders; only its account of what failed is read.
  const output = trace.result?.output;
  // Hidden before the reason is cut, so no half of a home folder or a login name shows.
  const noVerdict = noVerdictReason(detail, output && hiddenOnPage(output));
  return (
    <>
      <PageHeader
        breadcrumb={[TRACES_CRUMB, { label: <Headline detail={detail} name={named.environment} /> }]}
        title={named.runner}
        actions={
          // Held to the bar's width on a phone (the window less the panel's padding), so the
          // group wraps onto a second line instead of pushing the page sideways.
          <div className="flex max-w-[calc(100vw-2rem)] flex-wrap items-center justify-end gap-2">
            {detail.status === 'incomplete' && <TraceStatusBadge status={detail.status} />}
            {environment && <QAGate environment={environment} />}
            <ProvenancePopover provenance={trace.provenance} />
            <CopyButton text={detail.id} label="Copy trace id" />
          </div>
        }
        tabs={tabs}
      />
      {(trace.task || noVerdict) && (
        <div className="mb-3 flex flex-col gap-1">
          {trace.task && <Task task={trace.task} />}
          {noVerdict && (
            // What a program printed can hold a path or a hash longer than the page: it breaks inside it.
            <p className="break-words text-body-2-regular text-text-secondary">
              <span className="text-section-label text-text-tertiary">No verdict</span>{' '}
              {detail.status === 'complete' && detail.error_type && (
                <>
                  <ErrorTypeName errorType={detail.error_type} hasVerdict={detail.has_verdict} />:{' '}
                </>
              )}
              {noVerdict}
            </p>
          )}
        </div>
      )}
    </>
  );
}
