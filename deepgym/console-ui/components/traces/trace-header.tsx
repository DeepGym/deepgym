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
import { formatCost, formatCount, formatDuration, plural } from '@/lib/format';
import { listedFailures, noVerdictReason } from '@/lib/trace';
import type { QAReport, Trace, TraceDetail } from '@/lib/types';
import { ProvenancePopover } from './provenance-popover';
import { traceTitle } from './trace-name';

/** The trace list, as the first crumb of every trace page. */
export const TRACES_CRUMB = { label: 'Traces', href: '/traces/' };

/** A word or two of the headline that reads as it does for a reason, given on hover. */
interface Said {
  text: string;
  why?: string;
}

/**
 * The bill, only when all of it is known: a partial sum would read as the whole cost. A trace
 * with no usage knows of nothing that was billed, and says nothing.
 */
function cost({ usage, usage_complete, cost_usd }: Trace): Said | null {
  if (!usage_complete) {
    return {
      text: 'cost incomplete',
      why: 'Some model calls reported no usage, so part of the bill is unknown',
    };
  }
  if (cost_usd !== null) return { text: formatCost(cost_usd) };
  return usage === null
    ? null
    : { text: 'cost not recorded', why: 'No token prices were supplied for this run' };
}

interface HeadlineProps {
  detail: TraceDetail;
  /** What the environment is called (`traceTitle`). */
  name: string;
}

/**
 * The trace in one line, after the name of what ran it: where it ran, the verdict (never a 0 or a
 * fail when nothing judged the run), its steps and how many failed, how long it took and what it
 * cost. A fact the trace does not have is left out, never shown as a zero.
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
          <span aria-hidden>·</span>
          {fact}
        </span>
      ))}
    </span>
  );
}

/**
 * The newest QA gate verdict of the trace's environment, linked to its report: the verdict the gate
 * stands behind (`gateVerdict`), so a stored pass that no shortcut check backs reads inconclusive.
 * In words: the trace's own verdict is the one colored badge of the row.
 */
function QAGate({ environment }: { environment: string }) {
  const { data, error } = useApi<QAReport[]>(`/qa?environment=${encodeURIComponent(environment)}`);
  if (!data) {
    // Words alone, with the error on hover: a note takes no icon.
    return error ? (
      <span title={error} className="text-caption-1-medium text-text-tertiary">
        QA gate unavailable
      </span>
    ) : null;
  }
  return (
    <TextLink href={reportHref(environment)} className="text-caption-1-medium">
      QA gate {data[0] ? gateVerdict(data[0]) : 'not run'}
    </TextLink>
  );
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
 * of its environment, its provenance and its id to copy, then the task it was given and, when
 * nothing judged the run, why. Ids and paths stay off the page: they are copied, or read in Info.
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
