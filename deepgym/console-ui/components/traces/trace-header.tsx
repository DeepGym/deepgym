'use client';

import type { ReactNode } from 'react';
import { gateVerdict, reportHref } from '@/components/qa/gate';
import { CopyButton } from '@/components/ui/copy-button';
import { Markdown } from '@/components/ui/markdown';
import { PageHeader } from '@/components/ui/page-header';
import { TextLink } from '@/components/ui/text-link';
import { useApi } from '@/lib/api';
import { usedLogin } from '@/lib/billing';
import { firstLine, formatCost, formatCount, formatDuration, plural } from '@/lib/format';
import { lineWords } from '@/lib/markdown';
import { listedFailures } from '@/lib/trace';
import type { QAReport, QAStatus, Trace, TraceDetail } from '@/lib/types';
import { ProvenancePopover } from './provenance-popover';
import { traceTitle } from './trace-name';
import { TraceOutcome } from './trace-verdict';

/** The trace list, as the first crumb of every trace page. */
export const TRACES_CRUMB = { label: 'Traces', href: '/traces/' };

/** A word or two of the top bar that reads as it does for a reason, given on hover. */
interface Said {
  text: string;
  why?: string;
}

/**
 * What the run cost, only when the trace says it in full: the login its model calls went through,
 * or the bill. A partial sum would read as the whole cost. A trace that says neither leaves the
 * cost out, and the Info tab says so.
 */
function cost(trace: Trace): Said | null {
  const login = usedLogin(trace);
  if (login) return { text: login, why: `This run used a ${login}, which is not billed per token` };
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
      <TraceOutcome detail={detail} />
    </span>,
    `${plural(detail.steps, 'step')}${failed > 0 ? `, ${formatCount(failed)} failed` : ''}`,
    // Without an end event nothing says how long the episode ran: it is still running.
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

/** The task the agent was given: its first line's words, opening to the whole prompt as prose. */
function Task({ task }: { task: string }) {
  return (
    <details className="group text-body-2-regular">
      {/* A plain summary keeps the browser's own disclosure marker. */}
      <summary className="cursor-pointer truncate rounded-md text-body-medium text-text-primary outline-none focus-visible:ring-2 focus-visible:ring-border-focus-ring">
        <span className="text-section-label text-text-tertiary">Task</span>{' '}
        <span className="group-open:hidden">{lineWords(firstLine(task))}</span>
      </summary>
      <div className="mt-1 flex items-start gap-2">
        <Markdown source={task} className="min-w-0 flex-1 text-text-primary" />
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
 * task it was given. Ids and paths stay off the page: they are copied, or read in Info.
 */
export function TraceHeader({ detail, tabs }: TraceHeaderProps) {
  const { trace, environment } = detail;
  const named = traceTitle(detail);
  return (
    <>
      <PageHeader
        breadcrumb={[TRACES_CRUMB, { label: <Headline detail={detail} name={named.environment} /> }]}
        title={named.runner}
        actions={
          // Held to the bar's width on a phone (the window less the panel's padding), so the
          // group wraps onto a second line instead of pushing the page sideways.
          <div className="flex max-w-[calc(100vw-2rem)] flex-wrap items-center justify-end gap-2">
            {environment && <QAGate environment={environment} />}
            <ProvenancePopover provenance={trace.provenance} />
            <CopyButton text={detail.id} label="Copy trace id" />
          </div>
        }
        tabs={tabs}
      />
      {trace.task && (
        <div className="mb-3 flex flex-col gap-1">
          <Task task={trace.task} />
        </div>
      )}
    </>
  );
}
