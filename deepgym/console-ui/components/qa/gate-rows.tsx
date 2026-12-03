import { Fragment } from 'react';
import { traceHref } from '@/components/jobs/results-grid';
import { ExplainedName } from '@/components/ui/explained-name';
import { QAStatusBadge } from '@/components/ui/status-badge';
import { TextLink } from '@/components/ui/text-link';
import { formatScore } from '@/lib/format';
import { checkWords, useGlossary } from '@/lib/glossary';
import type { QACheck, QAReport } from '@/lib/types';
import {
  decidingCheck,
  type GateGroup,
  gateGroups,
  SKIPPED,
  shortcutGapReason,
  skippedShortcutChecks,
} from './gate';

/** A link to the trace of a check's control run; nothing when the check came without one. */
export function TraceLink({ check }: { check: QACheck }) {
  if (!check.trace_id) return null;
  return (
    <TextLink href={traceHref(check.trace_id)} aria-label={`Trace of ${check.name}`}>
      Trace
    </TextLink>
  );
}

/**
 * One check under its gate row: its name and the server's own details, whole and wrapped, never
 * cut. A score shows only when the check came with one; it is never read out of the details text.
 */
function CheckLine({ check }: { check: QACheck }) {
  return (
    <div className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5 text-caption-1-regular text-text-secondary">
      {/* The details keep a readable width: facts that would squeeze them go on a line of their own. */}
      <span className="min-w-0 grow basis-48 break-words whitespace-pre-wrap">
        <CheckName name={check.name} className="text-text-primary" /> {check.details}
      </span>
      <span className="ms-auto flex items-baseline gap-x-3 empty:hidden">
        {typeof check.score === 'number' && (
          <span className="tabular-nums">
            <span className="sr-only">Score </span>
            {formatScore(check.score)}
          </span>
        )}
        <TraceLink check={check} />
      </span>
    </div>
  );
}

interface CheckNameProps {
  name: string;
  cut?: boolean;
  className?: string;
  /** Inside a link, where no control may go: the name alone. */
  inLink?: boolean;
}

/** A check's name, in mono as wherever it shows, with what it checks in its tooltip. */
export function CheckName({ name, cut, className, inLink = false }: CheckNameProps) {
  const glossary = useGlossary();
  const words = inLink ? undefined : checkWords(glossary, name);
  return <ExplainedName name={name} words={words} cut={cut} className={className} />;
}

/** The checks that were skipped, by name; inside a link, the names alone (`CheckName`). */
function SkippedChecks({ names, inLink = false }: { names: string[]; inLink?: boolean }) {
  return (
    <>
      {SKIPPED}{' '}
      {names.map((name, index) => (
        <Fragment key={name}>
          {index > 0 && ', '}
          <CheckName name={name} inLink={inLink} />
        </Fragment>
      ))}
    </>
  );
}

/**
 * Why a report reads inconclusive for want of a shortcut check, for a report that does
 * (`shortcutGapReason` is not null): its skipped shortcut checks by name, or that it has none to
 * name. `inLink` as for `SkippedChecks`.
 */
export function ShortcutGap({ report, inLink }: { report: QAReport; inLink?: boolean }) {
  const names = skippedShortcutChecks(report);
  return names.length ? <SkippedChecks names={names} inLink={inLink} /> : shortcutGapReason(report);
}

/**
 * What a row says under its verdict: the check that decided it, then the names of the checks that
 * were skipped. A row where nothing ran lists every skipped check with the server's reason, since
 * why is all there is to say.
 */
function RowDetails({ group }: { group: GateGroup }) {
  const check = decidingCheck(group);
  const skipped = group.checks.filter((item) => item.status === 'skip');
  if (group.ran === 0) return skipped.map((item) => <CheckLine key={item.name} check={item} />);
  return (
    <>
      {check && <CheckLine check={check} />}
      {skipped.length > 0 && (
        <span className="text-caption-1-regular break-words text-text-tertiary">
          <SkippedChecks names={skipped.map((item) => item.name)} />
        </span>
      )}
    </>
  );
}

/** One gate row: what the verifier must do and the worst verdict of the checks behind it. */
function GateRow({ group, details }: { group: GateGroup; details: boolean }) {
  return (
    <li className="flex flex-col gap-1 px-4 py-2">
      <div className="flex items-center justify-between gap-3">
        <span className="min-w-0 text-body-2-medium text-text-primary">
          {group.label}
          {group.expects && <span className="text-body-2-regular text-text-tertiary"> {group.expects}</span>}
        </span>
        <QAStatusBadge status={group.status} />
      </div>
      {details && <RowDetails group={group} />}
    </li>
  );
}

interface GateRowsProps {
  report: QAReport;
  /** False where every check is listed beside the rows, so a row keeps to its verdict. */
  details?: boolean;
}

/** A report as its gate rows: the reference solution, an empty answer and a shortcut answer, then any other checks. */
export function GateRows({ report, details = true }: GateRowsProps) {
  return (
    <ul className="divide-y divide-separator-border border-t border-separator-border">
      {gateGroups(report).map((group) => (
        <GateRow key={group.key} group={group} details={details} />
      ))}
    </ul>
  );
}
