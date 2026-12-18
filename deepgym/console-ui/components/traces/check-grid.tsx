'use client';

import { type ReactNode, useId, useState } from 'react';
import { Badge } from '@/components/affect/badge-clean';
import { PassBadge } from '@/components/ui/status-badge';
import { formatDuration, formatScore } from '@/lib/format';
import { reportedMs } from '@/lib/timing';
import type { CaseResult } from '@/lib/types';
import { caseReason } from '@/lib/verdict';
import { cx } from '@/utils/cx';
import { ExpandableText } from './expandable-text';
import { INSET } from './styles';

interface Check {
  item: CaseResult;
  /** Its place in the verifier's own order, which names a check that has no id. */
  place: number;
  name: string;
}

/** Every check, failures first, each kind in the verifier's order. */
const checksOf = (cases: CaseResult[]): Check[] =>
  cases
    .map((item, place) => ({ item, place, name: item.id || `check ${place + 1}` }))
    .toSorted((a, b) => Number(a.item.passed) - Number(b.item.passed));

/** A check's verdict: pass or fail, or not scored when it did not pass in a run at full marks. */
function CheckBadge({ passed, unscored }: { passed: boolean; unscored: boolean }) {
  return unscored && !passed ? <Badge>not scored</Badge> : <PassBadge passed={passed} />;
}

/** One labelled value of the open check. */
function CheckFact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <>
      <dt className="text-caption-1-medium text-text-tertiary">{label}</dt>
      <dd className="min-w-0">{children}</dd>
    </>
  );
}

const NOT_REPORTED = <span className="text-body-2-regular text-text-tertiary">not reported</span>;
const NOT_SCORED = <span className="text-body-2-regular text-text-tertiary">not scored</span>;
/** A number among a check's summaries, in their weight. */
const PLAIN_NUMBER = 'text-body-2-regular text-text-primary tabular-nums';

/** A summary the verifier wrote, in full; many verifiers report a check's verdict and nothing else. */
function Summary({ text }: { text: string }) {
  return text ? <ExpandableText text={text} mono /> : NOT_REPORTED;
}

/** The checks of a grade, as the grid and the rows list them. */
interface CheckGridProps {
  cases: CaseResult[];
  /**
   * Whether a check that did not pass reads "not scored" instead of "fail": the run scored full
   * marks, so none of them counted against its score.
   */
  unscored?: boolean;
}

/**
 * The final verifier's checks as cells that wrap, each a pass or fail chip with the check's id.
 * A cell is as wide as its id, so an id is broken only when it is longer than the whole row.
 * A cell opens that check under the grid: its input, what was expected, what came back, its
 * error and its time. One check is open at a time.
 */
export function CheckGrid({ cases, unscored = false }: CheckGridProps) {
  const [open, setOpen] = useState<number | null>(null);
  const id = useId();
  const checks = checksOf(cases);
  const shown = checks.find((check) => check.place === open);
  const time = shown ? reportedMs(shown.item.execution_time_ms) : null;
  return (
    <div className="flex flex-col gap-2">
      <ul aria-label="Checks" className="flex flex-wrap gap-2">
        {checks.map(({ item, place, name }) => (
          <li key={place} className="flex max-w-full min-w-0">
            <button
              type="button"
              id={`${id}-${place}`}
              aria-expanded={open === place}
              aria-controls={open === place ? `${id}-panel` : undefined}
              onClick={() => setOpen(open === place ? null : place)}
              className={cx(
                'flex min-h-8 min-w-0 flex-1 cursor-pointer items-center gap-2 rounded-md border border-separator-border px-2 py-1 text-start outline-none transition-colors focus-visible:ring-2 focus-visible:ring-border-focus-ring',
                open === place ? 'bg-background-tertiary-default' : 'hover:bg-background-secondary-hover',
              )}
            >
              <CheckBadge passed={item.passed} unscored={unscored} />
              <span className="min-w-0 font-mono text-body-2-regular break-all text-text-primary">
                {name}
              </span>
            </button>
          </li>
        ))}
      </ul>
      {shown && (
        <section id={`${id}-panel`} aria-labelledby={`${id}-${shown.place}`} className={INSET}>
          <dl className="grid grid-cols-[auto_minmax(0,1fr)] items-baseline gap-x-3 gap-y-2">
            <CheckFact label="Input">
              <Summary text={shown.item.input_summary} />
            </CheckFact>
            <CheckFact label="Expected">
              <Summary text={shown.item.expected_summary} />
            </CheckFact>
            <CheckFact label="Actual">
              <Summary text={shown.item.actual_summary} />
            </CheckFact>
            {shown.item.error && (
              <CheckFact label="Error">
                <span className="text-body-2-regular break-words whitespace-pre-wrap text-verdict-fail">
                  {shown.item.error}
                </span>
              </CheckFact>
            )}
            <CheckFact label="Score">
              {unscored && !shown.item.passed ? (
                NOT_SCORED
              ) : (
                <span className={PLAIN_NUMBER}>{formatScore(shown.item.score)}</span>
              )}
            </CheckFact>
            <CheckFact label="Time">
              {time === null ? NOT_REPORTED : <span className={PLAIN_NUMBER}>{formatDuration(time)}</span>}
            </CheckFact>
          </dl>
        </section>
      )}
    </div>
  );
}

/**
 * Each failed check in plain words: its name, then what it expected and what came back, or its
 * error. A long one wraps, whole, since a phone has no hover to read a cut line by; a very long
 * one folds with a button that shows all of it.
 */
export function FailedChecks({ cases }: { cases: CaseResult[] }) {
  return (
    <ul aria-label="Failed checks" className="flex flex-col gap-1">
      {checksOf(cases)
        .filter(({ item }) => !item.passed)
        .map(({ item, place, name }) => {
          const reason = caseReason(item);
          return (
            <li key={place}>
              <ExpandableText text={reason ? `${name}: ${reason}` : name} />
            </li>
          );
        })}
    </ul>
  );
}

const SUMMARY = 'min-w-0 text-body-2-regular break-words text-text-secondary';

/** The same checks as dense rows, for reading what was graded at a glance: verdict, id, expected and actual. */
export function CheckRows({ cases, unscored = false }: CheckGridProps) {
  return (
    <ul aria-label="Checks of the saved state" className="divide-y divide-separator-border">
      {checksOf(cases).map(({ item, place, name }) => (
        <li key={place} className="flex min-h-8 flex-wrap items-center gap-x-3 gap-y-1 py-1.5">
          <CheckBadge passed={item.passed} unscored={unscored} />
          <span className="font-mono text-body-2-medium break-all text-text-primary">{name}</span>
          {item.expected_summary && (
            <span className={SUMMARY}>
              expected <span className="font-mono text-text-primary">{item.expected_summary}</span>
            </span>
          )}
          {item.actual_summary && (
            <span className={SUMMARY}>
              actual <span className="font-mono text-text-primary">{item.actual_summary}</span>
            </span>
          )}
          {item.error && (
            <span className="w-full text-body-2-regular break-words whitespace-pre-wrap text-verdict-fail">
              {item.error}
            </span>
          )}
        </li>
      ))}
    </ul>
  );
}
