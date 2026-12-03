'use client';

import { useId, useState } from 'react';
import { Button } from '@/components/affect/button-clean';
import { Collapse } from '@/components/ui/collapse';
import { ErrorTypeName } from '@/components/ui/explained-name';
import { InfoTip } from '@/components/ui/info-tip';
import { MetricStrip } from '@/components/ui/metric-strip';
import { Notice } from '@/components/ui/notice';
import { Stat } from '@/components/ui/stat';
import { formatCount, formatPercent, plural } from '@/lib/format';
import { delta } from '@/lib/stats';
import type { CompareReport, CompareSide } from '@/lib/types';
import { compareNotes, passAt1, pValue, significanceLine } from './compare';

/** More task names than this fold behind a toggle; every name is still listed inside it. */
const NAMES_INLINE = 12;

function TaskNames({ tasks }: { tasks: string[] }) {
  const [open, setOpen] = useState(false);
  const listId = useId();
  const names = <span className="font-mono break-words">{tasks.join(', ')}</span>;
  if (tasks.length <= NAMES_INLINE) return names;
  return (
    <>
      <Button
        variant="ghost"
        size="sm"
        aria-expanded={open}
        aria-controls={listId}
        onClick={() => setOpen((shown) => !shown)}
      >
        {open ? 'Hide' : 'Show'} all {tasks.length} tasks
      </Button>
      <Collapse open={open} id={listId}>
        {names}
      </Collapse>
    </>
  );
}

/**
 * One side's runs that finished without a verdict, by reason, each explained. They are in no rate,
 * and never a failure.
 */
function NoVerdict({ label, side }: { label: 'A' | 'B'; side: CompareSide }) {
  const reasons = Object.entries(side.no_verdict);
  const count = reasons.reduce((sum, [, runs]) => sum + runs, 0);
  if (!count) return <span className="text-text-tertiary">{label} none</span>;
  return (
    <span className="text-verdict-none tabular-nums">
      {label} {formatCount(count)} of {plural(side.attempts, 'run')}
      {reasons.map(([reason, runs]) => (
        <span key={reason}>
          , <ErrorTypeName errorType={reason} hasVerdict={false} /> {formatCount(runs)}
        </span>
      ))}
    </span>
  );
}

const PAIRED_TEST =
  'Exact two-sided stratified permutation test over the compared tasks: how likely a gap at least this large is if A and B solve tasks equally often.';

const LINE = 'text-body-2-regular text-text-secondary';

/**
 * The comparison at a glance, four cards: pass@1 of B with its change from A, the tasks compared,
 * the ones that flipped and the ones that held. Then one line each for the paired test, the runs
 * with no verdict (outside every rate) and what was left out and why.
 */
export function CompareSummary({ report }: { report: CompareReport }) {
  const notes = compareNotes(report);
  const [rateA, rateB] = [passAt1(report.a), passAt1(report.b)];
  const unjudged = [report.a, report.b].some((side) => Object.keys(side.no_verdict).length > 0);
  const { flips } = report;
  const change = delta(rateB, rateA, 'rate', 'higher');
  // With nothing compared a count of zero would read as a result, so each count is a dash.
  const counted = (count: number) => (report.compared ? String(count) : '-');

  return (
    <div className="flex flex-col gap-3">
      {notes
        .filter((note) => note.id === 'changed')
        .map((note) => (
          <Notice key={note.id} tone="warning">
            {note.text}: <TaskNames tasks={note.tasks} />
          </Notice>
        ))}
      <MetricStrip>
        <Stat
          label="Pass@1"
          value={formatPercent(rateB)}
          delta={change}
          hint={change ? 'vs A' : undefined}
          note={
            rateA === null && rateB === null ? null : `A ${formatPercent(rateA)}, B ${formatPercent(rateB)}`
          }
        />
        <Stat label="Compared tasks" value={String(report.compared)} hint={`of ${report.tasks.length}`} />
        <Stat
          label="Flipped"
          value={counted(flips.improved + flips.regressed + flips.mixed)}
          note={
            report.compared
              ? `${flips.improved} improved, ${flips.regressed} regressed, ${flips.mixed} mixed`
              : null
          }
        />
        <Stat
          label="Unchanged"
          value={counted(flips.both_solved + flips.both_failed)}
          note={report.compared ? `${flips.both_solved} solved, ${flips.both_failed} failed` : null}
        />
      </MetricStrip>
      <div className={`flex flex-col gap-1 ${LINE}`}>
        {report.significance ? (
          <div className="flex items-center gap-1 text-text-primary">
            <span>
              Paired test over the compared tasks: {significanceLine(report.significance)},{' '}
              {pValue(report.significance.p_value)}.
            </span>
            <InfoTip label="the paired test">{PAIRED_TEST}</InfoTip>
          </div>
        ) : (
          <div>Nothing was compared: no task has a verdict on both sides against the same environment.</div>
        )}
        {unjudged && (
          <div>
            Runs with no verdict, counted in no rate: <NoVerdict label="A" side={report.a} />;{' '}
            <NoVerdict label="B" side={report.b} />.
          </div>
        )}
        {notes
          .filter((note) => note.id !== 'changed')
          .map((note) => (
            <div key={note.id}>
              {note.text}: <TaskNames tasks={note.tasks} />
            </div>
          ))}
      </div>
    </div>
  );
}
