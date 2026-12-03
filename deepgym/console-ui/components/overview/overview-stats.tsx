import { gateVerdict } from '@/components/qa/gate';
import { RUN_FACTS, RunFactStat } from '@/components/runs/run-facts';
import { MetricStrip } from '@/components/ui/metric-strip';
import { Stat } from '@/components/ui/stat';
import { tally } from '@/lib/format';
import { RANGES } from '@/lib/stats';
import type { QAReport, QAStatus, RunStats } from '@/lib/types';

/** The QA verdicts that are not a pass, as the gate card names them. */
const NOT_PASSED: Record<Exclude<QAStatus, 'pass'>, string> = {
  fail: 'fail',
  inconclusive: 'inconclusive',
  skip: 'skipped',
};

interface OverviewStatsProps {
  /** Run totals of the period shown. */
  stats: RunStats | undefined;
  reports: QAReport[] | undefined;
}

/**
 * The four headline facts, a card each: the QA gate across gyms, then the judged pass rate and
 * mean of the period's runs with the no verdict count next to them. A fact with nothing behind it
 * is left out, so the row never shows zeros; with no fact at all there is no row. A change is
 * shown only against a previous period that had runs.
 */
export function OverviewStats({ stats, reports = [] }: OverviewStatsProps) {
  const current = stats?.current;
  const previous = stats?.previous?.runs ? stats.previous : null;
  const range = Object.entries(RANGES).find(([, hours]) => hours === stats?.hours)?.[0];
  // Counted by the verdict each report is shown with, so the count never disagrees with the gate card.
  const verdicts = reports.map(gateVerdict);
  const others = verdicts.flatMap((verdict) => (verdict === 'pass' ? [] : [verdict]));
  const checked = verdicts.filter((verdict) => verdict !== 'skip').length;
  if (!reports.length && !current?.runs) return null;

  return (
    <MetricStrip>
      {reports.length > 0 && (
        <Stat
          label="QA gate"
          value={`${verdicts.length - others.length} of ${checked}`}
          hint="gyms pass"
          note={tally(others, NOT_PASSED) || null}
        />
      )}
      {current &&
        current.runs > 0 &&
        RUN_FACTS.map((fact) => (
          <RunFactStat key={fact.label} fact={fact} current={current} previous={previous} range={range} />
        ))}
    </MetricStrip>
  );
}
