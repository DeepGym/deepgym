import type { CoverageRow } from '@/components/qa/coverage';
import { RUN_FACTS, RunFactStat } from '@/components/runs/run-facts';
import { MetricStrip } from '@/components/ui/metric-strip';
import { Stat } from '@/components/ui/stat';
import { tally } from '@/lib/format';
import { RANGES } from '@/lib/stats';
import type { RunStats } from '@/lib/types';

/** The QA statuses that are not a pass, as the gate card names them. */
const NOT_PASSED: Record<Exclude<CoverageRow['status'], 'pass'>, string> = {
  fail: 'fail',
  inconclusive: 'inconclusive',
  skip: 'skipped',
  unchecked: 'not checked',
};

interface OverviewStatsProps {
  /** Run totals of the period shown. */
  stats: RunStats | undefined;
  /** Each gym of yours with its newest QA report or none, as the QA page lists them (`coverageRows`). */
  gyms: CoverageRow[] | undefined;
}

/**
 * The three headline facts, a card each: the QA gate across gyms, then the judged pass rate and
 * mean score of the period's runs. A fact with nothing behind it is left out, so the row never
 * shows zeros; with no fact at all there is no row. A change is shown only against a previous
 * period that had runs.
 */
export function OverviewStats({ stats, gyms = [] }: OverviewStatsProps) {
  const current = stats?.current;
  const previous = stats?.previous?.runs ? stats.previous : null;
  const range = Object.entries(RANGES).find(([, hours]) => hours === stats?.hours)?.[0];
  // Counted by the status each gym is shown with, so the count never disagrees with the gate card or
  // the QA page: a gym with no report is not checked.
  const statuses = gyms.map((gym) => gym.status);
  const others = statuses.flatMap((status) => (status === 'pass' ? [] : [status]));
  const checked = statuses.filter((status) => status !== 'skip' && status !== 'unchecked').length;
  const reported = gyms.some((gym) => gym.report);
  if (!reported && !current?.runs) return null;

  return (
    <MetricStrip>
      {reported && (
        <Stat
          label="QA gate"
          value={`${statuses.length - others.length} of ${checked}`}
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
