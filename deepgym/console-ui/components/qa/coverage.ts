/** What QA knows of every environment: the rows, the filter and the count behind the QA page. */

import { latestReports, yourGyms } from '@/components/environments/evidence';
import type { EnvironmentSummary, QAReport, QAStatus } from '@/lib/types';
import { gateVerdict } from './gate';

/** The filter's choices: every environment, then one status. */
export const COVERAGE_FILTERS = ['all', 'pass', 'fail', 'inconclusive', 'skip', 'unchecked'] as const;
export type CoverageFilter = (typeof COVERAGE_FILTERS)[number];

/** Each choice as the filter names it, and as the page defines the ones that are not a verdict. */
export const COVERAGE_LABEL: Record<CoverageFilter, string> = {
  all: 'All',
  pass: 'Pass',
  fail: 'Fail',
  inconclusive: 'Inconclusive',
  skip: 'Skipped',
  unchecked: 'Not checked',
};

export interface CoverageRow {
  /** The environment's id: what `deepgym qa` takes and a report names. */
  id: string;
  /** The same id, as the column that shows it reads it. */
  name: string;
  /** The verdict its newest report is shown with, or that it has no report. */
  status: QAStatus | 'unchecked';
  /** Its newest report; null when it has none. */
  report: QAReport | null;
}

/**
 * One row per gym of yours (`yourGyms`): each report's, newest first as the server lists them, then
 * the gyms that no report names, whether the registry holds them or your runs alone name them. An
 * environment with several reports shows its newest.
 */
export function coverageRows(
  envs: EnvironmentSummary[],
  unregistered: string[],
  reports: QAReport[],
): CoverageRow[] {
  const latest = latestReports(
    reports,
    envs.map((env) => env.id),
  );
  // A gym's report may name its folder (`latestReports`): its row is the report's, never a second
  // row of the id that reads unchecked.
  const newest = new Set(latest.values());
  const checked = reports.filter((report) => newest.has(report));
  const unchecked = yourGyms(envs, unregistered, reports).filter((gym) => !latest.has(gym));
  return [
    ...checked.map((report): CoverageRow => {
      const id = report.environment;
      return { id, name: id, status: gateVerdict(report), report };
    }),
    ...unchecked.map((id): CoverageRow => ({ id, name: id, status: 'unchecked', report: null })),
  ];
}

/** Whether a row is one of those `filter` shows. */
export const coverageShown = (row: CoverageRow, filter: CoverageFilter): boolean =>
  filter === 'all' || row.status === filter;

/**
 * How many environments a check ran for, of all of them, then how many the gate skipped when it
 * skipped any: "32 of 231 checked, 5 skipped". A skipped environment was not checked, and neither
 * was one without a report; with the filter's "Not checked" count the parts add up.
 */
export function coverageSummary(rows: CoverageRow[]): string {
  const skipped = rows.filter((row) => row.status === 'skip').length;
  const checked = rows.filter((row) => row.status !== 'skip' && row.status !== 'unchecked').length;
  return `${checked} of ${rows.length} checked${skipped ? `, ${skipped} skipped` : ''}`;
}
