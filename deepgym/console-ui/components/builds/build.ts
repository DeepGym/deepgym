/** Pure helpers shared by the builds list and the build page. */

import { gateGroups } from '@/components/qa/gate';
import type { QAReport } from '@/lib/types';
import { BUILD_STATUSES, type BuildGate, type BuildSummary } from './types';

const AGENT_LABEL = new Map([
  ['claude', 'Claude Code'],
  ['codex', 'Codex'],
]);

/** The coding agent behind an `--agent` value; a value this page does not know is shown as sent. */
export const agentLabel = (agent: string): string => AGENT_LABEL.get(agent) ?? agent;

/** A status in words, as sent: "gate_passed" reads "gate passed", and so does one this page does not know. */
export const statusLabel = (status: string): string => status.replaceAll('_', ' ');

/** The command that starts a build, to copy from the builds page. */
export const START_COMMAND = 'deepgym build <source> --agent claude';

/** How often a build that may still change is asked for news, and its open file fetched again. */
export const REFRESH_MS = 2000;

/** How often the builds list is asked for again: as often as the jobs and runs lists. */
export const LIST_REFRESH_MS = 2500;

/** The address of one build's page. */
export const buildHref = (id: string): string => `/builds/detail/?id=${encodeURIComponent(id)}`;

/** How long a build took, in ms; null while it runs, and when it ended without a finish time. */
export const buildDuration = (build: BuildSummary): number | null =>
  build.finished_at ? Date.parse(build.finished_at) - Date.parse(build.started_at) : null;

/** The statuses a build ends in: every one but running. */
const ENDED: ReadonlySet<string> = new Set(BUILD_STATUSES.filter((status) => status !== 'running'));

/**
 * True until the build has ended: the agent writes or the gate checks, so the page keeps asking for
 * news and words everything as not there yet. A status this page does not know counts as not
 * ended: asking again costs little, and a page that stopped asking would go stale.
 */
export const isBuilding = (build: BuildSummary): boolean => !ENDED.has(build.status);

/**
 * A build's gate as the `deepgym qa` report it is, so the QA pages' rule groups and judges it. The
 * report was made for the delivered gym, at the time the gate checked it.
 */
export const qaReport = (gate: BuildGate, gym: string | null | undefined): QAReport => ({
  environment: gym ?? '',
  status: gate.status,
  passed: gate.status === 'pass',
  checks: gate.checks,
  created_at: gate.checked_at,
});

/**
 * Why a gate whose three rows (reference, empty and shortcut answer) all passed is still undecided,
 * in the gate's own words: the builder wants evidence or a review that no row stands for. A build
 * that exits 3 is one: nothing independent of the agent's controls covered the data file the gym
 * delivers. Empty when the gate decided, and when a row did not pass: the card says that at the row.
 */
export function reviewNotes(gate: BuildGate | null | undefined): string[] {
  if (gate?.status !== 'inconclusive') return [];
  const rows = gateGroups(qaReport(gate, null)).filter((group) => group.key !== 'other');
  if (!rows.every((group) => group.status === 'pass')) return [];
  return gate.checks
    .filter((check) => check.status === 'inconclusive' && check.details)
    .map((check) => check.details);
}

/**
 * The gym's name once the build has one; until then, that there is none. The words are short on
 * purpose: a list row on a phone has to fit them before the build's id.
 */
export const buildTitle = (build: BuildSummary): string =>
  build.gym ?? (isBuilding(build) ? 'No gym yet' : 'No gym to check');
