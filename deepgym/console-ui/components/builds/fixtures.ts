/**
 * Sample builds in the shape of the build routes (types.ts), one per way a build ends, for tests
 * and screenshots. The app never imports this file: its pages read the routes.
 *
 * Each gate report is what `deepgym build` said about that sample's gym (samples/<gym>-files.ts), run
 * with `--mode local`; the QA output inside a session is what `deepgym qa` printed there. A check
 * carries the score the gate gives it and no recorded run, since the gate records none.
 */

import { ACCOUNT_FILES } from './samples/account-files';
import { CRASHED } from './samples/crashed';
import { CSV_FILES } from './samples/csv-files';
import { FAILED } from './samples/failed';
import { INCONCLUSIVE } from './samples/inconclusive';
import { INTERRUPTED } from './samples/interrupted';
import { INVOICE_FILES, INVOICE_PER_CASE_FILES, INVOICE_UNLISTED_FILES } from './samples/invoice-files';
import { PASSED } from './samples/passed';
import { RUNNING } from './samples/running';
import { SLUG_FILES } from './samples/slug-files';
import { UNCOVERED } from './samples/uncovered';
import { UNRECORDED } from './samples/unrecorded';
import {
  BUILD_STATUSES,
  type BuildDetail,
  type BuildPage,
  type BuildStatus,
  type BuildSummary,
  type RawEvent,
} from './types';

export { CRASHED, FAILED, INCONCLUSIVE, INTERRUPTED, PASSED, RUNNING, UNCOVERED, UNRECORDED };

/** Every sample build, newest first, as the list route orders them. */
export const BUILDS: BuildDetail[] = [
  RUNNING,
  PASSED,
  FAILED,
  INCONCLUSIVE,
  UNCOVERED,
  CRASHED,
  INTERRUPTED,
  UNRECORDED,
];

/** The text of each sample build's files, by build id then path, as the file route serves them. */
export const BUILD_FILES: Record<string, Record<string, string>> = {
  [PASSED.id]: INVOICE_FILES,
  [RUNNING.id]: CSV_FILES,
  [FAILED.id]: INVOICE_PER_CASE_FILES,
  [INCONCLUSIVE.id]: INVOICE_UNLISTED_FILES,
  [UNCOVERED.id]: ACCOUNT_FILES,
  [CRASHED.id]: {},
  [INTERRUPTED.id]: {},
  [UNRECORDED.id]: SLUG_FILES,
};

/** The events a build's session holds; none when it kept no session. */
export const recorded = (build: BuildDetail): RawEvent[] => build.session?.events ?? [];

/** A sample build that recorded these events instead of its own. */
export const withEvents = (build: BuildDetail, events: RawEvent[]): BuildDetail => ({
  ...build,
  session: { trace_id: null, events },
});

/** The row the list route sends for a build. */
export const summary = (build: BuildSummary): BuildSummary => ({
  id: build.id,
  source: build.source,
  agent: build.agent,
  headless: build.headless,
  status: build.status,
  gym: build.gym,
  started_at: build.started_at,
  finished_at: build.finished_at,
});

/**
 * What the list route answers when `builds` are all there are: those with `status` when one is
 * asked for, and the number of builds per status whatever was asked for.
 */
export function buildPage(builds: BuildSummary[] = BUILDS, status?: string | null): BuildPage {
  const listed = status ? builds.filter((build) => build.status === status) : builds;
  const count = (one: BuildStatus) => builds.filter((build) => build.status === one).length;
  return {
    builds: listed.map(summary),
    total: listed.length,
    counts: Object.fromEntries(BUILD_STATUSES.map((one) => [one, count(one)])),
  };
}
