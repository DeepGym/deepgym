/** The build page: what it shows for each way a build ends, its notices, its tabs and their addresses. */

import { afterEach, beforeEach, expect, test } from 'bun:test';
import { alerts, cleanup, click, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';
import {
  CRASHED,
  FAILED,
  INCONCLUSIVE,
  INTERRUPTED,
  PASSED,
  RUNNING,
  UNCOVERED,
  UNRECORDED,
} from './fixtures';
import { check } from './samples/gate';
import { fact, page, treeRow } from './test-kit';
import type { BuildDetail } from './types';

// After the navigation mock, so the page gets the recording router.
const { BuildDetailPage } = await import('./build-detail-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/builds/detail/', `id=${PASSED.id}`));

/** The build routes: each of `builds` by id; anything else is not found. */
function serve(...builds: BuildDetail[]) {
  fakeFetch((url) => {
    const build = builds.find((item) => url === `/api/builds/${item.id}`);
    return build ? Response.json(build) : Response.json({ detail: 'Build not found' }, { status: 404 });
  });
}

/**
 * Where the link whose whole text is `text` goes. Without the app's trailingSlash setting next/link
 * drops the slash that ends a path, so it is dropped here too.
 */
const href = (text: string) =>
  [...document.querySelectorAll('a')]
    .find((item) => item.textContent?.trim() === text)
    ?.getAttribute('href')
    ?.replace(/\/(?=\?|$)/, '');

async function open(build: BuildDetail) {
  navigation.reset('/builds/detail/', `id=${build.id}`);
  serve(build);
  await render(<BuildDetailPage />);
  await settle();
}

test('a finished build shows its gym, who built it from what, its status and where it ran', async () => {
  await open(PASSED);

  expect(document.querySelector('h1')?.textContent).toBe('invoice_total');
  expect(fact('Source')).toContain(PASSED.source);
  expect(fact('Agent')).toBe('Claude Code');
  expect(fact('Took')).toBe('6m 32s');
  expect(page()).toContain('gate passed');
  expect(fact('Command')).toBe(PASSED.command);
  expect(fact('Exit code')).toBe('0');
  expect(fact('Workspace')).toBe('/home/demo/deepgym-build-k3x9qz7a');
  // The copy the gate checked, in a folder beside the workspace: the one to review and approve.
  const folder = '/home/demo/deepgym-build-k3x9qz7a-gym-6r4txt0e/envs/invoice_total';
  expect(fact('Gym folder')).toBe(folder);
  expect(href('Open session trace')).toBe(`/traces/detail?id=${PASSED.session?.trace_id}`);
  // The route names no environment for now: the Environments page opens a registered name, and
  // this folder is in no registry. So there is the folder to copy, and no link.
  expect(href('Open gym')).toBeUndefined();
});

test('a gym the Environments page can open is linked by the name the route sends, whole', async () => {
  await open({ ...PASSED, environment: 'invoice total/v2' });

  expect(href('Open gym')).toBe('/environments?env=invoice%20total%2Fv2');
});

test('a failed gate shows its exit code and the gym folder to review', async () => {
  await open(FAILED);

  expect(page()).toContain('gate failed');
  expect(fact('Exit code')).toBe('1');
  expect(fact('Gym folder')).toBe('/home/demo/deepgym-build-t4w8cn2e-gym-rav6h5lk/envs/invoice_total');
});

test('a crashed build says why and names no gym', async () => {
  await open(CRASHED);

  expect(document.querySelector('h1')?.textContent).toBe('No gym to check');
  expect(page()).toContain('agent crashed');
  // A crash left no verdict, so its reason is a plain notice, not the red of a failure.
  expect(statuses()).toEqual(['agent crashed', 'codex exited with code 1. QA did not run.']);
  expect(document.querySelector('[role="alert"]')).toBeNull();
  expect(fact('Exit code')).toBe('1');
  expect(page()).not.toContain('Gym folder');
});

test('a build found stopped, its record left at running, gets no finish time or exit code made up', async () => {
  await open({ ...INTERRUPTED, finished_at: null, exit_code: null });

  expect(fact('Took')).toBe('Not recorded');
  expect(fact('Running for')).toBeUndefined();
  expect(fact('Exit code')).toBeUndefined();
  expect(document.querySelector('[role="alert"]')).toBeNull();
});

test('a gym the builder refused after the agent left it is a failed gate with the reason and no report', async () => {
  // What the build route sends then: gate failed, exit 1, the command's Error line, no gate report.
  const refused = 'Agent-authored gym contains approval.json. Human approval is a separate step.';
  await open({ ...FAILED, error: refused, gate: null });

  expect(document.querySelector('[role="status"]')?.textContent).toBe('gate failed');
  expect(document.querySelector('[role="alert"]')?.textContent).toBe(refused);
  expect(page()).toContain('QA gateNo gate report');
  expect(page()).not.toContain('No gate report yet');
});

test('a gate that never ran says why in a plain notice: no verdict, so nothing on the page is red', async () => {
  const reason = 'Docker is not running. Start Docker, or run with --mode local.';
  await open({ ...PASSED, status: 'gate_not_run', exit_code: 1, gate: null, error: reason });

  expect(statuses()).toEqual(['gate not run', reason]);
  expect(document.querySelector('[role="alert"]')).toBeNull();
  expect(page()).toContain('QA gateThe gate did not run');
});

/**
 * The status in the bar, then every notice under it that is not an error. A code block's copy
 * button has a status region too, empty until it is pressed.
 */
const statuses = () =>
  [...document.querySelectorAll('[role="status"]')].flatMap((item) => item.textContent || []);

/** The gate's own line about the data file nothing independent covered, in the sample that exits 3. */
const uncoveredLine = (): string =>
  UNCOVERED.gate?.checks.find((one) => one.name === 'wrong_artifact_coverage')?.details ?? '';

test('a gate left undecided though its three rows passed says up top what to review, and its exit code is 3', async () => {
  await open(UNCOVERED);

  expect(document.querySelector('h1')?.textContent).toBe('account_totals');
  expect(uncoveredLine()).toStartWith('No independent wrong-artifact check covered report.json.');
  expect(statuses()).toEqual(['gate inconclusive', uncoveredLine()]);
  expect(fact('Exit code')).toBe('3');
  expect(page()).not.toContain('gate failed');
});

test('each thing the builder still wants is a line of that one notice', async () => {
  const gate = UNCOVERED.gate;
  if (!gate) throw new Error('the sample has a gate report');
  const evidence = 'Missing: historical evidence in SOURCE.md at the workspace root';
  const checks = [...gate.checks, check('build_evidence', 'inconclusive', evidence)];
  await open({ ...UNCOVERED, exit_code: 2, gate: { ...gate, checks } });

  expect(statuses()).toEqual(['gate inconclusive', uncoveredLine() + evidence]);
});

test('a gate undecided because a row got no verdict has no such notice: the gate card says so at the row', async () => {
  await open(INCONCLUSIVE);

  expect(statuses()).toEqual(['gate inconclusive']);
  expect(fact('Exit code')).toBe('2');
  expect(document.querySelector('[role="alert"]')).toBeNull();
});

const tab = (name: string) =>
  [...document.querySelectorAll('[role="tab"]')].find((item) => item.textContent?.startsWith(name));
const openTab = () => document.querySelector('[role="tab"][aria-selected="true"]')?.textContent;

test('a build that ran in the terminal has no session to read, so it opens on its files', async () => {
  await open(UNRECORDED);

  expect(fact('Session')).toBe('Not recorded');
  expect(href('Open session trace')).toBeUndefined();
  expect(openTab()).toContain('Files');
  expect(treeRow('SOURCE.md')).not.toBeNull();

  // The session tab is still there, and says why it is empty; it then has its own address.
  await click(tab('Session'));
  expect(navigation.router.replace.mock.calls).toEqual([
    [`/builds/detail/?id=${UNRECORDED.id}&tab=session`, { scroll: false }],
  ]);
  navigation.reset('/builds/detail/', `id=${UNRECORDED.id}&tab=session`);
  cleanup();
  serve(UNRECORDED);
  await render(<BuildDetailPage />);
  await settle();
  expect(openTab()).toBe('Session');
  expect(page()).toContain('This session was not recorded');
});

test('the open tab comes before the gate and the details, so a narrow screen has it right under the tab row', async () => {
  await open(PASSED);

  const order = ['Session started', 'QA gate', 'Build details'].map((text) => page().indexOf(text));
  expect(order).toEqual(order.toSorted((a, b) => a - b));
  expect(order).not.toContain(-1);
});

test('a recorded build with no trace says so: not yet while it runs, and plainly once it has ended', async () => {
  await open(RUNNING);
  expect(fact('Session')).toBe('Recorded, no trace saved yet');

  cleanup();
  await open({ ...FAILED, session: FAILED.session && { ...FAILED.session, trace_id: null } });
  expect(fact('Session')).toBe('Recorded, no trace saved');
});

test('an ended build without a finish time shows no duration, never one counted from now', async () => {
  await open({ ...PASSED, finished_at: null });

  expect(fact('Took')).toBe('Not recorded');
  expect(fact('Running for')).toBeUndefined();
});

test('an agent the page does not know is named as sent', async () => {
  await open({ ...PASSED, agent: 'gemini' });

  expect(fact('Agent')).toBe('gemini');
  expect(page()).toContain(`gemini from ${PASSED.source}`);
  expect(page()).not.toContain('undefined');
});

test('a status the page does not know reads as a build still going: nothing is worded as final', async () => {
  await open({ ...RUNNING, status: 'gate_queued' });

  expect(document.querySelector('h1')?.textContent).toBe('No gym yet');
  expect(page()).toContain('No gate report yet');
  expect(fact('Running for')).toBeDefined();
  expect(fact('Took')).toBeUndefined();
});

test('a build whose empty keys were left out reads as one that sent them as null', async () => {
  const {
    gym: _g,
    finished_at: _f,
    session: _s,
    gate: _q,
    error: _e,
    environment: _v,
    gym_path: _p,
    exit_code: _x,
    ...sent
  } = UNRECORDED;
  navigation.reset('/builds/detail/', `id=${UNRECORDED.id}&tab=session`);
  serve(sent);
  await render(<BuildDetailPage />);
  await settle();

  expect(document.querySelector('h1')?.textContent).toBe('No gym to check');
  expect(page()).toContain('This session was not recorded');
  expect(page()).toContain('No gate report');
  expect(fact('Took')).toBe('Not recorded');
  expect(fact('Session')).toBe('Not recorded');
  expect(fact('Exit code')).toBeUndefined();
  expect(fact('Gym folder')).toBeUndefined();
  expect(page()).not.toContain('undefined');
});

test('no id and an unknown build each say so and lead back to the list', async () => {
  navigation.reset('/builds/detail/');
  serve();
  const { rerender } = await render(<BuildDetailPage />);
  await settle();
  expect(page()).toContain('No build selectedOpen one from Builds.');
  expect(href('Builds')).toBe('/builds');

  navigation.reset('/builds/detail/', 'id=nope');
  await rerender(<BuildDetailPage />);
  await settle();
  // A 404 reads not found, plainly: no error and no API message.
  expect(page()).toContain('Build not foundOpen one from Builds.');
  expect(alerts()).toEqual([]);
  expect(href('Builds')).toBe('/builds');
});

test('the files view has its own address, and going back to the session clears it', async () => {
  navigation.reset('/builds/detail/', `id=${PASSED.id}&tab=files`);
  serve(PASSED);
  await render(<BuildDetailPage />);
  await settle();

  expect(openTab()).toContain('Files');
  await click(tab('Session'));
  expect(navigation.router.replace.mock.calls).toEqual([
    [`/builds/detail/?id=${PASSED.id}`, { scroll: false }],
  ]);
});
