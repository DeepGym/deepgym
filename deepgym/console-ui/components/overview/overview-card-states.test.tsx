import { afterEach, beforeEach, expect, test } from 'bun:test';
import type { ReactNode } from 'react';
import { alerts, cleanup, pageText, render } from '@/test/dom';
import { navigation } from '@/test/navigation';

// After the navigation mock: the environment list asks for the router.
const { EnvironmentList } = await import('./environment-list');
const { QAGateCard } = await import('./qa-gate-card');

beforeEach(() => navigation.reset('/'));
afterEach(cleanup);

/** The QA gate card above the environment list, as the Overview stacks them. */
const cards = (qaGate: ReactNode, environmentList: ReactNode) =>
  render(
    <>
      {qaGate}
      {environmentList}
    </>,
  );

test('the QA gate and the environment list say why their rows did not load, a line each, announced as an error', async () => {
  await cards(
    <QAGateCard reports={undefined} error="report store is locked" />,
    <EnvironmentList environments={undefined} error="database is locked" />,
  );

  expect(alerts()).toEqual([
    'Could not load QA reportsreport store is locked',
    'Could not load environmentsdatabase is locked',
  ]);
});

test('a poll that fails after the QA gate loaded empty takes the place of its empty line', async () => {
  // The Overview asks for the QA reports again every 15 seconds. It asks for the environments
  // once, so their card never has an empty list and then an error.
  await render(<QAGateCard reports={[]} error="report store is locked" />);

  expect(alerts()).toEqual(['Could not load QA reportsreport store is locked']);
  expect(pageText()).not.toContain('No QA reports yet');
});

test('loaded empty, each says so with its next step and announces nothing', async () => {
  await cards(<QAGateCard reports={[]} />, <EnvironmentList environments={[]} />);

  expect(pageText()).toContain('No QA reports yetCheck an environment with deepgym qa <environment>');
  expect(pageText()).toContain('No environments yetThe first gym you build shows up here.');
  expect(alerts()).toEqual([]);
});

test('while loading, each shows its loading mark and announces nothing', async () => {
  await cards(<QAGateCard reports={undefined} />, <EnvironmentList environments={undefined} />);

  const marks = [...document.querySelectorAll('[role="status"]')];
  expect(marks.map((mark) => mark.getAttribute('aria-label'))).toEqual([
    'Loading QA reports',
    'Loading environments',
  ]);
  expect(alerts()).toEqual([]);
});
