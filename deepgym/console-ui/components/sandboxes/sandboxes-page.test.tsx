import { afterEach, expect, test } from 'bun:test';
import type { ProviderSandboxes } from '@/lib/types';
import { cleanup, fakeFetch, render, settle } from '@/test/dom';
import { SandboxesPage } from './sandboxes-page';

afterEach(cleanup);

const DAEMON_ERROR =
  'container list failed: Error: interrupted: "XPC connection error: Connection invalid" ' +
  'Ensure container system service has been started with `container system start`.';

const providers: ProviderSandboxes[] = [
  { provider: 'apple', available: false, error: DAEMON_ERROR, sandboxes: [] },
  {
    provider: 'docker',
    available: true,
    error: null,
    sandboxes: [
      { id: 'deepgym-ab12', image: 'python:3.12', state: 'running', started: '2026-10-23T10:00:00Z' },
    ],
  },
];

const card = (title: string) =>
  [...document.querySelectorAll('section')].find(
    (section) => section.querySelector('h2')?.textContent === title,
  );

test('a runtime that is not running gets a calm note, with its raw error behind a disclosure', async () => {
  fakeFetch(() => Response.json(providers));
  await render(<SandboxesPage />);
  await settle();

  const apple = card('Apple container');
  const details = apple?.querySelector('details');
  expect(apple?.textContent).toContain('not running');
  expect(apple?.textContent).toContain("Apple container isn't running on this machine");
  expect(details?.open).toBe(false);
  expect(details?.querySelector('summary')?.textContent).toBe('Show the Apple container error');
  expect(details?.querySelector('pre')?.textContent).toBe(DAEMON_ERROR);
  expect(card('Docker')?.textContent).toContain('deepgym-ab12');
  expect(card('Docker')?.querySelector('details')).toBeNull();
});

test('shows a loading state until the runtimes answer', async () => {
  fakeFetch();
  await render(<SandboxesPage />);

  expect(document.querySelector('[role="status"]')?.textContent).toContain(
    'Checking Docker and Apple container',
  );
});
