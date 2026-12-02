import { afterEach, beforeEach, expect, test } from 'bun:test';
import type { QAReport } from '@/lib/types';
import { cleanup, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';

// After the navigation mock, so the page reads ?env= from it.
const { QAPage } = await import('./qa-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/qa/'));

const report: QAReport = {
  environment: 'coin_change',
  status: 'fail',
  passed: false,
  checks: [{ name: 'stub', status: 'fail', passed: false, details: 'a stub scored 0.40' }],
  created_at: '2026-10-23T10:00:00Z',
};

test('with no reports, explains QA and shows the exact command', async () => {
  fakeFetch(() => Response.json([]));
  await render(<QAPage />);
  await settle();

  const text = document.body.textContent ?? '';
  expect(text).toContain('No QA reports yet');
  expect(text).toContain('its reference solution scores 1.0 on every rerun');
  expect(text).toContain('deepgym qa --all');
  expect(document.querySelector('[role="grid"]')).toBeNull();
});

test('with reports, keeps the table and no explanation', async () => {
  fakeFetch(() => Response.json([report]));
  await render(<QAPage />);
  await settle();

  expect(document.querySelector('[role="grid"]')?.textContent).toContain('coin_change');
  expect(document.body.textContent).not.toContain('No QA reports yet');
});

test('shows a loading state, never "no reports", until the reports arrive', async () => {
  fakeFetch();
  await render(<QAPage />);

  expect(document.querySelector('[role="status"]')?.textContent).toContain('Loading QA reports');
  expect(document.body.textContent).not.toContain('No QA reports yet');
});
