import { afterEach, beforeEach, expect, test } from 'bun:test';
import { cleanup, columnTip, pageText, render, settle } from '@/test/dom';
import { ENVS, environment, serve as serveDetail } from '@/test/environment-detail';
import { serve as serveList } from '@/test/environments-page';
import { navigation } from '@/test/navigation';
import { DIFFICULTY_TIP } from './difficulty';

// After the navigation mock, so the pages read their query from it.
const { EnvironmentDetailPage } = await import('./environment-detail-page');
const { EnvironmentsPage } = await import('./environments-page');
const { EnvironmentList } = await import('@/components/overview/environment-list');

afterEach(cleanup);
beforeEach(() => navigation.reset('/environments/detail/', 'id=coin_change'));

test('the list says that a difficulty is a guess, and what measures it', async () => {
  serveList();
  await render(<EnvironmentsPage />);
  await settle();

  const tip = await columnTip('Level');
  expect(tip).toContain('a guess, unless deepgym screen measured it');
  expect(tip).toContain('needs an API key');
});

test('the Overview of a new install says the same', async () => {
  await render(<EnvironmentList environments={ENVS} />);

  expect(await columnTip('Difficulty')).toBe(DIFFICULTY_TIP);
});

test.each([
  ['easy', 'said to be easy'],
  ['unmeasured', 'difficulty unmeasured'],
])('the page of a gym with %s says whose word that is: %s', async (difficulty, said) => {
  const gym = environment('coin_change', 'single-turn', { difficulty });
  serveDetail({ '/api/environments/coin_change': () => Response.json(gym) });
  await render(<EnvironmentDetailPage />);
  await settle();

  expect(pageText()).toContain(` · ${said} · `);
});
