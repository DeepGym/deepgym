import { afterEach, beforeEach, expect, test } from 'bun:test';
import { alerts, cleanup, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';

// After the navigation mock, so the page reads its filters from it.
const { EpisodesPage } = await import('./episodes-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/episodes/'));

test('a list of episodes that does not load says why in the table, announced as an error', async () => {
  fakeFetch(() => Response.json({ detail: 'database is locked' }, { status: 500 }));
  await render(<EpisodesPage />);
  await settle();

  // The table's one line: what is missing, then the reason.
  expect(alerts()).toEqual(['Could not load episodesdatabase is locked']);
});
