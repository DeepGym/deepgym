import { afterEach, beforeEach, expect, mock, test } from 'bun:test';
import type { EnvironmentSummary } from '@/lib/types';
import { cleanup, click, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';

// After the navigation mock, so the palette navigates through it.
const { CommandPalette } = await import('./command-palette');

beforeEach(() => navigation.reset('/'));
afterEach(cleanup);

const WEB_PATH: EnvironmentSummary = {
  id: 'cyber/web_path',
  name: 'Web path traversal',
  kind: 'single-turn',
  type: 'function',
  difficulty: 'easy',
  domain: 'security',
  family: 'cyber',
  tags: [],
  variants: 1,
};

test('an environment picked in the palette opens as its own page, and the palette closes', async () => {
  fakeFetch((url) => (url === '/api/environments' ? Response.json([WEB_PATH]) : undefined));
  const onOpenChange = mock((_open: boolean) => {});
  await render(<CommandPalette open onOpenChange={onOpenChange} />);
  await settle();

  const row = [...document.querySelectorAll('[cmdk-item]')].find((item) =>
    item.textContent?.startsWith('Web path traversal'),
  );
  await click(row);

  expect(navigation.router.push.mock.calls).toEqual([['/environments/detail/?id=cyber%2Fweb_path']]);
  expect(onOpenChange.mock.calls).toEqual([[false]]);
});
