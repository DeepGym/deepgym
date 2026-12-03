import { afterEach, expect, test } from 'bun:test';
import { buttonStartingWith, cleanup, click, phone, render } from '@/test/dom';
import { CountFilter } from './count-filter';

afterEach(cleanup);

const OPTIONS = [
  { value: 'all', label: 'All', count: 1234 },
  { value: 'pass', label: 'Passed', count: 1 },
  { value: 'new', label: 'Not counted' },
];

/** What the filter offers, each choice as it reads. */
async function offered() {
  await render(<CountFilter label="Status" options={OPTIONS} value="all" onChange={() => {}} />);
  const select = buttonStartingWith('All');
  if (select?.getAttribute('aria-haspopup')) await click(select);
  return [...document.querySelectorAll('[role="option"], [role="radio"]')].map((item) => item.textContent);
}

test('a count reads the same on a phone as on a desktop, thousands set apart, and an unknown one is left out', async () => {
  expect(await offered()).toEqual(['All1,234', 'Passed1', 'Not counted']);
  cleanup();

  phone();
  expect(await offered()).toEqual(['All (1,234)', 'Passed (1)', 'Not counted']);
});
