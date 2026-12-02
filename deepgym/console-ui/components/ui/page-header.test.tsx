import { afterEach, beforeEach, expect, test } from 'bun:test';
import { cleanup, phone, render } from '@/test/dom';
import { navigation } from '@/test/navigation';

// After the navigation mock: the header asks for the router.
const { PageHeader, PhoneBarActions } = await import('./page-header');

beforeEach(() => navigation.reset('/episodes/'));
afterEach(cleanup);

/** The classes of the element that holds the page's crumbs. */
const crumbs = () => document.querySelector('nav')?.parentElement?.className ?? '';

test('a top-level page with nothing else in its bar gives the row up on a phone, not its heading', async () => {
  await render(<PageHeader title="Episodes" description="Recorded trajectories." />);

  const heading = document.querySelector('h1');
  expect(heading?.textContent).toBe('Episodes');
  // The phone bar already names the page, so the row goes; the heading is outside it and stays.
  expect(heading?.nextElementSibling?.className).toContain('max-md:hidden');
  expect(heading?.closest('[class*="max-md:hidden"]')).toBeNull();
});

test('outside the app frame a top-level page with actions keeps its row on a phone, without the lone crumb', async () => {
  await render(<PageHeader title="Sandboxes" actions={<button type="button">Refresh</button>} />);

  expect(document.querySelector('h1')?.nextElementSibling?.className).not.toContain('max-md:hidden');
  expect(crumbs()).toContain('max-md:hidden');
});

/** A top-level page inside a stand-in for the app frame's phone bar; answers where its button is. */
async function inFrame() {
  const bar = document.body.appendChild(document.createElement('div'));
  await render(
    <PhoneBarActions value={bar}>
      <PageHeader title="Sandboxes" actions={<button type="button">Refresh</button>} />
    </PhoneBarActions>,
  );
  const row = document.querySelector('h1')?.nextElementSibling;
  return { row, inBar: bar.querySelector('button') !== null, inRow: row?.querySelector('button') != null };
}

test('on a phone the actions of a top-level page go into the bar above, and its row is given up', async () => {
  phone();
  const { row, inBar, inRow } = await inFrame();

  expect({ inBar, inRow }).toEqual({ inBar: true, inRow: false });
  expect(row?.className).toContain('max-md:hidden');
});

test('on a desktop the actions stay in the row of the page', async () => {
  const { inBar, inRow } = await inFrame();

  expect({ inBar, inRow }).toEqual({ inBar: false, inRow: true });
});

test('a detail page keeps its actions on a phone: the bar above is for top-level pages', async () => {
  phone();
  const bar = document.body.appendChild(document.createElement('div'));
  await render(
    <PhoneBarActions value={bar}>
      <PageHeader
        title="Batch run"
        breadcrumb={[{ label: 'Jobs', href: '/jobs/' }]}
        actions={<button type="button">Cancel</button>}
      />
    </PhoneBarActions>,
  );

  const row = document.querySelector('h1')?.nextElementSibling;
  expect(bar.querySelector('button')).toBeNull();
  expect(row?.querySelector('button')?.textContent).toBe('Cancel');
});

test('a detail page keeps its trail on a phone: the bar names only the section', async () => {
  await render(<PageHeader title="Batch run" breadcrumb={[{ label: 'Jobs', href: '/jobs/' }]} />);

  expect(document.querySelector('h1')?.nextElementSibling?.className).not.toContain('max-md:hidden');
  expect(crumbs()).not.toContain('max-md:hidden');
});
