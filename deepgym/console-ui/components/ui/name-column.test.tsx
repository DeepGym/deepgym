import { afterEach, expect, test } from 'bun:test';
import { accountHider, keepAccountOffPage, pageAccount } from '@/lib/account';
import { cleanup, isNameLine, nameAccount, render } from '@/test/dom';
import { DataTable } from './data-table';
import { environmentColumn, NameLine, nameWithDetails } from './name-column';

afterEach(cleanup);

test('a name line hides the account before it splits the name into words, which the page filter reads apart', async () => {
  nameAccount('/Users/ann-lee', 'ann-lee');
  await render(<NameLine text="ghcr.io/ann-lee/gym and /Users/ann-lee/x" />);

  expect(document.body.textContent).toBe('ghcr.io/<user>/gym and ~/x');
});

test("a name line's tooltip hides the account too, though its text is marked as hidden already", async () => {
  nameAccount('/Users/ann', 'ann');
  const hide = accountHider(pageAccount());
  if (!hide) throw new Error('no account named');
  const stop = keepAccountOffPage(document.body, hide);
  const { rerender } = await render(<NameLine text="team_ann/ann-lee_gym in /Users/ann/x" />);
  const title = () => document.querySelector('[title]')?.getAttribute('title');
  const first = title();
  // A new name changes the attribute, which the filter hides as it changes.
  await rerender(<NameLine text="/Users/ann/y" />);
  const changed = title();
  stop();

  expect([first, changed]).toEqual(['team_ann/<user>-lee_gym in ~/x', '~/y']);
});

test('the shared name columns draw their names as name lines, so a narrow table shows them whole', async () => {
  const rows = [{ id: '1', environment: 'cyber/web_path_traversal_toy', name: 'desktop/notes' }];
  await render(
    <DataTable
      label="Names"
      data={rows}
      columns={[environmentColumn<(typeof rows)[number]>(), nameWithDetails('Name', () => 'details')]}
    />,
  );

  expect(isNameLine('cyber/web_path_traversal_toy')).toBe(true);
  expect(isNameLine('desktop/notes')).toBe(true);
  // A name wrapped to two lines keeps clear of the row's borders, as the cell of the other column does.
  const cells = [...document.querySelectorAll('tbody td, tbody th')].filter((cell) =>
    cell.querySelector('[title]'),
  );
  for (const cell of cells) expect(cell.className.split(' ')).toContain('@max-[40rem]:py-1.5');
});
