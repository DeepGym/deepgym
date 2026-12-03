import { afterEach, expect, test } from 'bun:test';
import { cleanup, isNameLine, render } from '@/test/dom';
import { DataTable } from './data-table';
import { environmentColumn, nameWithDetails } from './name-column';

afterEach(cleanup);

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
