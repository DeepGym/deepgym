import { expect, test } from 'bun:test';
import { blocks, inlines, lineWords, plainText } from './markdown';

/** A list's items as plain text, each with the list under it. */
const items = (...texts: string[]) => texts.map((text) => ({ text, list: null }));

test('a text splits into headings, paragraphs, lists and fenced code, nothing dropped', () => {
  const source = [
    '# Coin Change',
    '',
    'Given coins and an amount,',
    'return the fewest coins.',
    '',
    '```python',
    'def coin_change(coins, amount):',
    '```',
    '- `coins`: denominations',
    '* `amount`: the target',
  ].join('\n');
  expect(blocks(source)).toEqual([
    { kind: 'heading', text: 'Coin Change' },
    { kind: 'paragraph', text: 'Given coins and an amount, return the fewest coins.' },
    { kind: 'code', text: 'def coin_change(coins, amount):' },
    { kind: 'list', ordered: false, items: items('`coins`: denominations', '`amount`: the target') },
  ]);
  expect(blocks('')).toEqual([]);
});

test('a table is its head and rows of cells; a pipe escaped in a cell is kept', () => {
  const source = ['**Orders**', '| Order | Total |', '|---|:---:|', '| 1 | `$5` |', '| a \\| b | |', 'Done.'];
  expect(blocks(source.join('\n'))).toEqual([
    { kind: 'paragraph', text: '**Orders**' },
    {
      kind: 'table',
      head: ['Order', 'Total'],
      rows: [
        ['1', '`$5`'],
        ['a | b', ''],
      ],
    },
    { kind: 'paragraph', text: 'Done.' },
  ]);
  // A line of pipes with no rule under it is a paragraph.
  expect(blocks('| a | b |\n| 1 | 2 |')).toEqual([{ kind: 'paragraph', text: '| a | b | | 1 | 2 |' }]);
});

test('a list is numbered or not, nests by indent, and takes the lines that go on its items', () => {
  const source = [
    '1. Read the orders',
    '   - from `orders.csv`',
    '     and the refunds',
    '   - then the invoices',
    '',
    '2. Write the totals',
    'After the list.',
  ].join('\n');
  expect(blocks(source)).toEqual([
    {
      kind: 'list',
      ordered: true,
      items: [
        {
          text: 'Read the orders',
          list: { ordered: false, items: items('from `orders.csv` and the refunds', 'then the invoices') },
        },
        { text: 'Write the totals', list: null },
      ],
    },
    { kind: 'paragraph', text: 'After the list.' },
  ]);
});

test('a line splits into text, code, strong, emphasis and links; anything else is text', () => {
  expect(inlines('Wrote **3** `orders` to [answer.json](/app/answer.json), *twice*.')).toEqual([
    { kind: 'text', text: 'Wrote ' },
    { kind: 'strong', text: '3' },
    { kind: 'text', text: ' ' },
    { kind: 'code', text: 'orders' },
    { kind: 'text', text: ' to ' },
    { kind: 'link', text: 'answer.json', href: '/app/answer.json' },
    { kind: 'text', text: ', ' },
    { kind: 'em', text: 'twice' },
    { kind: 'text', text: '.' },
  ]);
  // Stars that stand apart from words, or inside code, mark nothing.
  expect(inlines('2 * 3 * 4 and `**x**`')).toEqual([
    { kind: 'text', text: '2 * 3 * 4 and ' },
    { kind: 'code', text: '**x**' },
  ]);
  expect(inlines('')).toEqual([]);
});

test('a line reads as its words alone, marks inside marks too', () => {
  expect(plainText('**Done**: see [the `notes`](notes.md) and *orders*')).toBe(
    'Done: see the notes and orders',
  );
  expect(plainText('2 * 3 [a]')).toBe('2 * 3 [a]');
});

test('a line read as a title loses the heading or list marker it opens with, and its marks', () => {
  expect(lineWords('## Fix the **parser**')).toBe('Fix the parser');
  expect(lineWords('- Name: `Ada`')).toBe('Name: Ada');
  expect(lineWords('  2) Open [the file](a.md)')).toBe('Open the file');
  // No space after it: no heading, no list.
  expect(lineWords('#2 *3')).toBe('#2 *3');
});
