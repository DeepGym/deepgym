import { expect, test } from 'bun:test';
import { blocks } from './task-text';
import { preview } from './tasks-tab';

test('a task statement splits into headings, paragraphs, lists and fenced code, nothing dropped', () => {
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
    { kind: 'list', items: ['`coins`: denominations', '`amount`: the target'] },
  ]);
  expect(blocks('')).toEqual([]);
});

test('a task is previewed by the first line another task lacks, else by its first line', () => {
  const ada = 'Sign up with these details:\n- Name: Ada\n- Plan: Team';
  const bob = 'Sign up with these details:\n- Name: Bob\n- Plan: Team';
  expect(preview(ada, [ada, bob])).toBe('Name: Ada');
  expect(preview(bob, [ada, bob])).toBe('Name: Bob');
  expect(preview(ada, [ada])).toBe('Sign up with these details:');
});
