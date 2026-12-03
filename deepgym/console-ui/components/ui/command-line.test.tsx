import { afterEach, expect, test } from 'bun:test';
import { cleanup, render } from '@/test/dom';
import { CommandLine } from './command-line';

afterEach(cleanup);

const COMMAND = 'deepgym qa GYM --mutants --mode docker --approve --by "Your Name"';

// A browser may wrap a line after a hyphen, so a long command used to break inside a flag:
// `--` at the end of one line and `approve` on the next.
test('each argument is one piece, so a long command can wrap only between two of them', async () => {
  await render(<CommandLine text={COMMAND} />);

  const code = document.querySelector('code');
  expect([...(code?.children ?? [])].map((piece) => piece.textContent)).toEqual([
    'deepgym',
    'qa',
    'GYM',
    '--mutants',
    '--mode',
    'docker',
    '--approve',
    '--by',
    // The space inside the quotes is part of the argument, not a place to wrap.
    '"Your Name"',
  ]);
  // The pieces change where the line may break, never what a selection of it copies.
  expect(code?.textContent).toBe(COMMAND);
});

test('a quote that never closes and a run of spaces are kept as they were typed', async () => {
  const text = 'echo  "half  open';
  await render(<CommandLine text={text} />);

  const code = document.querySelector('code');
  expect([...(code?.children ?? [])].map((piece) => piece.textContent)).toEqual(['echo', '"half', 'open']);
  expect(code?.textContent).toBe(text);
});
