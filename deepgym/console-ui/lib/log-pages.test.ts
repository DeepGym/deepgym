import { expect, test } from 'bun:test';
import { isLongLog, joinedSections, sectionPages, type TextPage, textPages } from './log-pages';

const section = (title: string, text: string) => ({ key: title, title, text });

/** `count` numbered lines of `length` characters. */
const lines = (count: number, length: number) =>
  Array.from({ length: count }, (_, nth) => `${nth + 1} `.padEnd(length, 'x')).join('\n');

/** What a page takes: its characters, and 50 more for each line. */
const size = ({ text, first, last }: TextPage) => text.length + 50 * (last - first + 1);

test.each([
  ['0.9 million characters', [lines(100, 9_000)], false],
  ['1.1 million characters', [lines(100, 11_000)], true],
  ['that in two sections', [lines(100, 5_500), lines(100, 5_500)], true],
  ['0.2 million characters in 30,000 lines', [lines(30_000, 6)], true],
  ['a progress bar that wrote its line 30,000 times', ['10%\r'.repeat(30_000)], true],
])('a log is long by its characters and by its lines: %s', (_log, texts, long) => {
  expect(isLongLog(texts.map((text, nth) => section(`text ${nth}`, text)))).toBe(long);
});

test.each([
  ['the lines of a test run', lines(20_000, 95)],
  [
    'events of every length',
    [300, 240_000, 9, 130_000, 700_000, 5, 90_000].map((n) => 'e'.repeat(n)).join('\n'),
  ],
  ['one line', 'x'.repeat(900_001)],
  ['a last line that ends', `${lines(20_000, 95)}\n`],
  ['blank lines', `begin${'\n'.repeat(60_000)}end`],
])('the pages of a long text are all of it, in order and at least half full: %s', (_kind, text) => {
  const pages = textPages(text);

  expect(pages.length).toBeGreaterThan(2);
  expect(pages.map((page) => page.text).join('') === text).toBe(true);
  let line = 1;
  for (const page of pages) {
    const ends = page.text.endsWith('\n');
    expect(page.first).toBe(line);
    expect(page.last).toBe(line + page.text.split('\n').length - (ends ? 2 : 1));
    line = ends ? page.last + 1 : page.last;
  }
  expect(Math.min(...pages.map(size))).toBeGreaterThanOrEqual(125_000);
  expect(Math.max(...pages.map(size))).toBeLessThanOrEqual(375_000);
});

test('a line is cut only where it is too long for its page, and never inside a character', () => {
  // The first 500 lines leave the 501st more than half a page; the emoji start at an odd place in it.
  const pages = textPages([lines(500, 100), `x${'\u{1f600}'.repeat(200_000)}`, 'the end'].join('\n'));

  expect(pages.map(({ first, last }) => [first, last])).toEqual([
    [1, 501],
    [501, 502],
  ]);
  expect(pages.every((page) => page.text.isWellFormed())).toBe(true);
});

test('every kind of line end is one, as in the code block', () => {
  const pages = textPages('1\r\n2\r3\n'.repeat(5_000));

  expect(pages.at(-1)?.last).toBe(15_000);
  expect(pages.map((page) => page.text).join('') === '1\n2\n3\n'.repeat(5_000)).toBe(true);
});

test('a text that fits is one page', () => {
  expect(textPages('one\ntwo')).toEqual([{ text: 'one\ntwo', first: 1, last: 2 }]);
});

test('what stands beside one long text stays on its page', () => {
  const run = [
    section('episode error', 'timed out'),
    section('final verifier output', lines(400, 100)),
    section('step 1 cli events', lines(4_000, 1_000)),
    section('step 1 observation metadata', '{}'),
  ];
  expect(sectionPages(run)).toEqual([run]);
});

test('more sections than a page takes are in pages, each section once and in order', () => {
  const sections = Array.from({ length: 90 }, (_, nth) =>
    section(`step ${nth + 1} step verifier`, lines(40, 1_000)),
  );
  const pages = sectionPages(sections);

  expect(pages.flat()).toEqual(sections);
  // 42,000 a section: eleven of them stay under half a million.
  expect(pages.map((page) => page.length)).toEqual([11, 11, 11, 11, 11, 11, 11, 11, 2]);
});

test('all sections in one text stand under their titles', () => {
  const text = joinedSections([
    section('episode error', 'timed out'),
    section('final verifier output', '0 of 3'),
  ]);
  expect(text).toBe('--- episode error ---\ntimed out\n\n--- final verifier output ---\n0 of 3');
});
