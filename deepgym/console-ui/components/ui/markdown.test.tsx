import { afterEach, expect, test } from 'bun:test';
import { cleanup, render } from '@/test/dom';
import { Markdown } from './markdown';

afterEach(cleanup);

const all = (selector: string) => [...document.querySelectorAll(selector)].map((found) => found.textContent);

test('a Markdown text reads as prose: lists nested, a table of cells, code and strong words', async () => {
  const source = [
    'Totals for **orders**:',
    '',
    '1. Read `orders.csv`',
    '   - then the refunds',
    '',
    '| Order | Total |',
    '|---|---|',
    '| 1 | **$5** |',
  ].join('\n');
  await render(<Markdown source={source} />);

  expect(all('p')).toEqual(['Totals for orders:']);
  expect(all('ol > li')).toEqual(['Read orders.csvthen the refunds']);
  expect(all('ol > li > ul > li')).toEqual(['then the refunds']);
  expect(all('th')).toEqual(['Order', 'Total']);
  expect(all('td')).toEqual(['1', '$5']);
  expect(all('code')).toEqual(['orders.csv']);
  // Strong words are in the type scale's medium weight, as every other emphasis of the app.
  expect(document.querySelector('strong')?.className).toBe('font-medium');
  // A wide table scrolls sideways in its own box instead of pushing the page out.
  expect(document.querySelector('table')?.parentElement?.className).toContain('overflow-x-auto');
});

test('a link to a web page opens in a new tab; a path in the sandbox is its words, the path on hover', async () => {
  await render(
    <Markdown source="See [the docs](https://shop.example/docs), [answer.json](/app/answer.json), [x](javascript:alert) and [y](javascript:void//https://shop.example)." />,
  );

  const links = [...document.querySelectorAll('a')];
  expect(links.map((link) => [link.textContent, link.getAttribute('href'), link.target, link.rel])).toEqual([
    ['the docs', 'https://shop.example/docs', '_blank', 'noreferrer'],
  ]);
  expect(document.querySelector('[title="/app/answer.json"]')?.textContent).toBe('answer.json');
  // A link opens only what its address starts with: a web address later in it opens nothing.
  expect(document.querySelector('[title="javascript:void//https://shop.example"]')?.textContent).toBe('y');
  expect(document.body.textContent).toBe('See the docs, answer.json, x and y.');
});

test('HTML in a text is text: it shows as written and never runs', async () => {
  const html = '<img src=x onerror="alert(1)"> and <script>alert(2)</script>';
  await render(<Markdown source={`Saw ${html} in **orders**.`} />);

  expect(document.querySelector('img, script')).toBeNull();
  expect(document.querySelector('p')?.textContent).toBe(`Saw ${html} in orders.`);
});

test('HTML in inline code and in a fenced block is text too: shown as written in its code', async () => {
  const html = '<img src=x onerror="alert(1)"> <script>alert(2)</script>';
  await render(<Markdown source={`Saw \`${html}\` here.\n\n\`\`\`\n${html}\n\`\`\``} />);

  expect(document.querySelector('img, script')).toBeNull();
  expect(all('code, pre')).toEqual([html, html]);
});
