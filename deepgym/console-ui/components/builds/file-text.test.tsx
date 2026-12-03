/** The text of one file: colored where the code block knows the language, plain everywhere else. */

import { afterEach, expect, test } from 'bun:test';
import { cleanup, render } from '@/test/dom';
import { FileText } from './file-text';

afterEach(cleanup);

/** The words the code block colored: each sits in a span of its own inside a line's text. */
const colored = () => [...document.querySelectorAll('pre span span span')].map((word) => word.textContent);

test('a file is colored by its extension where the block knows the language, and plain where it does not', async () => {
  await render(<FileText path="envs/word_stats/verifier.py" text="return 1" />);
  expect(colored()).toEqual(['return', '1']);

  // A language the block does not know, and a file with no extension.
  for (const path of ['envs/word_stats/notes.rst', 'envs/word_stats/Makefile']) {
    cleanup();
    await render(<FileText path={path} text="return 1" />);
    expect(colored()).toEqual([]);
    expect(document.querySelector('pre')?.textContent).toContain('return 1');
  }
});

test('a file named by a word every object has is shown plain, not read as a language', async () => {
  // The block finds a language as a key of a plain object, where "constructor" and "__proto__"
  // find what every object has: without a guard the page stops at such a file.
  for (const path of [
    'constructor',
    'notes.constructor',
    'envs/word_stats/NOTES.Constructor',
    'notes.__proto__',
  ]) {
    await render(<FileText path={path} text="return 1" />);
    expect(colored()).toEqual([]);
    expect(document.querySelector('pre')?.textContent).toContain('return 1');
    cleanup();
  }
});
