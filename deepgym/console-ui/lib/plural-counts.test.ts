/** Every count written beside a plural() is written by formatCount, so "1,234 of 1,500 runs" never reads "1234 of 1,500 runs". */

import { expect, test } from 'bun:test';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { Glob } from 'bun';

const ROOT = join(import.meta.dir, '..');

/** A value written as it is: a name, a field or a sum of them, with no call that could format it. */
const BARE = /^[\w.]+(\s*[-+]\s*[\w.]+)*$/;

/** Values written beside a plural() that are words, not counts. */
const WORDS = new Set([
  'agent.provider',
  'each',
  'episode.environment',
  'episode.id',
  'have',
  'hold',
  'label',
  'rest',
  'run.group_id',
  'subject',
  'taskset.id',
  'taskset.name',
  'trace.agent',
  'trace.id',
  'trace.verdict',
  'verdict',
]);

test('a value written within a line of a plural() is formatted, or is a word', () => {
  const bare: string[] = [];
  for (const path of new Glob('{app,components,lib}/**/*.{ts,tsx}').scanSync(ROOT)) {
    // Tests and the vendored parts write no counts for a reader.
    if (path.includes('.test.') || /^components\/(affect|base)\//.test(path)) continue;
    const lines = readFileSync(join(ROOT, path), 'utf8').split('\n');
    lines.forEach((line, index) => {
      if (!line.includes('plural(') || line.includes('export const plural')) return;
      const near = lines.slice(Math.max(0, index - 1), index + 2).join('\n');
      // `${value}` in a template and `{value}` in markup; a prop (`name={value}`) is not text.
      for (const [, value] of near.matchAll(/(?<!=)\$?\{([^{}]*)\}/g)) {
        const shown = value.trim();
        if (BARE.test(shown) && !WORDS.has(shown)) bare.push(`${path}:${index + 1} ${shown}`);
      }
    });
  }
  expect(bare).toEqual([]);
});
