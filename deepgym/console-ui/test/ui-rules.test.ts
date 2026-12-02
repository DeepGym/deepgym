/**
 * The mechanical rules of AGENTS.md, checked over every first-party source file. The vendored
 * kits (components/base, components/affect) keep their upstream classes and are skipped.
 */
import { describe, expect, test } from 'bun:test';
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

const ROOT = join(import.meta.dir, '..');
const SOURCES = ['app', 'components', 'lib'];
const VENDORED = ['components/base/', 'components/affect/'];

function sourceFiles(dir: string): string[] {
  return readdirSync(join(ROOT, dir), { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) return sourceFiles(path);
    return /\.tsx?$/.test(entry.name) && !/\.test\.tsx?$/.test(entry.name) ? [path] : [];
  });
}

const files = SOURCES.flatMap(sourceFiles)
  .filter((path) => !VENDORED.some((prefix) => path.startsWith(prefix)))
  .map((path) => ({ path, lines: readFileSync(join(ROOT, path), 'utf8').split('\n') }));

/** Every `path:line: text` where `pattern` matches. */
function violations(pattern: RegExp): string[] {
  return files.flatMap(({ path, lines }) =>
    lines.flatMap((line, index) => (pattern.test(line) ? [`${path}:${index + 1}: ${line.trim()}`] : [])),
  );
}

describe('ui rules (AGENTS.md)', () => {
  test('the sources are found', () => {
    expect(files.length).toBeGreaterThan(50);
  });

  test('type sizes come from the tokens, never text-[Npx]', () => {
    expect(violations(/\btext-\[\d/)).toEqual([]);
  });

  test('no raw hex colors in classes', () => {
    expect(violations(/\b(?:bg|text|border|from|via|to|fill|stroke|ring|shadow)-\[#/)).toEqual([]);
  });

  test('no dark: variants; the theme class swaps the tokens', () => {
    expect(violations(/\bdark:/)).toEqual([]);
  });

  test('labels are sentence case: no uppercase or wide tracking', () => {
    expect(violations(/\b(?:uppercase|tracking-wide|tracking-wider|tracking-widest)\b/)).toEqual([]);
  });

  test('radius stays on the scale (2xl, xl, lg, full): no 3xl, 2lg, md, sm or arbitrary radii', () => {
    expect(violations(/\brounded(?:-[setblr]{1,2})?-(?:3xl|2lg|md|sm|xs|\[)/)).toEqual([]);
  });

  test('selection is the hover surface, never an accent ring or gradient', () => {
    expect(violations(/\b(?:ring|ring-offset|from|via|to)-accent-/)).toEqual([]);
  });

  test('cards have neutral hairlines, never status-colored borders', () => {
    expect(violations(/\bborder-(?:status-|lime-|green-|rose-|red-|orange-|yellow-|amber-)/)).toEqual([]);
  });

  test('every type class names a defined token', () => {
    const typography = readFileSync(join(ROOT, 'styles/typography.css'), 'utf8');
    const globals = readFileSync(join(ROOT, 'app/globals.css'), 'utf8');
    const defined = new Set([
      ...[...typography.matchAll(/--text-([a-z0-9-]+):/g)].map((match) => match[1]),
      ...[...globals.matchAll(/@utility text-([a-z0-9-]+)/g)].map((match) => match[1]),
    ]);
    const used = files.flatMap(({ path, lines }) =>
      lines.flatMap((line, index) =>
        [...line.matchAll(/\btext-((?:title|body|caption|display|section)-[a-z0-9-]+)/g)]
          .filter((match) => !defined.has(match[1]))
          .map((match) => `${path}:${index + 1}: text-${match[1]}`),
      ),
    );
    expect(used).toEqual([]);
  });
});
