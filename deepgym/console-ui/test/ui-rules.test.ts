/**
 * The mechanical rules of DESIGN.md, checked over every first-party source file. The vendored
 * parts (components/base, components/affect) keep their upstream classes and are skipped.
 */
import { describe, expect, test } from 'bun:test';
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

const ROOT = join(import.meta.dir, '..');
const SOURCES = ['app', 'components', 'lib'];
const VENDORED = ['components/base/', 'components/affect/'];
/** The one place the 12px panel radius belongs: the inset panel of the frame. */
const FRAME = 'components/shell/app-shell.tsx';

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

/** Every `path:line: text` where `pattern` matches, in the files `where` keeps. */
function violations(pattern: RegExp, where: (path: string) => boolean = () => true): string[] {
  return files
    .filter(({ path }) => where(path))
    .flatMap(({ path, lines }) =>
      lines.flatMap((line, index) => (pattern.test(line) ? [`${path}:${index + 1}: ${line.trim()}`] : [])),
    );
}

describe('ui rules (DESIGN.md)', () => {
  test('the sources are found', () => {
    expect(files.length).toBeGreaterThan(50);
  });

  test('type sizes come from the tokens, never text-[Npx]', () => {
    expect(violations(/\btext-\[\d/)).toEqual([]);
  });

  test('no display type: the largest text is the 20px stat value', () => {
    expect(violations(/\b(?:text-(?:title|headline|display)-|font-display\b|font-wordmark\b)/)).toEqual([]);
  });

  test('the pixel face is the wordmark alone: every screen size shows the same mark', () => {
    expect(violations(/\bfont-pixel\b/, (path) => path !== 'components/shell/logo.tsx')).toEqual([]);
  });

  test('the browser tab has the mark: app/favicon.ico with a 16, a 32 and a 48px image', () => {
    const icon = readFileSync(join(ROOT, 'app/favicon.ico'));
    // An .ico starts with a 6 byte header (the image count last), then 16 bytes per image, width first.
    const widths = Array.from({ length: icon.readUInt16LE(4) }, (_, index) => icon[6 + 16 * index]);
    expect(widths.toSorted((a, b) => a - b)).toEqual([16, 32, 48]);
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

  test('radius stays on the scale (sm, md, lg, full): no 2xl, 3xl, xs or arbitrary radii', () => {
    expect(violations(/\brounded(?:-[setblr]{1,2})?-(?:[23]xl|2lg|xs|\[)/)).toEqual([]);
  });

  test('the 12px radius is the frame panel alone', () => {
    expect(violations(/\brounded(?:-[setblr]{1,2})?-xl\b/, (path) => path !== FRAME)).toEqual([]);
  });

  test('one accent: no accent steps, rings or gradients', () => {
    expect(violations(/-accent-\d|\b(?:ring|ring-offset|from|via|to)-accent\b/)).toEqual([]);
  });

  test('cards have neutral hairlines, never status-colored borders', () => {
    expect(
      violations(/\bborder-(?:status-|verdict-|lime-|green-|rose-|red-|orange-|yellow-|amber-)/),
    ).toEqual([]);
  });

  test('pages use the whole width: no fixed page column', () => {
    expect(
      violations(/\bmax-w-\[\d{4,}px\]|\bmax-w-(?:screen|[4-7]xl)\b/, (path) => /-page\.tsx$/.test(path)),
    ).toEqual([]);
  });

  test('a route sets only its page name as the tab title: the layout adds the product name', () => {
    expect(
      violations(
        /\btitle:\s*['"`][^'"`]*(?:DeepGym|Console)/i,
        (path) => path.startsWith('app/') && path !== 'app/layout.tsx',
      ),
    ).toEqual([]);
  });

  test('no notification stack and no checklist with a progress bar is vendored', () => {
    const banned = VENDORED.flatMap(sourceFiles).filter((path) =>
      /notification-stack|progress-tracker/.test(path),
    );
    expect(banned).toEqual([]);
  });

  test('a vendored part is in use: none is kept for a screen that does not exist yet', () => {
    const imported = new Set(
      files.flatMap(({ lines }) =>
        lines.flatMap((line) =>
          [...line.matchAll(/@\/components\/affect\/([\w-]+)/g)].map((match) => match[1]),
        ),
      ),
    );
    const unused = sourceFiles('components/affect')
      .map((path) => path.slice('components/affect/'.length).replace(/\.tsx?$/, ''))
      .filter((part) => !imported.has(part));
    expect(unused).toEqual([]);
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
        [...line.matchAll(/\btext-((?:body|caption|section|page|stat)-[a-z0-9-]+)/g)]
          .filter((match) => !defined.has(match[1]))
          .map((match) => `${path}:${index + 1}: text-${match[1]}`),
      ),
    );
    expect(used).toEqual([]);
  });
});
