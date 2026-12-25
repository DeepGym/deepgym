/**
 * The mechanical rules of DESIGN.md, checked over every first-party source file. The vendored
 * parts (components/base, components/affect) keep their upstream classes and are skipped.
 */
import { describe, expect, test } from 'bun:test';
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { PHASE_DEVELOPMENT_SERVER, PHASE_PRODUCTION_BUILD } from 'next/constants';
import nextConfig from '../next.config';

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

  test('a name in a table is a NameLine, never an element that repeats its text as its own title', () => {
    // Over whole files of tables (their columns, or a row header written by hand): such an element
    // often spans lines, and may carry a class or be a link.
    const repeated = /<(\w+)\s[^>]*?\btitle=\{([^}]+)\}[^>]*>\s*\{\2\}\s*<\/\1>/g;
    const tables = files.filter(({ lines }) => lines.some((line) => /ColumnDef<|scope="row"/.test(line)));
    const found = tables.flatMap(({ path, lines }) =>
      [...lines.join('\n').matchAll(repeated)].map((match) => `${path}: ${match[0].replace(/\s+/g, ' ')}`),
    );
    expect(found).toEqual([]);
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

  test("a button shows its label and icon at once: the part's entrance is switched off", () => {
    const part = readFileSync(join(ROOT, 'components/affect/button-clean.tsx'), 'utf8');
    const globals = readFileSync(join(ROOT, 'app/globals.css'), 'utf8');
    // The part starts both entrances once it is ready, which is on every first paint. When an update
    // of the part no longer does, the rule in globals.css goes, and this test with it.
    const entrances =
      /\.ui-buttonc\[data-ready\] \.ui-buttonc__(label|icon) \{\s*animation: ui-buttonc-\1-in /g;
    expect(part.match(entrances)).toHaveLength(2);
    const off =
      /button\.ui-buttonc\[data-ready\] :is\(\.ui-buttonc__label, \.ui-buttonc__icon\) \{\s*animation: none;/;
    expect(off.test(globals)).toBe(true);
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

/**
 * An effect whose callback is an expression, or is async, hands React whatever that returns, and
 * React calls a returned value as the cleanup. `scrollIntoView()` returns a promise in Chromium 153
 * and later, so closing the panel that called it from such an effect crashed the page. A callback
 * is safe with a block body, or as an expression that is a cleanup function or a `void`.
 */
const UNSAFE_EFFECT = /\buse\w*Effect\(\s*(?:async\b|\(\s*\)\s*=>(?!\s*(?:\{|void\b|\(\s*\)\s*=>)))/g;

describe('code rules', () => {
  test('AGENTS.md is written by hand: `next dev` adds nothing, and the build still warns', () => {
    const dev = nextConfig(PHASE_DEVELOPMENT_SERVER);
    expect([dev.agentRules, dev.experimental?.agentUpgrade]).toEqual([false, false]);
    expect(nextConfig(PHASE_PRODUCTION_BUILD).experimental).not.toHaveProperty('agentUpgrade');
    expect(readFileSync(join(ROOT, 'AGENTS.md'), 'utf8')).not.toContain('BEGIN:nextjs-');
  });

  test('the effect rule tells an unsafe callback from a safe one', () => {
    const unsafe = (code: string) => [...code.matchAll(UNSAFE_EFFECT)].length;
    expect(unsafe('useEffect(() => panel.current?.scrollIntoView(), []);')).toBe(1);
    expect(unsafe('useLayoutEffect(\n  () => node.focus(),\n  [node],\n);')).toBe(1);
    expect(unsafe('useEffect(async () => {\n  await load();\n}, []);')).toBe(1);
    expect(unsafe('useEffect(() => {\n  panel.current?.scrollIntoView();\n}, []);')).toBe(0);
    expect(unsafe('useEffect(() => () => clearTimeout(timer.current), []);')).toBe(0);
    expect(unsafe('useEffect(() => void reload(), [reload]);')).toBe(0);
    expect(unsafe('useEffect(fit, [text]);')).toBe(0);
  });

  test('an effect returns nothing but its cleanup: no expression or async callback', () => {
    const found = files.flatMap(({ path, lines }) => {
      // Over the whole file, since a long effect has its callback on a line of its own.
      const code = lines.join('\n');
      return [...code.matchAll(UNSAFE_EFFECT)].map(
        (match) => `${path}:${code.slice(0, match.index).split('\n').length}`,
      );
    });
    expect(found).toEqual([]);
  });
});
