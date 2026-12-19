/**
 * Markdown as the pages show it: the parts task statements and model replies use. Headings, lists
 * (numbered or not, nested by indent), fenced code, tables and paragraphs, and inside them `code`,
 * **strong**, *emphasis* and [links](url). Anything else stays as plain text: nothing is dropped.
 */

/** A piece of a line: plain text, `code`, **strong**, *emphasis*, or a [link](href). */
export type Inline =
  | { kind: 'text'; text: string }
  | { kind: 'code'; text: string }
  | { kind: 'strong'; text: string }
  | { kind: 'em'; text: string }
  | { kind: 'link'; text: string; href: string };

/** A list, each item with the list indented under it, if any. */
export interface List {
  ordered: boolean;
  items: { text: string; list: List | null }[];
}

/** A block of a text: a heading, a list, fenced code, a table or a paragraph. */
type Block =
  | { kind: 'heading'; text: string }
  | ({ kind: 'list' } & List)
  | { kind: 'code'; text: string }
  | { kind: 'table'; head: string[]; rows: string[][] }
  | { kind: 'paragraph'; text: string };

/** A list item's line: its indent, its marker (`-`, `*`, `+`, `1.` or `1)`) and its text. */
const ITEM = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;
/** The line under a table's head: `|---|:---:|`. */
const TABLE_RULE = /^\s*\|(?:\s*:?-+:?\s*\|)+\s*$/;
/**
 * The marks inside a line: `code`, **strong**, *emphasis* with its stars against its words (so
 * `2 * 3 * 4` is none), and [text](href).
 */
const INLINE =
  /`([^`]+)`|\*\*(?=\S)(.+?)(?<=\S)\*\*|(?<![\w*])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![\w*])|\[([^\]]+)\]\(([^)\s]+)\)/g;

/** A table row's cells, trimmed: split at each `|` that is not escaped as `\|`, the outer ones left out. */
const cells = (row: string): string[] =>
  row
    .trim()
    .replace(/^\||\|$/g, '')
    .split(/(?<!\\)\|/)
    .map((cell) => cell.trim().replaceAll('\\|', '|'));

interface Item {
  indent: number;
  ordered: boolean;
  text: string;
}

/** Items in a list, nested by indent: one indented past the item before it starts a list under it. */
function nest(items: Item[]): List {
  const root: List = { ordered: items[0].ordered, items: [] };
  const open = [{ indent: items[0].indent, list: root }];
  for (const { indent, ordered, text } of items) {
    while (open.length > 1 && indent < open[open.length - 1].indent) open.pop();
    const top = open[open.length - 1];
    const parent = top.list.items.at(-1);
    if (indent > top.indent && parent) {
      parent.list ??= { ordered, items: [] };
      open.push({ indent, list: parent.list });
    }
    open[open.length - 1].list.items.push({ text, list: null });
  }
  return root;
}

/**
 * The items of the list that starts at `lines[start]`, and where it ends. An indented line that is
 * no item goes on the item before it, and a blank line between two items keeps them one list.
 */
function listAt(lines: string[], start: number): { items: Item[]; end: number } {
  const items: Item[] = [];
  let end = start;
  for (; end < lines.length; end++) {
    const item = ITEM.exec(lines[end]);
    const last = items.at(-1);
    if (item) items.push({ indent: item[1].length, ordered: /\d/.test(item[2]), text: item[3].trim() });
    else if (last && /^\s+\S/.test(lines[end])) last.text += ` ${lines[end].trim()}`;
    else if (lines[end].trim() !== '' || !ITEM.test(lines[end + 1] ?? '')) break;
  }
  return { items, end };
}

/** Split a Markdown text into its blocks (see the module's docstring); a paragraph's lines are joined. */
export function blocks(source: string): Block[] {
  const out: Block[] = [];
  const lines = source.replace(/\r\n?/g, '\n').split('\n');
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index];
    if (line.trimStart().startsWith('```')) {
      const code: string[] = [];
      for (index++; index < lines.length && !lines[index].trimStart().startsWith('```'); index++) {
        code.push(lines[index]);
      }
      out.push({ kind: 'code', text: code.join('\n') });
    } else if (/^#{1,6}\s/.test(line)) {
      out.push({ kind: 'heading', text: line.replace(/^#+\s+/, '') });
    } else if (line.trimStart().startsWith('|') && TABLE_RULE.test(lines[index + 1] ?? '')) {
      const rows: string[][] = [];
      for (index += 2; index < lines.length && lines[index].trimStart().startsWith('|'); index++) {
        rows.push(cells(lines[index]));
      }
      index--;
      out.push({ kind: 'table', head: cells(line), rows });
    } else if (ITEM.test(line)) {
      const { items, end } = listAt(lines, index);
      index = end - 1;
      out.push({ kind: 'list', ...nest(items) });
    } else if (line.trim()) {
      const last = out.at(-1);
      if (last?.kind === 'paragraph' && lines[index - 1]?.trim()) last.text += ` ${line.trim()}`;
      else out.push({ kind: 'paragraph', text: line.trim() });
    }
  }
  return out;
}

/** The pieces of a line (`INLINE`); the text of a strong, emphasis or link piece holds marks of its own. */
export function inlines(line: string): Inline[] {
  const out: Inline[] = [];
  let at = 0;
  for (const match of line.matchAll(INLINE)) {
    if (match.index > at) out.push({ kind: 'text', text: line.slice(at, match.index) });
    const [, code, strong, em, label, href] = match;
    if (code !== undefined) out.push({ kind: 'code', text: code });
    else if (strong !== undefined) out.push({ kind: 'strong', text: strong });
    else if (em !== undefined) out.push({ kind: 'em', text: em });
    else out.push({ kind: 'link', text: label, href });
    at = match.index + match[0].length;
  }
  if (at < line.length) out.push({ kind: 'text', text: line.slice(at) });
  return out;
}

/** A line of Markdown as its words alone, as a title shows it: "**Done**: see [notes](notes.md)" reads "Done: see notes". */
export const plainText = (line: string): string =>
  inlines(line)
    .map((piece) => (piece.kind === 'text' || piece.kind === 'code' ? piece.text : plainText(piece.text)))
    .join('');

/**
 * A line of Markdown as a one-line title: its words alone (`plainText`), without the heading
 * marks or list marker it opens with. "## Fix the **parser**" reads "Fix the parser".
 */
export const lineWords = (line: string): string =>
  plainText(ITEM.exec(line)?.[3] ?? line.replace(/^#{1,6}\s+/, ''));
