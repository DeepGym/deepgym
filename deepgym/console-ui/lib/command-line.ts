/** A shell command in one line, for a step's title: the script inside any shell wrapper, by what it does. */

/** A shell run on a script given as its argument, as Codex wraps every command: `/bin/bash -lc "..."`. */
const WRAPPER = /^(?:\S*\/)?(?:ba|da|z)?sh\s+-l?c\s+(?=\S)/;
/**
 * One piece of a shell word, each starting where the last ended: '...' as written, "..." with its
 * escapes, an escaped character, or bare text, which stops at shell syntax (`;&|<>()`) and at a `$`
 * that opens a quote (`$'...'`).
 */
const PIECE = /'([^']*)'|"((?:[^"\\]|\\[\s\S])*)"|\\([\s\S])|((?:[^\s'"\\;&|<>()$]|\$(?!['"]))+)/gy;
/** The escapes double quotes undo: \\, \", \$, \` and an escaped line end, which joins two lines. */
const IN_DOUBLE = /\\([\\"$`\n])/g;
/**
 * An option that gives a program its code as the next word, when that word opens a quote: `-c "`
 * (`python3 -c`, `sh -c`, `psql -c`), `-e '` (`node -e`, `perl -e`, `mysql -e`), or a cluster that
 * ends in one (`-lc`, `-Ic`, `-ne`).
 */
const CODE_OPTION = /(?:^|\s)-[A-Za-z]*[ce]\s+(?=['"])/g;
/**
 * sqlite3 given its SQL as the word after its options and its database, when that word opens a
 * quote: `sqlite3 -header shop.db "`, `cd /srv && sqlite3 "my shop.db" '`.
 */
const SQL_WORD =
  /(?:^|[;&|(])\s*(?:\w+=\S*\s+)*(?:\S*\/)?sqlite3(?:\s+-\w+)*\s+(?:'[^']*'|"[^"]*"|[^\s'"-]\S*)\s+(?=['"])/g;
/** A heredoc a line opens, and the word that closes it: `<<'PY'`, `<<EOF`, `<<-"END"`. */
const HEREDOC = /<<-?\s*(['"]?)([A-Za-z_]\w*)\1/;
/** Programs that run the heredoc they read as code, so a line of it is a line that ran. */
const RUNS_CODE = /^(?:python[\d.]*|node|deno|bun|ruby|perl|php|(?:ba|da|z)?sh|psql|sqlite3|mysql)$/;
/** Of those, the database tools: a word after one names a database, and `-c` or `-e` gives it SQL. */
const DATABASE = /^(?:psql|sqlite3|mysql)$/;
/** A redirection written as one word, such as `2>&1` or `>out.txt`: it gives a program no code. */
const REDIRECT = /^\d*[<>&]/;
/** A line of a script that does nothing to name it by: blank, a comment, or an import. */
const SETUP = /^(?:$|#|\/\/|--|import\s|from\s+\S+\s+import\s)/;

/**
 * Whether the heredoc opened at `at` in `line` is code that ran: it is fed to a program that runs
 * what it reads (`RUNS_CODE`, the first word of its command past any `NAME=value`, without its
 * path), and nothing before it gives that program its code. A database tool gets it from `-c` or
 * `-e`; any other program from a word that is no option: a file, a module, or the code itself
 * (`-c 'ls'`). A `-` makes the heredoc the script, and the words after it its arguments. So
 * `python3 - <<'PY'`, `python3 - data.csv <<'PY'` and `psql shop <<SQL` run theirs, and
 * `python3 app.py <<EOF` and `bash -c 'cat > notes.md' <<EOF` read theirs as data.
 */
function runsHeredoc(line: string, at: number): boolean {
  const commands = line.slice(0, at).split(/&&|\|\||[;|]/);
  const words = (commands.at(-1) ?? '').trim().split(/\s+/);
  const start = words.findIndex((word) => !/^\w+=/.test(word));
  const path = words[start] ?? '';
  const program = path.slice(path.lastIndexOf('/') + 1);
  const givesCode = (word: string) => (DATABASE.test(program) ? /^-[ce]$/.test(word) : !word.startsWith('-'));
  const given = words.slice(start + 1).filter((word) => !REDIRECT.test(word));
  const stdin = given.indexOf('-');
  return RUNS_CODE.test(program) && !given.slice(0, stdin === -1 ? undefined : stdin).some(givesCode);
}

/** A piece of a shell word (`PIECE`) as it reads, its quotes and escapes undone. */
const unquoted = ([, single, double, escaped, bare]: RegExpMatchArray): string =>
  single ?? double?.replace(IN_DOUBLE, (_, char: string) => (char === '\n' ? '' : char)) ?? escaped ?? bare;

/** The shell word `text` is, its quotes undone; '' when it is more than one word or holds more shell. */
function onlyWord(text: string): string {
  const pieces = [...text.matchAll(PIECE)];
  const last = pieces.at(-1);
  if (text.slice(last ? last.index + last[0].length : 0).trim() !== '') return '';
  return pieces.map(unquoted).join('');
}

/**
 * The lines of the code a program was given in quotes after `-c` or `-e` (`CODE_OPTION`) or as
 * sqlite3's SQL (`SQL_WORD`), when the first line of `script` (`first`) opens that quote and the
 * code runs past it: `python3 -c "` and the script on the lines under it, up to its closing quote.
 * Null when the first line opens none. A quote after `-c` or `-e` holds code, whatever the program,
 * so no program is checked, unlike a heredoc's.
 */
function quotedCode(script: string, first: string): string[] | null {
  for (const option of [...first.matchAll(CODE_OPTION), ...first.matchAll(SQL_WORD)]) {
    const piece = new RegExp(PIECE.source, 'y');
    piece.lastIndex = option.index + option[0].length;
    const code = piece.exec(script);
    if (code && piece.lastIndex > first.length) return unquoted(code).split('\n');
  }
  return null;
}

/** The script a command runs: the one word after a shell wrapper when it ends the command, else the command. */
function script(command: string): string {
  const wrapper = WRAPPER.exec(command);
  return (wrapper && onlyWord(command.slice(wrapper[0].length))) || command;
}

/**
 * A command's script as its first line and, when that line starts code that runs past it, the
 * code's lines, trimmed: the code in quotes after `-c` or `-e` or sqlite3's SQL (`quotedCode`), or a heredoc that ran
 * as code (`runsHeredoc`). A heredoc of data, such as a file `cat` writes or the input of a script,
 * is not what ran, so it leaves the first line to name the command.
 */
function scriptParts(command: string): { first: string; code: string[] | null } {
  const whole = script(command).trim();
  const [first, ...rest] = whole.split('\n');
  const quoted = quotedCode(whole, first);
  if (quoted) return { first: first.trim(), code: quoted.map((line) => line.trim()) };
  const opener = HEREDOC.exec(first);
  if (!opener || !runsHeredoc(first, opener.index)) return { first: first.trim(), code: null };
  const lines = rest.map((line) => line.trim());
  const end = lines.indexOf(opener[2]);
  return { first: first.trim(), code: end === -1 ? lines : lines.slice(0, end) };
}

const doesSomething = (line: string): boolean => !SETUP.test(line);

/**
 * A command in one line: the first line of the script it runs, inside any shell wrapper. A first
 * line that starts code running past it, such as `python3 - <<'PY'` or `python3 -c "`, reads the
 * same step after step, and the second ends inside its quote, so the code's first line that does
 * something is named instead (`scriptParts`): not blank, a comment or an import, and past the lines
 * the code of the command before (`previous`) also started with, as when a model pastes the same
 * helpers into every script.
 */
export function commandLine(command: string, previous: string | null = null): string {
  const { first, code } = scriptParts(command);
  if (code === null) return first;
  const before = (previous === null ? null : scriptParts(previous).code) ?? [];
  const shared = Math.max(
    code.findIndex((line, at) => line !== before[at]),
    0,
  );
  return code.slice(shared).find(doesSomething) ?? code.find(doesSomething) ?? code.find(Boolean) ?? first;
}
