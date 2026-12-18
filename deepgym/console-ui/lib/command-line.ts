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

/** The shell word `text` is, its quotes undone; '' when it is more than one word or holds more shell. */
function onlyWord(text: string): string {
  const pieces = [...text.matchAll(PIECE)];
  const last = pieces.at(-1);
  if (text.slice(last ? last.index + last[0].length : 0).trim() !== '') return '';
  return pieces
    .map(
      ([, single, double, escaped, bare]) =>
        single ??
        double?.replace(IN_DOUBLE, (_, char: string) => (char === '\n' ? '' : char)) ??
        escaped ??
        bare,
    )
    .join('');
}

/** The script a command runs: the one word after a shell wrapper when it ends the command, else the command. */
function script(command: string): string {
  const wrapper = WRAPPER.exec(command);
  return (wrapper && onlyWord(command.slice(wrapper[0].length))) || command;
}

/**
 * A command's script as its first line and, when that line opens a heredoc that ran as code
 * (`runsHeredoc`), the heredoc's lines, trimmed. A heredoc of data, such as a file `cat` writes or
 * the input of a script, is not what ran, so it leaves the first line to name the command.
 */
function scriptParts(command: string): { first: string; heredoc: string[] | null } {
  const [first, ...rest] = script(command).trim().split('\n');
  const opener = HEREDOC.exec(first);
  if (!opener || !runsHeredoc(first, opener.index)) return { first: first.trim(), heredoc: null };
  const lines = rest.map((line) => line.trim());
  const end = lines.indexOf(opener[2]);
  return { first: first.trim(), heredoc: end === -1 ? lines : lines.slice(0, end) };
}

const doesSomething = (line: string): boolean => !SETUP.test(line);

/**
 * A command in one line: the first line of the script it runs, inside any shell wrapper. A first
 * line that feeds a heredoc to a program that runs it, such as `python3 - <<'PY'`, reads the same
 * step after step, so the heredoc's first line that does something is named instead: not blank, a
 * comment or an import, and past the lines the heredoc of the command before (`previous`) also
 * started with, as when a model pastes the same helpers into every script.
 */
export function commandLine(command: string, previous: string | null = null): string {
  const { first, heredoc } = scriptParts(command);
  if (heredoc === null) return first;
  const before = (previous === null ? null : scriptParts(previous).heredoc) ?? [];
  const shared = Math.max(
    heredoc.findIndex((line, at) => line !== before[at]),
    0,
  );
  return heredoc.slice(shared).find(doesSomething) ?? heredoc.find(doesSomething) ?? first;
}
