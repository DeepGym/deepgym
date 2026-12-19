import { expect, test } from 'bun:test';
import { CLAUDE_SCRIPT, CODEX_SCRIPT } from '@/test/cli-turns';
import { commandLine } from './command-line';

test('a command a shell runs, as Codex runs each one, is named by the script inside, unquoted', () => {
  expect(commandLine(`/bin/bash -lc 'sqlite3 shop.db ".tables"'`)).toBe('sqlite3 shop.db ".tables"');
  expect(commandLine(String.raw`/bin/bash -lc "grep -n \"total\" app.py | head -n 5"`)).toBe(
    'grep -n "total" app.py | head -n 5',
  );
  expect(commandLine(String.raw`/bin/bash -lc "echo \$HOME \\ \`date\`"`)).toBe('echo $HOME \\ `date`');
  expect(commandLine(`/bin/bash -lc 'echo '"'"'hi'"'"''`)).toBe("echo 'hi'");
  expect(commandLine('/bin/bash -lc "make \\\n  build"')).toBe('make   build');
  expect(commandLine('/bin/bash -lc ls')).toBe('ls');
  expect(commandLine('/usr/bin/zsh -c "make test"')).toBe('make test');
  // Anything else is named by its first line, as it is.
  expect(commandLine('cd /app && make test\nmake lint')).toBe('cd /app && make test');
  expect(commandLine('bashful -lc ls')).toBe('bashful -lc ls');
  // A wrapper only starts a command: one inside another command, quoted or not, stays as it is.
  expect(commandLine('cd /app && bash -lc "make test"')).toBe('cd /app && bash -lc "make test"');
  expect(commandLine('watch "sh -c ls"')).toBe('watch "sh -c ls"');
});

test('a wrapper is taken off only when its script ends the command, so no shell after it is hidden', () => {
  const kept = [
    "bash -c 'make test' && rm -rf dist",
    "bash -c 'cd /app'&&rm -rf dist",
    "bash -c 'cd /app'&&make",
    'bash -c ls;pwd',
    'sh -c ls|head',
    'sh -c ls>out.txt',
    'sh -c ls<in.txt',
    'sh -c (ls)',
    String.raw`bash -c $'echo a\nls'`,
    // The words after a script are its $0 and arguments: the script alone would hide them.
    "/bin/bash -lc 'echo $0' worker",
    "/bin/bash -lc ''",
  ];
  expect(kept.map((command) => commandLine(command))).toEqual(kept);
  // A $ that opens no quote is bare text like any other.
  expect(commandLine('/bin/bash -lc echo$HOME')).toBe('echo$HOME');
});

test('a heredoc a program runs is named by its first line that does something, not by the line that opens it', () => {
  expect(commandLine(CODEX_SCRIPT)).toBe("orders = json.loads(Path('orders.json').read_text())");
  expect(commandLine(CLAUDE_SCRIPT.command)).toBe("con = sqlite3.connect('shop.db')");
  expect(commandLine("python3 - <<'PY'\n\n  # rows\nimport json\nfrom os import path\nprint(1)\nPY")).toBe(
    'print(1)',
  );
  expect(commandLine("node <<'JS'\n// setup\nconsole.log(1)\nJS")).toBe('console.log(1)');
  expect(commandLine('psql shop <<-"SQL"\n\t-- count\n\tselect count(*) from orders;\n\tSQL')).toBe(
    'select count(*) from orders;',
  );
  // Fed to it with settings before it or by its whole path, and after other commands.
  expect(commandLine("PYTHONPATH=src /usr/bin/python3.12 - <<'PY'\nprint(2)\nPY")).toBe('print(2)');
  expect(commandLine("cd /app && bash <<'SH'\nmake test\nSH")).toBe('make test');
  // Options that give no code (bash's -e stops at an error), a database to run it on, a
  // redirection and the arguments of a script read from the heredoc leave it the code.
  expect(commandLine("bash -e <<'SH'\nmake test\nSH")).toBe('make test');
  expect(commandLine("sqlite3 -readonly shop.db <<'SQL'\nselect 1;\nSQL")).toBe('select 1;');
  expect(commandLine("bash 2>/dev/null <<'SH'\nmake lint\nSH")).toBe('make lint');
  expect(commandLine('python3 - orders.csv "$@" <<\'PY\'\nprint(5)\nPY')).toBe('print(5)');
  // The heredoc ends at its word; one of setup alone is named by its first line, and an empty one
  // keeps its opener.
  expect(commandLine("python3 - <<'PY'\nimport sys; print(sys.version)\nPY")).toBe(
    'import sys; print(sys.version)',
  );
  expect(commandLine("python3 - <<'EOF'\n\nEOF\nprint(3)")).toBe("python3 - <<'EOF'");
});

test('code given in quotes after -c or -e that runs past the first line is named as a heredoc is', () => {
  expect(
    commandLine('python3 -c "\nimport json\nrows = json.load(open(\'orders.json\'))\nprint(len(rows))\n"'),
  ).toBe("rows = json.load(open('orders.json'))");
  // After other commands and options, with more shell after its closing quote.
  expect(commandLine("cd /tmp/work && python3 -I -W error -c '\nprint(1)\n' 2>&1 | tail -3")).toBe(
    'print(1)',
  );
  // Code that starts on the first line, -e, an option cluster that ends in c, and SQL.
  expect(commandLine('python3 -c "import sys\nprint(sys.argv)" shop')).toBe('print(sys.argv)');
  expect(commandLine("node -e '\nconsole.log(process.version)\n'")).toBe('console.log(process.version)');
  expect(commandLine("sh -ec '\ncd /srv/shop\nmake test\n'")).toBe('cd /srv/shop');
  expect(commandLine('psql shop -c "\n-- count\nselect count(*) from orders;\n"')).toBe(
    'select count(*) from orders;',
  );
  // Inside the shell Codex runs every command in, its quotes undone.
  expect(commandLine(`/bin/bash -lc "python3 -c \\"\nprint(2)\n\\""`)).toBe('print(2)');
  // Code of setup alone is named by its first line, never by the line that ends in its quote.
  expect(commandLine('python3 -c "\nimport sys; print(sys.version)\n"')).toBe(
    'import sys; print(sys.version)',
  );
  // The same helpers as the command before: named by the first line that differs.
  const run = (work: string) => `python3 -c "\nimport sqlite3\ncon = sqlite3.connect('shop.db')\n${work}\n"`;
  expect(commandLine(run('print(2)'), run('print(1)'))).toBe('print(2)');
  // sqlite3 is given its SQL as the word after its database, behind any options or other commands.
  expect(commandLine('sqlite3 -readonly -header shop.db "\nSELECT name, total\nFROM orders;\n"')).toBe(
    'SELECT name, total',
  );
  expect(
    commandLine('cd /srv && /usr/bin/sqlite3 "my shop.db" \'\n-- totals\nSELECT sum(total) FROM orders;\n\''),
  ).toBe('SELECT sum(total) FROM orders;');
  expect(commandLine('sqlite3 shop.db "SELECT 1" | head; sqlite3 -csv shop.db "\nSELECT 2;\n"')).toBe(
    'SELECT 2;',
  );
  // A variable set for sqlite3 alone, and sqlite3 inside `$(...)`, give it its SQL the same way.
  expect(commandLine('TZ=UTC sqlite3 shop.db "\nSELECT date(\'now\');\n"')).toBe("SELECT date('now');");
  expect(commandLine('count=$(sqlite3 shop.db "\nSELECT count(*) FROM orders;\n")')).toBe(
    'SELECT count(*) FROM orders;',
  );
  // SQL that closes on its first line, and a word that is no database's SQL, leave that line.
  expect(commandLine('sqlite3 shop.db "SELECT 1"\nls')).toBe('sqlite3 shop.db "SELECT 1"');
  expect(commandLine('echo sqlite3 shop.db "\nhello\n"')).toBe('echo sqlite3 shop.db "');
  // A message after another option is no code: a commit is named by its command, not its message.
  expect(commandLine('git commit -m "Fix the invoice totals\n\nThey were off by one."')).toBe(
    'git commit -m "Fix the invoice totals',
  );
  // Code that closes on its first line, and a quote that never closes, leave that line.
  expect(commandLine('python3 -c "print(1)"\nls')).toBe('python3 -c "print(1)"');
  expect(commandLine('python3 -c "\nprint(1)')).toBe('python3 -c "');
});

test('a heredoc of data, written to a file or handed to a tool, did not run: its opener names the command', () => {
  const data = [
    "cat > config.yaml <<'EOF'\nname: shop\nEOF",
    "cat <<'EOF' > run.sh\nrm -rf build\nEOF",
    "tee answer.txt <<'EOF'\n42\nEOF",
    'tr a-z A-Z <<-"END"\n\tlower\n\tEND',
    "git commit -F - <<'EOF'\nFix the parser\nEOF",
    "apply_patch <<'EOF'\n*** Begin Patch\nEOF",
    "python3 -c 'print(1)' && cat > notes.md <<'EOF'\nUse the new API\nEOF",
    // A program given its code before the heredoc, by a file or an option, reads it as input.
    "python3 app.py <<'EOF'\nalice\nEOF",
    "node server.js <<'EOF'\nhello\nEOF",
    "bash install.sh <<'EOF'\ny\nEOF",
    'python3 -m json.tool <<\'EOF\'\n{"total": 3}\nEOF',
    "bash -c 'cat > notes.md' <<'EOF'\nUse the new API\nEOF",
    "ruby -e 'puts STDIN.read' <<'EOF'\nhello\nEOF",
    "perl -ne 'print if /a/' <<'EOF'\nalice\nEOF",
    "node -p 'process.version' <<'EOF'\nhello\nEOF",
    // A database tool given its SQL by -c or -e.
    "psql -c 'select 1' <<'SQL'\nselect 2;\nSQL",
    "mysql -e 'select 1' shop <<'SQL'\nselect 2;\nSQL",
    // In code given by -c, `1 << shift` is a shift, not a heredoc: the first line names the command.
    "python3 -c 'print(1 << shift)'\nls",
  ];
  expect(data.map((command) => commandLine(command))).toEqual(data.map((command) => command.split('\n')[0]));
});

test('a heredoc that starts as the command before it did is named by its first line that differs', () => {
  const helpers =
    "import sqlite3\ncon = sqlite3.connect('shop.db')\ndef q(sql): return con.execute(sql).fetchall()";
  const script = (work: string) => `/bin/bash -lc "python3 - <<'PY'\n${helpers}\n${work}\nPY"`;
  expect(commandLine(script("print(q('select 2'))"), script("print(q('select 1'))"))).toBe(
    "print(q('select 2'))",
  );
  // A line it adds that does nothing is passed over; past it, the next one that does something.
  expect(commandLine(script("import json\nprint(q('select 3'))"), script('pass'))).toBe(
    "print(q('select 3'))",
  );
  // One whose new lines do nothing is named by its first line that does.
  expect(commandLine(script('import json'), script('pass'))).toBe("con = sqlite3.connect('shop.db')");
  // The same script again, one after a command with no heredoc, or one that only drops lines.
  const alone = "con = sqlite3.connect('shop.db')";
  expect(commandLine(script('pass'), script('pass'))).toBe(alone);
  expect(commandLine(script('pass'), 'ls')).toBe(alone);
  expect(commandLine(script('pass'), script("pass\nprint('more')"))).toBe(alone);
});
