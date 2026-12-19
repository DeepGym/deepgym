/** A CLI agent's trace as the server sends it: one step holding the session, and its turns. */

import type { CliTurn, TraceDetail } from '@/lib/types';
import { action, detail, step } from './traces';

/** The command line the step recorded: what the page keeps to the Info tab. */
export const CLI_COMMAND =
  "claude --print --verbose --output-format stream-json --model claude-x -- 'Back up the shop'";

const said = (kind: CliTurn['kind'], text: string): CliTurn => ({
  kind,
  text,
  tool: null,
  input: null,
  output: null,
  returned: false,
  failed: false,
  exit_code: null,
});

export const call = (tool: string, input: CliTurn['input'], fields: Partial<CliTurn> = {}): CliTurn => ({
  ...said('call', ''),
  tool,
  input,
  output: 'ok',
  returned: true,
  ...fields,
});

/** A run's turns: thinking, a message, a file read, a command that failed, and the final reply. */
export const TURNS: CliTurn[] = [
  said('thought', 'Check the plan first.\nIt names three tables.'),
  said('said', 'I will read the plan.'),
  call('Read', { file_path: '/work/data/plan.json' }, { output: '{"rows": 3}' }),
  call('Bash', { command: 'sqlite3 shop.db ".tables"' }, { output: 'Error: no such file', failed: true }),
  said('reply', 'Backup taken, plan applied.'),
];

/**
 * What Claude Code's WebFetch answers in a sandbox with no network, in short: it cannot reach the
 * check it runs on a host before it fetches from it.
 */
export const NO_NETWORK =
  'Unable to verify if domain shop.example is safe to fetch. This may be due to network restrictions.';

/**
 * A Claude Code Bash call's input as its stream-json `tool_use` block gives it, and so the turn
 * (tests/test_cli_turns.py reads the same events): a heredoc script, and what it is for.
 */
export const CLAUDE_SCRIPT = {
  command: `cd /app; python3 -I - <<'EOF'
import sqlite3
con = sqlite3.connect('shop.db')
for (name,) in con.execute("select name from sqlite_master where type = 'table'"):
    print(name, con.execute(f'select count(*) from {name}').fetchone()[0])
EOF`,
  description: 'List the tables with their row counts',
};

/** A Codex command as its `command_execution` item gives it: the script inside `/bin/bash -lc "..."`. */
export const CODEX_SCRIPT = String.raw`/bin/bash -lc "python3 - <<'PY'
import json
from pathlib import Path

orders = json.loads(Path('orders.json').read_text())
print(f\"{len(orders)} orders\")
PY"`;

/** The trace of a Claude Code run with `turns` (TURNS unless given), listed as that many steps. */
export const cliDetail = (turns: CliTurn[] = TURNS): TraceDetail => ({
  ...detail('cli', { agent: 'claude-code', model: 'claude-x', steps: turns.length }, [
    step(1, { action: action({ action_type: 'cli', content: CLI_COMMAND }) }),
  ]),
  cli_turns: turns,
});
