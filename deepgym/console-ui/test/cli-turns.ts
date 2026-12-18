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

/** The trace of a Claude Code run with `turns` (TURNS unless given), listed as that many steps. */
export const cliDetail = (turns: CliTurn[] = TURNS): TraceDetail => ({
  ...detail('cli', { agent: 'claude-code', model: 'claude-x', steps: turns.length }, [
    step(1, { action: action({ action_type: 'cli', content: CLI_COMMAND }) }),
  ]),
  cli_turns: turns,
});
