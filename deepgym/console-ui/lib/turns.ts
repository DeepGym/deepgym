/** A CLI run's turns as the trace page lists them: what each did in a line, its kind and how it failed. */

import type { CliTurn, JsonValue } from './types';

/** The kinds a turn can be picked out by and what each is called, in the order they are offered. */
export const TURN_KINDS = {
  message: 'Message',
  thinking: 'Thinking',
  command: 'Command',
  file: 'File',
  tool: 'Tool',
} as const;
type TurnKind = keyof typeof TURN_KINDS;

/** The tools that run a shell command: Claude Code's Bash and Codex's command item. */
const COMMANDS = new Set(['Bash', 'command_execution']);

/** How a call to each tool that reads or changes a file starts its line; the files follow. */
const FILE_VERBS: Partial<Record<string, string>> = {
  Read: 'Read',
  Write: 'Wrote',
  Edit: 'Edited',
  MultiEdit: 'Edited',
  NotebookEdit: 'Edited',
  file_change: 'Changed',
};

/** What a call was given under `key`, when it is text. */
function textAt(input: CliTurn['input'], key: string): string | null {
  const value = input?.[key];
  return typeof value === 'string' ? value : null;
}

/** The command a call ran, when it ran one. */
export const turnCommand = (turn: CliTurn): string | null =>
  turn.tool !== null && COMMANDS.has(turn.tool) ? textAt(turn.input, 'command') : null;

/** What kind of turn it is: a message (the final reply too), thinking, a command, a file or another tool. */
export function turnKind(turn: CliTurn): TurnKind {
  if (turn.kind === 'thought') return 'thinking';
  if (turn.kind !== 'call') return 'message';
  if (turnCommand(turn) !== null) return 'command';
  return turn.tool !== null && FILE_VERBS[turn.tool] ? 'file' : 'tool';
}

/** The first line of a text that says something. */
const firstLine = (text: string): string => text.trim().split('\n')[0].trim();

/** The path a change of a Codex file change names, when it names one. */
const changedPath = (change: JsonValue): string[] =>
  typeof change === 'object' && change !== null && !Array.isArray(change) && typeof change.path === 'string'
    ? [change.path]
    : [];

/** The files a call names, each by its last part: a file tool's path, or the paths a Codex file change lists. */
function callFiles({ input }: CliTurn): string[] {
  const path = textAt(input, 'file_path') ?? textAt(input, 'notebook_path');
  const changes = input?.changes;
  const paths = path !== null ? [path] : Array.isArray(changes) ? changes.flatMap(changedPath) : [];
  return paths.map((file) => file.split('/').findLast(Boolean) ?? file);
}

/** The first text a call was given, as a few words of what it was for (a pattern, a URL, a description). */
const firstText = (input: CliTurn['input']): string | null =>
  Object.values(input ?? {}).find(
    (value): value is string => typeof value === 'string' && value.trim() !== '',
  ) ?? null;

/**
 * What a turn did, as one line of plain words: "Said: ...", "Thought: ...", "Ran: ls", "Read
 * plan.json", "Called Grep: TODO", and "Final reply: ..." for the last. A line is the first of its
 * text; files are named by their last part.
 */
export function turnTitle(turn: CliTurn): string {
  if (turn.kind === 'said') return `Said: ${firstLine(turn.text)}`;
  if (turn.kind === 'thought') return `Thought: ${firstLine(turn.text)}`;
  if (turn.kind === 'reply') return `Final reply: ${firstLine(turn.text)}`;
  const tool = turn.tool ?? 'a tool';
  const command = turnCommand(turn);
  if (command !== null) return `Ran: ${firstLine(command)}`;
  const files = callFiles(turn);
  const verb = FILE_VERBS[tool];
  if (verb && files.length > 0) return `${verb} ${files.join(', ')}`;
  const detail = firstText(turn.input);
  return detail === null ? `Called ${tool}` : `Called ${tool}: ${firstLine(detail)}`;
}

/** Why a turn failed: a call the CLI said failed, by its exit code when it has one; null for any other. */
export function turnFailure(turn: CliTurn): string | null {
  if (!turn.failed) return null;
  return turn.exit_code ? `Exited with code ${turn.exit_code}` : 'The tool reported an error';
}

/** The positions of the turns that failed, in order. */
export const failedTurns = (turns: CliTurn[]): number[] =>
  turns.flatMap((turn, position) => (turn.failed ? [position] : []));
