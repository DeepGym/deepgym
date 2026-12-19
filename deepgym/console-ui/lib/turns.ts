/** A CLI run's turns as the trace page lists them: what each did in a line, its kind and how it failed. */

import { commandLine } from './command-line';
import { exitSummary } from './exit-summary';
import { firstLine, sentenceWords } from './format';
import { plainText } from './markdown';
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

/** A Codex item's type, which is how Codex names a call: `command_execution`, `file_change`. */
const ITEM_TYPE = /^[a-z]+(?:_[a-z]+)+$/;

/**
 * The name a call's tool goes by on the page: a Claude Code tool's own (Bash, Read), and a Codex
 * item's type in words ("Command execution", "File change").
 */
export const toolName = (tool: string): string => (ITEM_TYPE.test(tool) ? sentenceWords(tool) : tool);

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
 * text, a message's without its Markdown marks (`plainText`); files are named by their last part. A command is named by what ran, never by what the
 * model said it was for (`turnPurpose`): the line of its script that does something, next to the
 * command the run ran before it (`previous`, see `commandLine`).
 */
function turnTitle(turn: CliTurn, previous: string | null): string {
  if (turn.kind === 'said') return `Said: ${plainText(firstLine(turn.text))}`;
  if (turn.kind === 'thought') return `Thought: ${firstLine(turn.text)}`;
  if (turn.kind === 'reply') return `Final reply: ${plainText(firstLine(turn.text))}`;
  const tool = turn.tool ?? 'a tool';
  const command = turnCommand(turn);
  if (command !== null) return `Ran: ${commandLine(command, previous)}`;
  const files = callFiles(turn);
  const verb = FILE_VERBS[tool];
  if (verb && files.length > 0) return `${verb} ${files.join(', ')}`;
  const detail = firstText(turn.input);
  return detail === null ? `Called ${tool}` : `Called ${tool}: ${firstLine(detail)}`;
}

/** What each turn of a run did, in a line (`turnTitle`), each command named next to the one before it. */
export function turnTitles(turns: CliTurn[]): string[] {
  let previous: string | null = null;
  return turns.map((turn) => {
    const title = turnTitle(turn, previous);
    previous = turnCommand(turn) ?? previous;
    return title;
  });
}

/**
 * What the model said a command was for, in a line: a Claude Code `Bash` call's `description`.
 * Its own words, which need not match what ran, so the list shows them under the command's title
 * and never as it. Null for any other turn, or a call that gave none.
 */
export function turnPurpose(turn: CliTurn): string | null {
  const purpose = turnCommand(turn) === null ? null : textAt(turn.input, 'description')?.trim();
  return purpose ? firstLine(purpose) : null;
}

/** How Claude Code wraps a tool's error: `<tool_use_error>File does not exist.</tool_use_error>`. */
const ERROR_TAG = /<\/?tool_use_error>/g;

/** What a call answered, without the tags Claude Code wraps a tool's error in. */
const answer = (turn: CliTurn): string => (turn.output ?? '').replace(ERROR_TAG, '');

/**
 * How Claude Code's WebFetch fails when it cannot reach the check it runs on a host before it
 * fetches, which is what it gets in a sandbox with no network: "Unable to verify if domain
 * example.com is safe to fetch. This may be due to network restrictions ...".
 */
const UNCHECKED_HOST = /^Unable to verify if domain \S+ is safe to fetch\./;

/** A web lookup the sandbox blocked: a WebFetch call that failed because the host could not be checked. */
const blockedLookup = (turn: CliTurn): boolean =>
  turn.failed && turn.tool === 'WebFetch' && UNCHECKED_HOST.test(answer(turn));

/**
 * Why a call failed: it did not run, or it answered with an error and no exit code, such as a file
 * it could not read. Its own words, the first line of its answer, or "The tool reported an error"
 * when it answered nothing. Null for any other turn, and for the calls that end in the neutral tone
 * (`turnNeutralEnding`): a command that exited with a code other than 0, and a web lookup the
 * sandbox blocked.
 */
export function turnFailure(turn: CliTurn): string | null {
  if (!turn.failed || turn.exit_code || blockedLookup(turn)) return null;
  return firstLine(answer(turn)) || 'The tool reported an error';
}

/** A command that exited with a code other than 0, in plain words (`exitSummary`); null for any other turn. */
export const turnExit = (turn: CliTurn): string | null =>
  turn.exit_code ? exitSummary(turn.exit_code, turn.output) : null;

/**
 * How a call ended that did not fail and did not go through either, in the neutral tone: a command
 * that exited with a code other than 0 (`turnExit`), since it ran, or a web lookup the sandbox
 * blocked, which never reached the network. Null for any other turn.
 */
export const turnNeutralEnding = (turn: CliTurn): string | null =>
  turnExit(turn) ?? (blockedLookup(turn) ? 'Blocked\nNo network in the sandbox' : null);
