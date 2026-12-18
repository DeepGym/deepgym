/** Codex's exec --json events, read into the rows of a session. */

import { count, type Fields, fields, list, text, without } from '@/lib/json-fields';
import type { JsonValue } from '@/lib/types';
import type { CallStatus, FileChange, Session, SessionEvent } from './session-types';

const STATUS = new Map<string, CallStatus>([
  ['in_progress', 'running'],
  ['completed', 'done'],
  ['failed', 'failed'],
]);

/** An ending that reports nothing about itself. */
const BARE = { text: null, turns: null, durationMs: null, costUsd: null, usage: null };

/** True when every value is a number: a turn's usage this page can show whole, count by count. */
const isCounts = (usage: Fields): usage is Record<string, number> =>
  Object.values(usage).every((value) => typeof value === 'number');

/**
 * `key` when the row has taken all `item` says under it: `read` is its value, or there is none.
 * Undefined when the value is of a kind the row could not read, so the field stays in `rest`.
 */
function takenKey(item: Fields, key: string, read: unknown): string | undefined {
  const unread = read === null && (item[key] ?? null) !== null;
  return unread ? undefined : key;
}

/** The files a file change names; null unless every entry is a path, a kind or none, and nothing else. */
function fileChanges(value: JsonValue | undefined): FileChange[] | null {
  const changes = list(value)?.map((change) => {
    const { path, kind = null, ...more } = fields(change) ?? {};
    return typeof path === 'string' &&
      (kind === null || typeof kind === 'string') &&
      Object.keys(more).length === 0
      ? { path, kind }
      : null;
  });
  return changes?.every((change) => change !== null) ? changes : null;
}

/** The row of one item; null when it is not an item this page knows. */
function itemRow(item: Fields): SessionEvent | null {
  const said = text(item.text);
  const command = text(item.command);
  const changes = fileChanges(item.changes);
  const sent = text(item.status);
  const status = sent === null ? null : (STATUS.get(sent) ?? sent);
  if (item.type === 'agent_message' && said !== null) return { kind: 'message', text: said };
  if (item.type === 'reasoning' && said !== null) return { kind: 'thinking', text: said };
  if (item.type === 'command_execution' && command !== null && status !== null) {
    const output = text(item.aggregated_output);
    const exitCode = count(item.exit_code);
    const rest = without(
      item,
      'id',
      'type',
      'command',
      'status',
      takenKey(item, 'aggregated_output', output),
      takenKey(item, 'exit_code', exitCode),
    );
    return { kind: 'command', name: item.type, rest, command, output, exitCode, status };
  }
  if (item.type === 'file_change' && changes !== null && status !== null) {
    const rest = without(item, 'id', 'type', 'changes', 'status');
    return {
      kind: 'edit',
      name: item.type,
      rest,
      changes,
      content: null,
      replacements: [],
      output: null,
      status,
    };
  }
  return null;
}

/** What an error says: its message when that is all it carries, else all of it as JSON. */
function errorLine(error: Fields | null): string | null {
  const message = text(error?.message);
  if (error === null || message === null) return null;
  return Object.keys(error).every((key) => key === 'message' || key === 'type')
    ? message
    : JSON.stringify(error);
}

/** An item's row: added when the item is first seen, then replaced by each newer state of it. */
function readItem(event: Fields, { rows, open }: Session): boolean {
  const item = fields(event.item);
  const row = item === null ? null : itemRow(item);
  if (row === null) return false;
  const id = text(item?.id) ?? '';
  const at = open.get(id);
  if (at === undefined) {
    if (id && event.type === 'item.started') open.set(id, rows.length);
    rows.push(row);
  } else {
    rows[at] = row;
    if (event.type === 'item.completed') open.delete(id);
  }
  return true;
}

/** Add the rows of one Codex event; false when it is not one in a shape this page knows. */
export function readCodexEvent(event: Fields, session: Session): boolean {
  const { rows } = session;
  switch (event.type) {
    case 'thread.started':
    case 'turn.started':
      return true;
    case 'item.started':
    case 'item.completed':
      return readItem(event, session);
    case 'turn.completed': {
      const usage = fields(event.usage);
      // The end line names every count. A usage that holds anything else is not picked through:
      // the event shows as it arrived.
      if (usage === null || !isCounts(usage)) return false;
      rows.push({ kind: 'end', ok: true, ...BARE, usage });
      return true;
    }
    case 'turn.failed': {
      const message = errorLine(fields(event.error));
      if (message === null) return false;
      // Codex reports an error, then fails the turn in the same words: they are said once.
      const said = message === rows.findLast((row) => row.kind === 'error')?.message;
      rows.push({ kind: 'end', ok: false, ...BARE, text: said ? null : message });
      return true;
    }
    case 'error': {
      const message = errorLine(event);
      if (message !== null) rows.push({ kind: 'error', message });
      return message !== null;
    }
    default:
      return false;
  }
}
