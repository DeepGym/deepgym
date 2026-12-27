/** Claude Code's stream-json events, read into the rows of a session. */

import { count, type Fields, fields, list, text, without } from '@/lib/json-fields';
import type { JsonValue } from '@/lib/types';
import type { Replacement, Session, SessionEvent } from './session-types';

/** The tools that edit a file, as `cli_writes` in scanners/writes.py reads them. */
const EDIT_TOOLS = new Set(['Write', 'Edit', 'MultiEdit', 'NotebookEdit']);

/** The swaps a MultiEdit lists; null unless every entry is one swap and nothing else. */
function swaps(value: JsonValue | undefined): Replacement[] | null {
  const entries = list(value)?.map((entry) => {
    const edit = fields(entry);
    const before = text(edit?.old_string);
    const after = text(edit?.new_string);
    const exact = edit !== null && Object.keys(edit).length === 2;
    return exact && before !== null && after !== null ? { old: before, new: after } : null;
  });
  return entries?.every((entry) => entry !== null) ? entries : null;
}

/** The first of `keys` that `input` holds text under, with that text. */
function firstText(input: Fields, keys: string[]): { key: string; value: string } | null {
  for (const key of keys) {
    const value = text(input[key]);
    if (value !== null) return { key, value };
  }
  return null;
}

/**
 * A tool call before its answer: a command, a file edit, or any other tool. Each field of its
 * input goes into the row once: read into a field of its own, or kept as it is in `rest`.
 */
function toolCall(name: string, input: Fields): SessionEvent {
  const call = { name, output: null, status: 'running' } as const;
  const command = text(input.command);
  if (name === 'Bash' && command !== null) {
    return { ...call, kind: 'command', command, exitCode: null, rest: without(input, 'command') };
  }
  const path = firstText(input, ['file_path', 'notebook_path']);
  if (!EDIT_TOOLS.has(name) || path === null) return { ...call, kind: 'tool', rest: input };
  // The text written: a Write's content, or the cell source a NotebookEdit sets.
  const written = firstText(input, ['content', 'new_source']);
  const before = text(input.old_string);
  const after = text(input.new_string);
  const swap = before !== null && after !== null ? [{ old: before, new: after }] : null;
  const listed = swaps(input.edits);
  return {
    ...call,
    kind: 'edit',
    changes: [{ path: path.value, kind: null }],
    content: written?.value ?? null,
    replacements: [...(swap ?? []), ...(listed ?? [])],
    rest: without(
      input,
      path.key,
      written?.key,
      ...(swap ? ['old_string', 'new_string'] : []),
      listed ? 'edits' : undefined,
    ),
  };
}

/** A tool's answer as text: a string as it is, text blocks as lines, anything else as JSON so it stays visible. */
function answerText(content: JsonValue | undefined): string | null {
  if (content === undefined || content === null || typeof content === 'string') return content ?? null;
  if (!Array.isArray(content)) return JSON.stringify(content);
  return content
    .map((block) => {
      const part = fields(block);
      return (part?.type === 'text' ? text(part.text) : null) ?? JSON.stringify(block);
    })
    .join('\n');
}

/** A row for each thing the assistant said, thought or called; a block of another kind stays as it arrived. */
function readAssistant(blocks: JsonValue[], { rows, open }: Session): void {
  for (const block of blocks) {
    const part = fields(block) ?? {};
    const id = text(part.id);
    const name = text(part.name);
    const input = fields(part.input);
    const said = text(part.type === 'text' ? part.text : part.thinking);
    if ((part.type === 'text' || part.type === 'thinking') && said !== null) {
      rows.push({ kind: part.type === 'text' ? 'message' : 'thinking', text: said });
    } else if (part.type === 'tool_use' && id && name !== null && input !== null) {
      open.set(id, rows.length);
      rows.push(toolCall(name, input));
    } else rows.push({ kind: 'raw', value: block });
  }
}

/** Each tool answer joins the call it answers, by id; one that answers no open call stays as it arrived. */
function readAnswers(blocks: JsonValue[], { rows, open }: Session): void {
  for (const block of blocks) {
    const part = fields(block) ?? {};
    const id = text(part.tool_use_id) ?? '';
    const at = open.get(id);
    const call = at === undefined ? undefined : rows[at];
    if (part.type === 'tool_result' && at !== undefined && call && 'status' in call) {
      const status = part.is_error === true ? 'failed' : 'done';
      rows[at] = { ...call, output: answerText(part.content), status };
      open.delete(id);
    } else rows.push({ kind: 'raw', value: block });
  }
}

/**
 * A refusal Claude Code tells before the answer of the call it refused, which says the same: it goes
 * into that call's row. False when the call is not open, so the event stays as it arrived.
 */
function readRefusal(event: Fields, { rows, open }: Session): boolean {
  const at = open.get(text(event.tool_use_id) ?? '');
  const call = at === undefined ? undefined : rows[at];
  const message = text(event.message);
  if (at === undefined || !call || !('status' in call) || message === null) return false;
  rows[at] = { ...call, output: message, status: 'failed' };
  return true;
}

/**
 * The token counts of a result: each field at the top of its usage that holds a number, under the
 * CLI's own name for it. A Claude Code usage also holds parts that are no count (a service tier,
 * counts nested under a name of their own): those are left to the session trace.
 */
function tokenCounts(usage: Fields | null): Record<string, number> | null {
  if (usage === null) return null;
  const counted = Object.entries(usage).filter(
    (entry): entry is [string, number] => count(entry[1]) !== null,
  );
  return Object.fromEntries(counted);
}

/** The row that ends the session, from its result event; false when the event does not say how it ended. */
function readResult(event: Fields, rows: SessionEvent[]): boolean {
  const subtype = text(event.subtype);
  if (subtype === null) return false;
  const ok = subtype === 'success' && event.is_error !== true;
  // An error result names its reasons in `errors`, as agents/cli_events.py reads them; what
  // it has under `result` is said after them.
  const errors = list(event.errors)?.map((error) => text(error) ?? JSON.stringify(error)) ?? [];
  const last = [...errors, text(event.result)].filter(Boolean).join('\n') || (ok ? null : subtype);
  rows.push({
    kind: 'end',
    ok,
    text: last === rows.findLast((row) => row.kind === 'message')?.text ? null : last,
    turns: count(event.num_turns),
    durationMs: count(event.duration_ms),
    costUsd: count(event.total_cost_usd),
    usage: tokenCounts(fields(event.usage)),
  });
  return true;
}

/**
 * What Claude Code tells of its own work, by the subtype of a `system` event: a running estimate of
 * the tokens spent thinking, sent many times a turn, a redraw of its screen, and that a command, which
 * has a row of its own, starts or goes to the background.
 */
const BOOKKEEPING: ReadonlySet<unknown> = new Set([
  'thinking_tokens',
  'ui_invalidate',
  'task_started',
  'task_updated',
  'background_tasks_changed',
]);

/**
 * How a command ended. Its own row says so, unless it went to the background: then its answer came
 * before its end, and one that did not complete is told here.
 */
function readEnding(event: Fields, { rows, open }: Session): boolean {
  if (event.status === 'completed' || open.has(text(event.tool_use_id) ?? '')) return true;
  const summary = text(event.summary);
  if (summary !== null) rows.push({ kind: 'notice', text: summary });
  return summary !== null;
}

/** Add the rows of one Claude Code event; false when it is not one in a shape this page knows. */
export function readClaudeEvent(event: Fields, session: Session): boolean {
  const blocks = list(fields(event.message)?.content) ?? [];
  switch (event.type) {
    case 'system':
      if (BOOKKEEPING.has(event.subtype)) return true;
      if (event.subtype === 'task_notification') return readEnding(event, session);
      if (event.subtype === 'permission_denied') return readRefusal(event, session);
      if (event.subtype !== 'init') return false;
      session.rows.push({ kind: 'start', model: text(event.model) });
      return true;
    case 'assistant':
      readAssistant(blocks, session);
      // An event with no blocks says nothing this page can read: it is shown as it arrived.
      return blocks.length > 0;
    case 'user':
      readAnswers(blocks, session);
      return blocks.length > 0;
    case 'result':
      return readResult(event, session.rows);
    case 'tool_progress': // A long command still runs.
      return true;
    case 'rate_limit_event': // One that is reached, or near, stays visible.
      return fields(event.rate_limit_info)?.status === 'allowed';
    default:
      return false;
  }
}
