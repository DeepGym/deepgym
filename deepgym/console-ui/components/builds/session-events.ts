/** A recorded agent session as rows, folded from the stdout events of Claude Code or Codex. */

import { text } from '@/lib/json-fields';
import { readClaudeEvent } from './session-claude';
import { readCodexEvent } from './session-codex';
import type { Session, SessionEvent } from './session-types';
import type { RawEvent } from './types';

/**
 * The session as rows in reading order, from the stdout events of either CLI. A call is joined with
 * its answer by id. An event this page does not know or cannot read stays visible as a raw row.
 * The rows hold what the agent said and did: all a call was given and all that came back.
 *
 * The stream's own bookkeeping is not read into them; the session trace keeps every event whole.
 * That is: session, message and call ids, the tokens of each message, Claude Code's running
 * estimate of the tokens spent thinking (`thinking_tokens` events), its notices that it redraws
 * its own screen (`ui_invalidate` events), that a command starts, still runs, goes to the background
 * or has ended (`tool_progress` and the events on tasks), unless it failed in the background, a usage
 * limit that is not reached (`rate_limit_event`), why it refused a call beyond what it told the agent
 * (`permission_denied` events), the parent id on a subagent's events, the items in which
 * Codex names a call and nothing else (`tool_call`, `sub_agent_activity`), its calls about a helper
 * agent after the one that starts it, the copy of a tool's answer that Claude Code sends as fields
 * beside its text (`tool_use_result`), and what a
 * Claude Code result says besides how it ended, its words, its turns, its time, its cost and its
 * token counts (what its usage holds besides counts, the cost per model, the permissions it was
 * denied).
 */
export function sessionEvents(events: RawEvent[]): SessionEvent[] {
  const session: Session = { rows: [], open: new Map() };
  for (const event of events) {
    // The two CLIs share no event type, so at most one of them reads an event.
    if (readClaudeEvent(event, session) || readCodexEvent(event, session)) continue;
    // A line the CLI printed that was not JSON arrives as { stdout: line }.
    const line = Object.keys(event).length === 1 ? text(event.stdout) : null;
    session.rows.push(line === null ? { kind: 'raw', value: event } : { kind: 'stdout', text: line });
  }
  // Blank text says nothing, so it gets no row.
  return session.rows.filter((row) => !('text' in row) || row.kind === 'end' || row.text.trim() !== '');
}
