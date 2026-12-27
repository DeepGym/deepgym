/** The rows a recorded agent session is shown as, and what the fold that makes them keeps. */

import type { JsonValue } from '@/lib/types';

/**
 * running: started and not answered yet. done or failed: as the CLI reported the answer. Any other
 * word is a status of Codex's that this page has no reading for (declined), kept as sent.
 */
export type CallStatus = 'running' | 'done' | 'failed' | (string & {});

/** One file an edit names, and how it changed when the event says (Codex: add, update or delete). */
export interface FileChange {
  path: string;
  kind: string | null;
}

/** Text an edit swapped for other text. */
export interface Replacement {
  old: string;
  new: string;
}

/** What every call says: its name, what it was given, what came back and how far it got. */
interface Call {
  /** As the CLI names it: a Claude Code tool (Bash, Write, Read) or a Codex item type (command_execution). */
  name: string;
  /**
   * What the call carries besides the row's own fields, as it arrived: the rest of a Claude Code
   * tool's input (all of it for a tool this page has no view for), or of a Codex item. With the
   * row's own fields this is everything the call was given.
   */
  rest: Record<string, JsonValue>;
  /** What came back, whole: a command's output or a tool's answer; null when nothing has. */
  output: string | null;
  status: CallStatus;
}

/** One row of the session, in reading order. */
export type SessionEvent =
  | { kind: 'start'; model: string | null }
  | { kind: 'message'; text: string }
  | { kind: 'thinking'; text: string }
  | (Call & { kind: 'command'; command: string; exitCode: number | null })
  | (Call & { kind: 'edit'; changes: FileChange[]; content: string | null; replacements: Replacement[] })
  | (Call & { kind: 'tool' })
  /** A line beside the point: a notice of Codex's own, or that it started a helper agent. */
  | { kind: 'notice'; text: string }
  | { kind: 'error'; message: string }
  | {
      kind: 'end';
      /** False when the CLI said it ended in an error. */
      ok: boolean;
      /** The CLI's last words, unless the message before already says them. */
      text: string | null;
      turns: number | null;
      durationMs: number | null;
      costUsd: number | null;
      /**
       * The token counts the CLI reports for the session, under its own names for them: every count
       * of a Codex turn, and each one at the top of a Claude Code result's usage. Null when it reports none.
       */
      usage: Record<string, number> | null;
    }
  /** A line the CLI printed that was not JSON. */
  | { kind: 'stdout'; text: string }
  /** An event, or a part of one, that this page does not know or cannot read: named, all of it behind a fold. */
  | { kind: 'raw'; value: JsonValue };

/** The session so far, while its events are read one by one. */
export interface Session {
  rows: SessionEvent[];
  /** Where in `rows` each call or item still waiting for its answer is, by id. */
  open: Map<string, number>;
}
