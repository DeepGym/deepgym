/**
 * Builders for what a coding agent's CLI session holds: the events of Claude Code and Codex, and
 * the commands and command output inside them.
 */

import type { RawEvent } from '@/components/builds/types';
import type { JsonValue } from '@/lib/types';

/** Claude Code stream-json: one message of the assistant, holding these content blocks. */
export const assistant = (...content: JsonValue[]): RawEvent => ({
  type: 'assistant',
  message: { role: 'assistant', content },
});

/** Claude Code stream-json: one text block of the assistant. */
export const said = (text: string): RawEvent => assistant({ type: 'text', text });

/** Claude Code stream-json: one tool call. */
export const called = (id: string, name: string, input: Record<string, JsonValue>): RawEvent =>
  assistant({ type: 'tool_use', id, name, input });

/** Claude Code stream-json: the answer to tool call `id`, holding these fields. */
export const answered = (id: string, fields: Record<string, JsonValue>): RawEvent => ({
  type: 'user',
  message: { role: 'user', content: [{ type: 'tool_result', tool_use_id: id, ...fields }] },
});

/** Claude Code stream-json: what tool call `id` returned. */
export const returned = (id: string, content: string, isError = false): RawEvent =>
  answered(id, { content, is_error: isError });

/** Codex exec --json: an item starting or completing. */
export const item = (type: 'item.started' | 'item.completed', body: Record<string, JsonValue>): RawEvent => ({
  type,
  item: body,
});

/** What `deepgym new <gym> --kind <kind> --dir envs` prints: the working example it made, then what to do with it. */
export const scaffolded = (gym: string, kind: string, files: string[]): string =>
  `Created envs/${gym} from the longest_run example (--kind ${kind}):\n` +
  `${files.map((file) => `  ${file}`).join('\n')}\n\n` +
  'It is a working example. Rewrite task.md, the reference, expected() in verifier.py, variants.py ' +
  `and any controls/ for your task, then run:\n  deepgym check envs/${gym}\n  deepgym qa envs/${gym} --mutants`;

export const FUNCTION_EXAMPLE = [
  'controls/must_fail/equal_neighbors.py',
  'controls/must_pass/run_lengths.py',
  'metadata.json',
  'reference_solution.py',
  'task.md',
  'variants.py',
  'verifier.py',
];

/**
 * How every git command a build's agent may run starts (factory/builder_git.py): on `history`, the
 * build's own copy of the source's Git history.
 */
export const git = (history: string): string =>
  `git --no-pager --git-dir=${history}/.git --work-tree=${history} -c core.fsmonitor=false ` +
  '-c core.hooksPath=/dev/null -c diff.submodule=short -c log.showSignature=false -c gpg.program=false ' +
  '-c gpg.openpgp.program=false -c gpg.ssh.program=false -c gpg.x509.program=false';
