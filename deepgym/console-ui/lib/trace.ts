/** Pure helpers behind the trace page: step outcomes, file history, screens, verdict and logs. */

import { plural } from './format';
import type { Observation, Trace, TraceRow, TraceStep } from './types';

/** The start of a trace id: what a trace is called where the whole id would not fit. */
export const shortId = (id: string) => id.slice(0, 8);

/** Why a step failed: its error, its rejection, or its command's non-zero exit code; null if it didn't. */
export function stepFailure(step: TraceStep): string | null {
  if (step.error) return step.error;
  if (!step.applied) return 'The session rejected this action';
  if (step.exit_code !== null && step.exit_code !== 0) return `Exited with code ${step.exit_code}`;
  return null;
}

/** The positions of the steps that failed, in order. */
export const failedSteps = (steps: TraceStep[]): number[] =>
  steps.flatMap((step, position) => (stepFailure(step) === null ? [] : [position]));

/**
 * Position of the next failed step after the one at `position` (or the previous one before it when
 * `direction` is -1), wrapping around the ends; null when no step failed.
 */
export function nextFailedStep(steps: TraceStep[], position: number, direction: 1 | -1): number | null {
  const failed = failedSteps(steps);
  const next =
    direction === 1 ? failed.find((other) => other > position) : failed.findLast((other) => other < position);
  return next ?? (direction === 1 ? failed[0] : failed.at(-1)) ?? null;
}

/** The parts of a provider's response that hold what the model wrote. */
interface ProviderReply {
  /** An Anthropic message's blocks. */
  content?: { type: string; text?: string }[];
  /** An OpenAI response's items; a message item holds its own parts. */
  output?: { type: string; content?: { type: string; text?: string }[] }[];
}

/**
 * What the model wrote in an assistant message. An API agent records the provider's whole
 * response as JSON (ids, thinking, tool calls and usage too), so an object is read as one and only
 * its text blocks are kept, a line each: a reply of tool calls alone wrote nothing. Any other
 * content is the text itself.
 */
function modelText(content: string): string {
  let reply: unknown;
  try {
    reply = JSON.parse(content);
  } catch {
    return content.trim();
  }
  if (typeof reply !== 'object' || reply === null || Array.isArray(reply)) return content.trim();
  const { content: blocks = [], output = [] } = reply as ProviderReply;
  const parts = [
    ...blocks,
    ...output.flatMap((item) => (item.type === 'message' ? (item.content ?? []) : [])),
  ];
  return parts
    .flatMap(({ type, text }) => ((type === 'text' || type === 'output_text') && text ? [text.trim()] : []))
    .join('\n');
}

/**
 * The model's message behind each step, by position: what it wrote in the last assistant message
 * recorded at the first step of its turn, which is where a reply is kept, so every action a reply
 * led to has it. '' for a reply that wrote no text, null where the trace recorded no reply.
 */
export function stepReplies({ steps, turns }: Trace): (string | null)[] {
  const replies: (string | null)[] = steps.map(() => null);
  for (const turn of turns) {
    const said = steps[turn[0] - 1].messages.findLast((message) => message.role === 'assistant');
    for (const index of turn) replies[index - 1] = said ? modelText(said.content) : null;
  }
  return replies;
}

/**
 * What the model wrote in its last reply that no step followed (`unattached_messages`): the
 * agent's closing answer. Null when there is none, or it wrote no text.
 */
export function finalAnswer({ unattached_messages }: Trace): string | null {
  const said = unattached_messages.findLast((message) => message.role === 'assistant');
  return (said && modelText(said.content)) || null;
}

export interface FileWrite {
  /** Index of the step that wrote it. */
  step: number;
  content: string;
  /** False if the session rejected the write, so the file never held it. */
  applied: boolean;
  /** The file's content from the last applied write before this one; null for the first. */
  before: string | null;
}

export interface FileHistory {
  path: string;
  /** Oldest first. */
  writes: FileWrite[];
}

/** Every write_file action grouped by path, in the order each path was first written. */
export function fileHistory(steps: TraceStep[]): FileHistory[] {
  const files = new Map<string, FileWrite[]>();
  for (const { action, applied, index } of steps) {
    if (action.action_type !== 'write_file' || action.path === null) continue;
    const writes = files.get(action.path) ?? [];
    const before = writes.findLast((write) => write.applied)?.content ?? null;
    writes.push({ step: index, content: action.content, applied, before });
    files.set(action.path, writes);
  }
  return [...files].map(([path, writes]) => ({ path, writes }));
}

/**
 * How many files the Files tab counts. A desktop episode's disk listing is the whole of them when
 * there is one: it holds what the agent wrote with its file tool too, and the two cannot be
 * matched (a write_file path is relative, the listing's absolute). Without one, the files written
 * with write_file.
 */
export const listedFiles = ({ steps, files_changed }: Trace): number =>
  files_changed ? files_changed.length : fileHistory(steps).length;

export interface FileTreeNode {
  /** A file's path; a folder's path ends with "/". */
  id: string;
  name: string;
  children: FileTreeNode[];
  /** Set on files. */
  history?: FileHistory;
}

/** The written files as a tree of folders, each level in the order first written. */
export function fileTree(files: FileHistory[]): FileTreeNode[] {
  const root: FileTreeNode[] = [];
  for (const history of files) {
    const parts = history.path.split('/');
    let level = root;
    for (const [depth, name] of parts.slice(0, -1).entries()) {
      const id = `${parts.slice(0, depth + 1).join('/')}/`;
      let folder = level.find((node) => node.id === id);
      if (!folder) {
        folder = { id, name, children: [] };
        level.push(folder);
      }
      level = folder.children;
    }
    level.push({ id: history.path, name: parts[parts.length - 1], children: [], history });
  }
  return root;
}

/** Ids of every folder in `nodes`, nested ones included. */
export const folderIds = (nodes: FileTreeNode[]): string[] =>
  nodes.flatMap((node) => (node.history ? [] : [node.id, ...folderIds(node.children)]));

/** The write to show at step `step`: the one that step made, else the last applied before it; null before any. */
export function writeAt(writes: FileWrite[], step: number): FileWrite | null {
  return (
    writes.find((write) => write.step === step) ??
    writes.findLast((write) => write.applied && write.step <= step) ??
    null
  );
}

/** The observation at frame `frame`: 0 is the initial one, otherwise what step `frame` produced. */
function frameObservation(trace: Trace, frame: number): Observation | null {
  return frame === 0 ? trace.initial_observation : (trace.steps[frame - 1]?.observation ?? null);
}

/**
 * API path of frame `frame`'s screenshot, or null when the frame has none. The trace gives each
 * screenshot's URL, so the route is the server's to name; the "/api" it starts with is the part
 * apiFetch adds itself.
 */
export function screenshotPath(trace: Trace, frame: number): string | null {
  const url = frameObservation(trace, frame)?.screenshot;
  return url ? url.replace(/^\/api/, '') : null;
}

/**
 * API path of the screen each step left, by position; null where a step left none. Frame f is the
 * screen step f left, so a step's own index names its screenshot.
 */
export const stepShots = (trace: Trace): (string | null)[] =>
  trace.steps.map((step) => screenshotPath(trace, step.index));

/** Frames (see frameObservation) that have a screenshot, in order. */
export function screenFrames(trace: Trace): number[] {
  return Array.from({ length: trace.steps.length + 1 }, (_, frame) => frame).filter(
    (frame) => frameObservation(trace, frame)?.screenshot,
  );
}

// True of every error type: which part failed (the provider, the setup, the sandbox, the verifier)
// is what the type names, so the sentence does not guess at it.
const UNJUDGED = 'the episode was not judged, so there is no score';

/** Why an episode the final verifier never reached has no verdict. */
const unscored = (row: TraceRow): string =>
  row.finished_at === null
    ? 'No end event yet: the episode is still running, or its process stopped before closing the trace. This page checks again every few seconds.'
    : 'Not scored: the episode ended before the final verifier ran';

/**
 * Why a trace has no verdict, as a sentence that stands on its own (a hover hint), or null when it
 * has one. A trace without an end event may still be running or may have lost its process; the
 * file cannot tell which, so neither is claimed.
 */
export function noVerdictHint(row: TraceRow): string | null {
  if (row.has_verdict) return null;
  return row.status === 'complete' ? `No verdict (${row.error_type}): ${UNJUDGED}` : unscored(row);
}

/**
 * The most characters of a result's first line that `noVerdictReason` quotes: enough to tell what
 * went wrong (a provider's error is often one line of several hundred). What is past them is
 * counted in the reason, never dropped unsaid.
 */
const REASON_LINE_MAX = 100;

/**
 * The same reason under a label that already says "No verdict": the error type, then the start of
 * what the result said of it (`output`, e.g. "model unreachable: HTTP 503") when it said
 * anything. A verifier can print pages, so the reason quotes the first line up to
 * `REASON_LINE_MAX` characters and counts the rest: the Grade tab shows the output whole.
 */
export function noVerdictReason(row: TraceRow, output?: string | null): string | null {
  if (row.has_verdict) return null;
  if (row.status !== 'complete') return unscored(row);
  const [first, ...rest] = (output ?? '').trim().split('\n');
  // By code point, so the cut never splits a character in two.
  const line = [...first.trim()];
  const past = line.length - REASON_LINE_MAX;
  const said = past > 0 ? `${line.slice(0, REASON_LINE_MAX).join('')}...` : line.join('');
  const left = [
    past > 0 && plural(past, 'more character'),
    rest.length > 0 && plural(rest.length, 'more line'),
  ].filter(Boolean);
  const more = left.length > 0 ? ` (${left.join(' and ')} on the Grade tab)` : '';
  return `${row.error_type}: ${said || UNJUDGED}${more}`;
}

export interface LogSection {
  key: string;
  title: string;
  text: string;
}

const json = (value: unknown) => JSON.stringify(value, null, 2);

/**
 * Everything a trace logged, episode first, then step by step: errors, the final verifier's
 * output and stderr, step verifier output, CLI events and observation metadata beyond the exit code.
 */
export function logSections(trace: Trace): LogSection[] {
  const sections: LogSection[] = [];
  const add = (key: string, title: string, text: string | null | undefined) => {
    if (text) sections.push({ key, title, text });
  };
  // Without an end event the trace reader fills the error with its guess that the process died. A
  // running episode has no end event either, so the guess is not passed on as an error.
  if (trace.finished_at !== null) add('error', 'episode error', trace.error);
  add('output', 'final verifier output', trace.result?.output);
  add('stderr', 'final verifier stderr', trace.result?.stderr);
  for (const step of trace.steps) {
    const at = `step ${step.index}`;
    add(`error-${step.index}`, `${at} error`, step.error);
    if (step.step_verifier) add(`verifier-${step.index}`, `${at} step verifier`, json(step.step_verifier));
    add(
      `events-${step.index}`,
      `${at} cli events`,
      step.action.events.map((event) => JSON.stringify(event)).join('\n'),
    );
    const metadata = Object.entries(step.observation?.metadata ?? {}).filter(([key]) => key !== 'exit_code');
    if (metadata.length)
      add(`metadata-${step.index}`, `${at} observation metadata`, json(Object.fromEntries(metadata)));
  }
  return sections;
}
