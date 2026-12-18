/** Pure helpers behind the trace page: step outcomes, file history, screens, verdict and logs. */

import { exitSummary } from './exit-summary';
import { readReply, shownJson } from './reply';
import { turnExit, turnFailure } from './turns';
import type { Observation, Trace, TraceDetail, TraceStep } from './types';

/** The start of a trace id: what a trace is called where the whole id would not fit. */
export const shortId = (id: string) => id.slice(0, 8);

/**
 * Why a step failed: its error or its rejection; null if it did not. A command that exited with a
 * code other than 0 ran, so it did not fail (`stepExit`).
 */
export function stepFailure(step: TraceStep): string | null {
  if (step.error) return step.error;
  if (!step.applied) return 'The session rejected this action';
  return null;
}

/** A step whose command exited with a code other than 0 and that did not fail, in plain words (`exitSummary`). */
export function stepExit(step: TraceStep): string | null {
  if (!step.exit_code || stepFailure(step) !== null) return null;
  return exitSummary(step.exit_code, step.observation?.content ?? null);
}

/** The positions of the `items` that `says` has words for, in order. */
const positionsOf = <T>(items: T[], says: (item: T) => string | null): number[] =>
  items.flatMap((item, position) => (says(item) === null ? [] : [position]));

/** The positions of the steps that failed, in order. */
export const failedSteps = (steps: TraceStep[]): number[] => positionsOf(steps, stepFailure);

/** The positions of the steps the page lists that failed: a CLI run's turns (`cli_turns`), else its steps. */
export const listedFailures = ({ trace, cli_turns }: TraceDetail): number[] =>
  cli_turns ? positionsOf(cli_turns, turnFailure) : failedSteps(trace.steps);

/** The positions of the steps the page lists whose command exited with a code other than 0, likewise. */
export const listedExits = ({ trace, cli_turns }: TraceDetail): number[] =>
  cli_turns ? positionsOf(cli_turns, turnExit) : positionsOf(trace.steps, stepExit);

/**
 * Position of the next failed step after the one at `position` (or the previous one before it when
 * `direction` is -1), wrapping around the ends; null when no step failed. `failed` holds the
 * positions of the steps that failed, in order.
 */
export function nextFailedStep(failed: number[], position: number, direction: 1 | -1): number | null {
  const next =
    direction === 1 ? failed.find((other) => other > position) : failed.findLast((other) => other < position);
  return next ?? (direction === 1 ? failed[0] : failed.at(-1)) ?? null;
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
    for (const index of turn) replies[index - 1] = said ? readReply(said.content).text : null;
  }
  return replies;
}

/**
 * What the model wrote in its last reply that no step followed (`unattached_messages`): the
 * agent's closing answer. Null when there is none, or it wrote no text.
 */
export function finalAnswer({ unattached_messages }: Trace): string | null {
  const said = unattached_messages.findLast((message) => message.role === 'assistant');
  return (said && readReply(said.content).text) || null;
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
      step.action.events.map((event) => shownJson(event)).join('\n'),
    );
    const metadata = Object.entries(step.observation?.metadata ?? {}).filter(([key]) => key !== 'exit_code');
    if (metadata.length)
      add(`metadata-${step.index}`, `${at} observation metadata`, json(Object.fromEntries(metadata)));
  }
  return sections;
}
