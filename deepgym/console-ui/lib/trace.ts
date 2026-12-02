/** Pure helpers behind the trace inspector: step outcomes and tones, file history, screens, verdict and logs. */

import type { StepTone } from './timeline';
import type { Observation, Trace, TraceRow, TraceStep } from './types';
import { scoreTone } from './verdict';

/** Why a step failed: its error, its rejection, or its command's non-zero exit code; null if it didn't. */
export function stepFailure(step: TraceStep): string | null {
  if (step.error) return step.error;
  if (!step.applied) return 'The session rejected this action';
  if (step.exit_code !== null && step.exit_code !== 0) return `Exited with code ${step.exit_code}`;
  return null;
}

/**
 * Position of the next failed step after `index` (or the previous one before it when `direction`
 * is -1), wrapping around the ends; null when no step failed.
 */
export function nextFailedStep(steps: TraceStep[], index: number, direction: 1 | -1): number | null {
  const failed = steps.flatMap((step, at) => (stepFailure(step) ? [at] : []));
  const next = direction === 1 ? failed.find((at) => at > index) : failed.findLast((at) => at < index);
  return next ?? (direction === 1 ? failed[0] : failed.at(-1)) ?? null;
}

/** A step's timeline colour: an error first, then a step verifier with no verdict, then its reward band. */
export function traceStepTone(step: TraceStep): StepTone {
  if (stepFailure(step)) return 'error';
  if (step.reward !== null) return scoreTone(step.reward);
  return step.step_verifier ? 'unscored' : 'neutral';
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
export function frameObservation(trace: Trace, frame: number): Observation | null {
  return frame === 0 ? trace.initial_observation : (trace.steps[frame - 1]?.observation ?? null);
}

/** Frames (see frameObservation) that have a screenshot, in order. */
export function screenFrames(trace: Trace): number[] {
  return Array.from({ length: trace.steps.length + 1 }, (_, frame) => frame).filter(
    (frame) => frameObservation(trace, frame)?.screenshot,
  );
}

/**
 * Why a trace has no verdict, in one line, or null when it has one. A trace without an end event
 * may still be running or may have lost its process; the file cannot tell which, so neither is claimed.
 */
export function whyNoVerdict(row: TraceRow): string | null {
  if (row.has_verdict) return null;
  if (row.status === 'complete') {
    return `No verdict (${row.error_type}): the verifier or sandbox failed instead of judging, so there is no score`;
  }
  return row.finished_at === null
    ? 'No end event yet: the episode is still running, or its process stopped before closing the trace. This page checks again every few seconds.'
    : 'Not scored: the episode ended before the final verifier ran';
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
  add('error', 'episode error', trace.error);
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
