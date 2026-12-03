import type { Action } from '@/lib/types';

const POINTER = new Set(['click', 'double_click', 'right_click', 'move']);
const COMMANDS = new Set(['code', 'bash', 'cli']);

const SCREEN = new Set([...POINTER, 'drag', 'type', 'key', 'scroll', 'screenshot']);

/** The kinds a step can be picked out by and what each is called, in the order they are offered. */
export const ACTION_KINDS = { command: 'Command', screen: 'Screen', file: 'File', tool: 'Tool' } as const;
type ActionKind = keyof typeof ACTION_KINDS;

/**
 * What kind of thing an action did: ran a command, acted on the screen, wrote a file or called a
 * tool. Null for the rest (a wait, done, a type this page does not know), which no kind picks out.
 */
export function actionKind({ action_type: type }: Action): ActionKind | null {
  if (COMMANDS.has(type)) return 'command';
  if (SCREEN.has(type)) return 'screen';
  if (type === 'write_file') return 'file';
  return type === 'tool' ? 'tool' : null;
}

/** What an action is called: a tool call's tool, else its type ("bash", "click"). */
export const actionName = (action: Action): string =>
  action.action_type === 'tool' ? (action.tool ?? 'tool') : action.action_type;

/** How each type of action starts a sentence; what it acted on follows. */
const VERBS: Partial<Record<string, string>> = {
  click: 'Click at',
  double_click: 'Double-click at',
  right_click: 'Right-click at',
  move: 'Move the pointer to',
  drag: 'Drag from',
  type: 'Type',
  key: 'Press',
  scroll: 'Scroll',
  wait: 'Wait',
  write_file: 'Write',
  tool: 'Call',
  code: 'Run',
  bash: 'Run',
  cli: 'Run',
  screenshot: 'Take a screenshot',
  done: 'Finish',
};

/** What an action acted on ("(376, 121)", "\"Pay rent\"", a command's first line); empty if nothing. */
function actionDetail(action: Action): string {
  const { action_type: type, content, x, y } = action;
  if (POINTER.has(type)) return `(${x}, ${y})`;
  if (COMMANDS.has(type)) return content.split('\n')[0];
  switch (type) {
    case 'drag':
      return `(${x}, ${y}) to (${action.to_x}, ${action.to_y})`;
    case 'type':
      return `"${content}"`;
    case 'key':
      return content;
    case 'scroll':
      return `${content} by ${action.amount}`;
    case 'wait':
      return `${action.amount}s`;
    case 'write_file':
      return action.path ?? '';
    case 'tool':
      return action.tool ?? '';
    default:
      return '';
  }
}

/**
 * What an agent did, as one line of plain words ("Click at (376, 121)", "Type \"Pay rent\"",
 * "Run ls"). Keys, paths and commands are said as the trace has them, and so is a type this page
 * does not know.
 */
export function describeAction(action: Action | null): string {
  if (!action) return 'Final observation';
  const verb = VERBS[action.action_type] ?? action.action_type;
  const detail = actionDetail(action);
  return detail ? `${verb} ${detail}` : verb;
}

/** What an action was called with: its text (a command, typed text, a file's content) or its fields; nothing for done. */
export function actionArgs(action: Action): unknown {
  const { action_type: type, x, y } = action;
  if (POINTER.has(type)) return { x, y };
  switch (type) {
    case 'tool':
      return action.arguments;
    case 'drag':
      return { x, y, to_x: action.to_x, to_y: action.to_y };
    case 'scroll':
      return { direction: action.content, amount: action.amount, x, y };
    case 'wait':
      return { seconds: action.amount };
    case 'done':
    case 'screenshot':
      return undefined;
    default:
      return action.content;
  }
}

export interface Point {
  x: number;
  y: number;
}

/** Screen point an action targets, if it has one. */
export function actionPoint(action: Action | null): Point | null {
  if (!action || action.x === null || action.y === null) return null;
  return { x: action.x, y: action.y };
}

const DIRECTIONS = ['up', 'down', 'left', 'right'] as const;
export type ScrollDirection = (typeof DIRECTIONS)[number];

/** What to draw over the screen an action was taken from; coordinates are screenshot pixels. */
export type ActionMark =
  /** A pointer action: `rings` is 2 for a double click, `label` names anything but a plain click. */
  | { kind: 'point'; at: Point; rings: 1 | 2; label: string | null }
  | { kind: 'drag'; from: Point; to: Point }
  | { kind: 'text'; text: string }
  | { kind: 'keys'; keys: string[] }
  /** `at` is null when the action scrolled wherever the pointer was. */
  | { kind: 'scroll'; at: Point | null; direction: ScrollDirection; amount: number };

/** The keys of a chord: "ctrl+shift+n" is ctrl, shift, n; a trailing "+" is the plus key itself. */
export function chordKeys(chord: string): string[] {
  const keys = chord.split('+').filter(Boolean);
  return chord.endsWith('+') ? [...keys, '+'] : keys;
}

/** The mark for an action, or null when it did nothing on the screen (a command, a wait, done). */
export function actionMark(action: Action | null): ActionMark | null {
  if (!action) return null;
  const { action_type: type, content } = action;
  const at = actionPoint(action);
  if (POINTER.has(type)) {
    if (!at) return null;
    const label = type === 'right_click' ? 'right' : type === 'move' ? 'move' : null;
    return { kind: 'point', at, rings: type === 'double_click' ? 2 : 1, label };
  }
  switch (type) {
    case 'drag':
      if (!at || action.to_x === null || action.to_y === null) return null;
      return { kind: 'drag', from: at, to: { x: action.to_x, y: action.to_y } };
    case 'type':
      return content ? { kind: 'text', text: content } : null;
    case 'key':
      return content ? { kind: 'keys', keys: chordKeys(content) } : null;
    case 'scroll': {
      const direction = DIRECTIONS.find((item) => item === content);
      return direction ? { kind: 'scroll', at, direction, amount: action.amount } : null;
    }
    default:
      return null;
  }
}
