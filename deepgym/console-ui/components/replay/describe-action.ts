import type { Action } from '@/lib/types';

const POINTER = new Set(['click', 'double_click', 'right_click', 'move']);
const COMMANDS = new Set(['code', 'bash', 'cli']);

/** What an action is called: a tool call's tool, else its kind ("bash", "click"). */
export const actionName = (action: Action): string =>
  action.action_type === 'tool' ? (action.tool ?? 'tool') : action.action_type;

/** What an action did beyond its kind ("(376, 121)", "\"Pay rent\"", a command's first line); empty if nothing. */
export function actionDetail(action: Action): string {
  const { action_type: kind, content, x, y } = action;
  if (POINTER.has(kind)) return `(${x}, ${y})`;
  if (COMMANDS.has(kind)) return content.split('\n')[0];
  switch (kind) {
    case 'drag':
      return `(${x}, ${y}) -> (${action.to_x}, ${action.to_y})`;
    case 'type':
      return `"${content}"`;
    case 'key':
      return content;
    case 'scroll':
      return `${content} x${action.amount}`;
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

/** One-line, human-readable form of an agent action ("click (376, 121)", "type \"Pay rent\""). */
export function describeAction(action: Action | null): string {
  if (!action) return 'final observation';
  const kind = action.action_type;
  const detail = actionDetail(action);
  if (!detail) return kind;
  if (COMMANDS.has(kind)) return `${kind}: ${detail}`;
  return `${kind === 'write_file' ? 'write' : kind} ${detail}`;
}

/** What an action was called with: its text (a command, typed text, a file's content) or its fields; nothing for done. */
export function actionArgs(action: Action): unknown {
  const { action_type: kind, x, y } = action;
  if (POINTER.has(kind)) return { x, y };
  switch (kind) {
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

/** Screen point an action targets, if it has one. */
export function actionPoint(action: Action | null): { x: number; y: number } | null {
  if (!action || action.x === null || action.y === null) return null;
  return { x: action.x, y: action.y };
}
