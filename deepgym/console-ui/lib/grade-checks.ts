/** The checks of a grade, for saying why a run failed: the verifier's cases, or the check list it printed. */

import { type Fields, fields, list } from './json-fields';
import type { CaseResult, JsonValue, RunResult } from './types';

/** The keys a printed check says whether it passed by, most usual first. */
const PASSED = ['passed', 'pass', 'correct', 'ok', 'success'];
/** The keys it is named by, what it expected and what came back, and why it failed. */
const NAMED = ['label', 'name', 'check', 'test', 'field', 'title'];
const EXPECTED = ['expected', 'expect', 'want', 'wanted', 'target'];
const ACTUAL = ['actual', 'got', 'given', 'found', 'answer', 'output', 'value'];
const ERROR = ['error', 'message', 'reason'];
/**
 * How deep in a printed JSON value a check list is looked for. A grader prints its list at the top
 * or one or two levels down; deeper nesting is data, and searching it could exhaust the stack.
 */
const DEEPEST = 8;

/** Whether a printed check passed: the first verdict key it has, when that is true or false. */
const verdict = (item: Fields): boolean | null => {
  const key = PASSED.find((name) => typeof item[name] === 'boolean');
  return key === undefined ? null : item[key] === true;
};

/** A value a check printed, as text: text as it is, anything else as JSON; '' for nothing. */
const shown = (value: JsonValue | undefined): string =>
  value === undefined || value === null ? '' : typeof value === 'string' ? value : JSON.stringify(value);

/** The first of `keys` the check printed something under, as text. */
const first = (item: Fields, keys: string[]): string =>
  keys.map((key) => shown(item[key])).find((text) => text !== '') ?? '';

/** A printed check as a case: named by its label and its id, with what it expected and got. */
function printedCase(item: Fields): CaseResult {
  const passed = verdict(item) === true;
  const label = first(item, NAMED);
  const id = first(item, ['id', 'key']);
  return {
    id: label && id && label !== id ? `${label} (${id})` : label || id,
    passed,
    // What a case scores when the verifier gives no score (CaseResult in src/deepgym/models.py).
    score: passed ? 1 : 0,
    input_summary: '',
    expected_summary: first(item, EXPECTED),
    actual_summary: first(item, ACTUAL),
    error: first(item, ERROR) || null,
    execution_time_ms: 0,
  };
}

/** `value` as a list of checks, when it is one: objects that each say whether they passed. */
const asChecks = (value: JsonValue): Fields[] | null => {
  const items = list(value)?.map((item) => fields(item) ?? {}) ?? [];
  return items.length > 0 && items.every((item) => verdict(item) !== null) ? items : null;
};

/** The first list of checks in `value`, itself or nested in it, in the order it was printed. */
function checkList(value: JsonValue, depth = 0): Fields[] | null {
  const checks = asChecks(value);
  if (checks || depth === DEEPEST) return checks;
  return (
    (list(value) ?? Object.values(fields(value) ?? {}))
      .values()
      .map((item) => checkList(item, depth + 1))
      .find((found) => found !== null) ?? null
  );
}

/** The JSON objects a grader printed: all it printed when that is one, else each line that is one. */
function printedObjects(text: string): JsonValue[] {
  const lines = text.split('\n');
  return [...(lines.length > 1 ? [text] : []), ...lines].flatMap((part) => {
    const trimmed = part.trim();
    if (!trimmed.startsWith('{') || !trimmed.endsWith('}')) return [];
    try {
      return [JSON.parse(trimmed) as JsonValue];
    } catch {
      return [];
    }
  });
}

/**
 * The checks of a grade, and whether the verifier printed them rather than reporting them: its
 * cases, else the first list of checks in a JSON object on its stderr (where a Harbor task's
 * `test.sh` prints), then in its details (`output`; a Python verifier's own stdout never reaches
 * the result). The object is all of that text or a whole line of it, and holds the list at its
 * top or nested in it: objects that each say whether they passed, by `passed`, `correct`, `ok` or
 * the like, most with what was expected and what came back. A list printed bare, in no object, is
 * not read. None when there is no such list.
 */
export function gradeChecks(result: RunResult): { checks: CaseResult[]; printed: boolean } {
  if (result.cases?.length) return { checks: result.cases, printed: false };
  for (const text of [result.stderr, result.output]) {
    for (const value of printedObjects(text)) {
      const list = checkList(value);
      if (list) return { checks: list.map(printedCase), printed: true };
    }
  }
  return { checks: [], printed: false };
}
