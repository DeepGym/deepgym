/** Reading a JSON event without trusting its shape: each reader gives null for a value of another kind. */

import type { JsonValue } from '@/lib/types';

/** A JSON object, by field. */
export type Fields = Record<string, JsonValue>;

export const text = (value: JsonValue | undefined): string | null =>
  typeof value === 'string' ? value : null;

export const count = (value: JsonValue | undefined): number | null =>
  typeof value === 'number' ? value : null;

export const list = (value: JsonValue | undefined): JsonValue[] | null =>
  Array.isArray(value) ? value : null;

export const fields = (value: JsonValue | undefined): Fields | null =>
  typeof value === 'object' && value !== null && !Array.isArray(value) ? value : null;

/** `value` without the fields named in `keys`. */
export const without = (value: Fields, ...keys: (string | undefined)[]): Fields =>
  Object.fromEntries(Object.entries(value).filter(([key]) => !keys.includes(key)));
