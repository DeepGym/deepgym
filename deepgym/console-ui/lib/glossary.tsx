'use client';

import { createContext, type ReactNode, use } from 'react';
import { useApi } from './api';
import type { Glossary } from './types';

/**
 * The words for the names records carry (error types, QA checks), from `GET /api/glossary`: the
 * library's own constants, so the UI keeps no copy of them. Undefined until they load, and where
 * they fail to: every name then shows alone.
 */
const GlossaryContext = createContext<Glossary | undefined>(undefined);

/** Loads the glossary once for every page under it: one request, however many names a page shows. */
export function GlossaryProvider({ children }: { children: ReactNode }) {
  const { data } = useApi<Glossary>('/glossary');
  return <GlossaryContext value={data}>{children}</GlossaryContext>;
}

export const useGlossary = (): Glossary | undefined => use(GlossaryContext);

/** The entry for `name`; none for a name the map does not list, such as one a verifier made up. */
const entry = <T,>(words: Record<string, T> | undefined, name: string): T | undefined =>
  words && Object.hasOwn(words, name) ? words[name] : undefined;

/**
 * What an error type means on a record: the words for one with a verdict or for one without, by
 * the record's own `has_verdict`. A record without a verdict never gets a verdict's words: a model
 * fault there reads as the verifier error it was. Nothing while it is not known whether the record
 * has a verdict, or when the type has no words for that case.
 */
export function errorWords(
  glossary: Glossary | undefined,
  errorType: string,
  hasVerdict: boolean | null,
): string | undefined {
  const words = entry(glossary?.error_types, errorType);
  if (!words || hasVerdict === null) return undefined;
  return (hasVerdict ? words.verdict : words.no_verdict) ?? undefined;
}

/**
 * What an error type means in a count that mixes records with a verdict and without (run stats):
 * a model fault says both, each named; any other type comes without a verdict only.
 */
export function countedErrorWords(glossary: Glossary | undefined, errorType: string): string | undefined {
  const words = entry(glossary?.error_types, errorType);
  if (!words) return undefined;
  return words.verdict
    ? `With a verdict: ${words.verdict} Without one: ${words.no_verdict}`
    : words.no_verdict;
}

/** What a QA check shows. */
export const checkWords = (glossary: Glossary | undefined, name: string): string | undefined =>
  entry(glossary?.checks, name);
