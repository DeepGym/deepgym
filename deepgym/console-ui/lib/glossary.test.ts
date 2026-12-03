import { expect, test } from 'bun:test';
import { GLOSSARY } from '@/test/glossary';
import { checkWords, countedErrorWords, errorWords } from './glossary';

const { solution_error, provider_error } = GLOSSARY.error_types;

test("an error type reads by the record's own verdict, and a verdict's words never reach a record without one", () => {
  expect(errorWords(GLOSSARY, 'solution_error', true)).toBe(solution_error.verdict ?? '');
  // The verifier exited with its error code: a verifier error, not a fail.
  const unjudged = errorWords(GLOSSARY, 'solution_error', false);
  expect(unjudged).toBe(solution_error.no_verdict);
  expect(unjudged).not.toContain('graded as a fail');

  expect(errorWords(GLOSSARY, 'provider_error', false)).toBe(provider_error.no_verdict);
  // A type that never comes with a verdict has no words for a record that has one.
  expect(errorWords(GLOSSARY, 'provider_error', true)).toBeUndefined();
  // Not yet known: a run still in flight.
  expect(errorWords(GLOSSARY, 'solution_error', null)).toBeUndefined();
});

test('a count that mixes records says both meanings of a model fault, and one of any other type', () => {
  expect(countedErrorWords(GLOSSARY, 'solution_error')).toBe(
    `With a verdict: ${solution_error.verdict} Without one: ${solution_error.no_verdict}`,
  );
  expect(countedErrorWords(GLOSSARY, 'provider_error')).toBe(provider_error.no_verdict);
});

test('a name the glossary does not list has no words, nor has any before the glossary loads', () => {
  for (const name of ['my_verifier_said_no', 'constructor', '__proto__']) {
    expect(errorWords(GLOSSARY, name, false)).toBeUndefined();
    expect(countedErrorWords(GLOSSARY, name)).toBeUndefined();
    expect(checkWords(GLOSSARY, name)).toBeUndefined();
  }
  expect(errorWords(undefined, 'solution_error', false)).toBeUndefined();
  expect(countedErrorWords(undefined, 'solution_error')).toBeUndefined();
  expect(checkWords(undefined, 'empty_fails')).toBeUndefined();

  expect(checkWords(GLOSSARY, 'empty_fails')).toBe('an empty answer earns nothing');
});
