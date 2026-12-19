import { expect, test } from 'bun:test';
import { preview } from './tasks-tab';

test('a task is previewed by the first line another task lacks, else by its first line', () => {
  const ada = 'Sign up with these details:\n- Name: Ada\n- Plan: Team';
  const bob = 'Sign up with these details:\n- Name: Bob\n- Plan: Team';
  expect(preview(ada, [ada, bob])).toBe('Name: Ada');
  expect(preview(bob, [ada, bob])).toBe('Name: Bob');
  expect(preview(ada, [ada])).toBe('Sign up with these details:');
});

test('a task line in Markdown previews as its words', () => {
  const ada = '# Sign up\n1. **Name:** `Ada`';
  const bob = '# Sign up\n1. **Name:** `Bob`';
  expect(preview(ada, [ada, bob])).toBe('Name: Ada');
  expect(preview(ada, [ada])).toBe('Sign up');
});
