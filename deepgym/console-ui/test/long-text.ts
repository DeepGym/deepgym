import { afterAll, beforeAll } from 'bun:test';

/** Makes each text 9,000 pixels tall for all tests of a file, since the test DOM has no layout. */
export function tallTexts() {
  beforeAll(() => {
    Object.defineProperty(HTMLElement.prototype, 'scrollHeight', { value: 9_000, configurable: true });
  });
  afterAll(() => {
    Reflect.deleteProperty(HTMLElement.prototype, 'scrollHeight');
  });
}

/** A verifier's test run: a line of `width` characters for each of `count` tests, the summary last. */
export const testRun = (count: number, width = 80) =>
  [
    ...Array.from({ length: count }, (_, nth) => `test_row_${nth + 1} PASSED `.padEnd(width, '.')),
    '1 failed',
  ].join('\n');

/** Five pages of long lines, 1,201 rows in all: the rows it draws are what takes a test its time. */
export const LONG_RUN = testRun(1_200, 1_000);
