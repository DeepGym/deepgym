import { expect, test } from 'bun:test';
import { exitSummary } from './exit-summary';

test('a non-zero exit says its code and the first line of the output that reads as an error', () => {
  const cases: [number, string, string][] = [
    [
      127,
      'Exit code 127\n/bin/bash: line 1: shopctl: command not found',
      '/bin/bash: line 1: shopctl: command not found',
    ],
    [
      2,
      "ls: cannot access 'orders': No such file or directory",
      "ls: cannot access 'orders': No such file or directory",
    ],
    [6, 'curl: (6) Could not resolve host: shop.example', 'curl: (6) Could not resolve host: shop.example'],
    [1, '/usr/bin/python3: No module named pip', '/usr/bin/python3: No module named pip'],
    [1, 'collected 3 items\n\n  1 failed, 2 passed in 0.12s', '1 failed, 2 passed in 0.12s'],
    [128, 'fatal: not a git repository', 'fatal: not a git repository'],
    // The first line that reads as an error, where more do.
    [1, 'tar: orders.tar: No such file\ntar: Error is not recoverable', 'tar: orders.tar: No such file'],
    [1, 'make: *** [build] Error 1', 'make: *** [build] Error 1'],
    // A traceback is named by the exception it raised, not by the code it shows on the way.
    [
      1,
      'Traceback (most recent call last):\n  File "load.py", line 2, in <module>\n    import numpy\nModuleNotFoundError: No module named \'numpy\'',
      "ModuleNotFoundError: No module named 'numpy'",
    ],
    [1, '    raise ValueError(rows)\nValueError: 3 rows', 'ValueError: 3 rows'],
    [
      1,
      'psycopg2.OperationalError: the server closed the connection',
      'psycopg2.OperationalError: the server closed the connection',
    ],
  ];
  for (const [code, output, line] of cases)
    expect(exitSummary(code, output)).toBe(`Exit code ${code}\n${line}`);
});

test('a non-zero exit whose output reads as no error says its code alone', () => {
  // A shell loop that printed its counts, then ended on a test that came out false.
  expect(exitSummary(1, 'Exit code 1\norders 44\nrefunds 0')).toBe('Exit code 1');
  // A search that found nothing, a run that printed nothing, and one with no output recorded.
  expect(exitSummary(1, '')).toBe('Exit code 1');
  expect(exitSummary(2, null)).toBe('Exit code 2');
  // Words that only hold an error word inside them are no complaint.
  expect(exitSummary(1, 'terrors.txt\nNotFoundCount 0\nraise_errors = false')).toBe('Exit code 1');
});
