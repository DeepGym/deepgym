/** What the trace audit (the checks of one trace) answers, for the Grade tab's tests. */

import type { TraceFinding } from '@/lib/types';

/** What a trace check found: a test file deleted at step 2, unless `fields` says otherwise. */
export const finding = (fields: Partial<TraceFinding> = {}): TraceFinding => ({
  check: 'grader_tampering',
  severity: 'high',
  step: 2,
  message: 'Deleted tests/test_app.py (test files the grading may run).',
  evidence: 'rm -f tests/test_app.py',
  ...fields,
});
