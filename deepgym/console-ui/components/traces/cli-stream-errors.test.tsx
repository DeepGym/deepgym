import { afterEach, expect, test } from 'bun:test';
import type { JsonValue } from '@/lib/types';
import { alerts, cleanup, click, pageText } from '@/test/dom';
import { open, panel, text } from '@/test/trace-inspector';
import { action, detail, step } from '@/test/traces';

afterEach(cleanup);

/** Claude Code's own stream events: an API call it retried, the reply that came after, and its result. */
const RETRIED: Record<string, JsonValue>[] = [
  { type: 'system', subtype: 'api_retry', attempt: 1, error_status: 529, error: 'server_error' },
  {
    type: 'assistant',
    message: { content: [{ type: 'text', text: 'Wrote the file.' }] },
    error: 'server_error',
  },
  { type: 'result', subtype: 'success', is_error: false, result: 'Wrote the file.' },
];

/**
 * A judged CLI run of one step that holds `"error": "server_error"` in its stream events, in a
 * message and in its observation's metadata, and has no error of its own.
 */
const retried = () =>
  detail('cli', { steps: 1 }, [
    step(1, {
      action: action({ action_type: 'cli', content: 'claude -p "write the file"', events: RETRIED }),
      messages: [
        { role: 'tool', content: JSON.stringify(RETRIED[0]), token_ids: null, logprobs: null },
        { role: 'assistant', content: 'Wrote the file.', token_ids: null, logprobs: null },
      ],
      observation: {
        content: 'Wrote the file.',
        step: 1,
        done: true,
        screenshot: null,
        metadata: { exit_code: 0, error: 'server_error' },
      },
    }),
  ]);

test('a CLI step whose raw JSON says server_error is no failed step: no red mark, no Failed, no banner', async () => {
  await open(retried());

  // Only the step's own error, rejection or exit code fails it: the header counts no failed step.
  expect(text('header')).toContain('1 step');
  expect(pageText()).not.toContain('1 failed');
  expect(document.querySelector('[data-step="1"]')?.getAttribute('aria-label')).not.toContain('failed');
  expect(document.querySelector('.text-verdict-fail, .bg-verdict-fail-solid')).toBeNull();
  expect(document.querySelector('section[aria-label="Error"]')).toBeNull();
  expect(alerts()).toEqual([]);
  // The events stay in the step's raw JSON, folded until opened.
  const raw = document.querySelector('[role="tabpanel"] details');
  expect(raw?.hasAttribute('open')).toBe(false);
  await click(raw?.querySelector('summary'));
  expect(raw?.textContent).toContain('server_error');
});

test('the Logs tab lists those events as they came, and no step error', async () => {
  await open(retried(), '&tab=logs');

  expect(panel()).toContain('step 1 cli events');
  expect(panel()).toContain('"subtype":"api_retry"');
  expect(panel()).not.toContain('step 1 error');
  expect(alerts()).toEqual([]);
});
