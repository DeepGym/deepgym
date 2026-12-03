import { afterEach, expect, test } from 'bun:test';
import { cleanup, pageText, render } from '@/test/dom';
import { LocalExecNotice } from './sandbox-provider';

afterEach(cleanup);

test('says local runs are off for the two providers that run here, and nothing for a sandbox', async () => {
  await render(<LocalExecNotice mode="local" what="custom code" />);
  expect(pageText()).toBe(
    'Local runs of custom code are disabled. Pick docker, apple, daytona, modal or e2b, or start DeepGym with deepgym console --allow-local-exec.',
  );

  // Auto may still start: it says when it would land on this machine.
  cleanup();
  await render(<LocalExecNotice mode="auto" what="model output" />);
  expect(pageText()).toContain('Local runs of model output are disabled.');
  expect(pageText()).toEndWith('Auto runs locally unless DAYTONA_API_KEY is set.');

  cleanup();
  await render(<LocalExecNotice mode="docker" what="custom code" />);
  expect(pageText()).toBe('');
});
