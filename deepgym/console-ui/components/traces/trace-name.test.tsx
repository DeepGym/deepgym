import { afterEach, expect, test } from 'bun:test';
import { cleanup, isNameLine, render } from '@/test/dom';
import { TraceNameCell } from './trace-name';

afterEach(cleanup);

test("a trace's environment in a table row is a name line, so a narrow table shows it whole", async () => {
  await render(
    <TraceNameCell trace={{ id: '3f9a1c07d2e84b6c9a5d0e17f4b2c681', title: 'cyber/web_path_toy' }} />,
  );

  expect(isNameLine('cyber/web_path_toy')).toBe(true);
});
