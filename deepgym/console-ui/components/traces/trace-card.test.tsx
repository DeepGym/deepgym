import { afterEach, expect, test } from 'bun:test';
import type { ReactNode } from 'react';
import type { EnvironmentSummary } from '@/lib/types';
import { cleanup, fakeFetch, render } from '@/test/dom';
import { fakeInView, realInView } from '@/test/in-view';
import { fakeObjectUrls, png } from '@/test/screenshots';
import { card, link } from '@/test/trace-list';
import { row, UNJUDGED } from '@/test/traces';
import { TraceRowCard } from './trace-card';

afterEach(() => {
  cleanup();
  realInView();
});

/** The cards as the list holds them: items of one list. */
const list = (cards: ReactNode) => render(<ul>{cards}</ul>);

/** An environment as the server lists it. */
const listed = (id: string, name: string, kind: EnvironmentSummary['kind']) =>
  ({ id, name, kind }) as EnvironmentSummary;

test('a trace nothing judged reads no verdict and its error type, with why on hover, never a 0 or a fail', async () => {
  await list(
    <>
      <TraceRowCard trace={row('crashed', UNJUDGED)} environments={[]} />
      <TraceRowCard trace={row('zero', { verdict: 'fail', passed: false, score: 0 })} environments={[]} />
    </>,
  );

  expect(card('crashed')).toContain('no verdict');
  // The badge every page shows a verdict with brings its one hatch: the list draws none of its own.
  expect(link('crashed')?.closest('li')?.querySelectorAll('.bg-hatch').length).toBe(1);
  // The type is text on the card, so it reads without a hover; the sentence is the hover's.
  expect(card('crashed')).toContain('provider_error');
  expect(card('crashed')).not.toContain('0.00');
  expect(card('crashed')).not.toContain('fail');
  expect(link('crashed')?.getAttribute('title')).toBe(
    'No verdict (provider_error): the episode was not judged, so there is no score',
  );
  // A judged 0 is a real score, and shown as one, with its verdict in a word.
  expect(card('zero')).toContain('fail0.00');
  expect(card('zero')).not.toContain('no verdict');
  expect(card('zero')).not.toContain('_error');
  expect(link('zero')?.hasAttribute('title')).toBe(false);
});

test('a card is called what its page is: the model, then the environment, with no id or class path in view', async () => {
  const task = '4de54231-e4b5-49e3-b2ba-61a0bec721c0';
  const agent = 'deepgym.agents.OpenAIComputerAgent';
  const [astra, classed, untitled] = ['0a1b2c3d4e5f6071', '1b2c3d4e5f607182', '2c3d4e5f60718293'];
  await list(
    <>
      <TraceRowCard
        trace={row(astra, { environment: task, title: 'OSWorld: Fill a ramp', agent, model: 'gpt-6-astra' })}
        environments={[]}
      />
      <TraceRowCard
        trace={row(classed, { model: null, agent, environment: null, title: '' })}
        environments={[]}
      />
      {/* The server's title falls back to the recorded name, which can be an id. */}
      <TraceRowCard trace={row(untitled, { environment: task, title: task })} environments={[]} />
    </>,
  );
  const title = (id: string) => link(id)?.closest('li')?.querySelector('.ui-crdc__titles')?.textContent;

  // The environment goes by the title the server gives the run.
  expect(title(astra)).toBe('gpt-6-astraOSWorld: Fill a ramp');
  expect(title(classed)).toBe('OpenAI computer useunnamed environment');
  expect(title(untitled)).toBe('Qwen/Qwen3-8Bunnamed environment');
  for (const id of [astra, classed, untitled]) {
    expect(card(id)).not.toContain(task);
    expect(card(id)).not.toContain('deepgym.agents');
    expect(card(id)).not.toContain(id.slice(0, 8));
  }
});

test('a desktop trace shows the screen it ended on, asked for once the card is in view; a text trace has none', async () => {
  fakeInView();
  fakeObjectUrls();
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    return png();
  });
  await list(
    <>
      <TraceRowCard
        trace={row('sheet', { environment: 'expense_sheet', steps: 11 })}
        environments={[listed('expense_sheet', 'Browser Expense Sheet', 'computer-use')]}
      />
      {/* Not listed, so the agent says it ran on a desktop. */}
      <TraceRowCard
        trace={row('astra', {
          environment: 'imported',
          agent: 'deepgym.agents.OpenAIComputerAgent',
          steps: 44,
        })}
        environments={[]}
      />
      <TraceRowCard trace={row('notes')} environments={[]} />
    </>,
  );

  expect(requested).toEqual([
    '/api/traces/sheet/steps/11/screenshot',
    '/api/traces/astra/steps/44/screenshot',
  ]);
  expect([...document.querySelectorAll('img')].map((image) => image.alt)).toEqual([
    'Last screen of Qwen/Qwen3-8B',
    'Last screen of Qwen/Qwen3-8B',
  ]);
  expect(link('notes')?.closest('li')?.querySelector('.aspect-video')).toBeNull();
});
