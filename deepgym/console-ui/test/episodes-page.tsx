/**
 * The Episodes page, for its tests: made-up episodes, the server's answers, and the rows and
 * heading the page shows. Its rows are read with `row` and `rowText` from `test/dom`.
 */

import type { EpisodeDetail, EpisodePage, EpisodeSummary } from '@/lib/types';
import { fakeFetch } from '@/test/dom';
import '@/test/navigation';

// After the navigation mock, so the page reads ?id=, ?environment= and ?verdict= from it.
export const { EpisodesPage } = await import('@/components/episodes/episodes-page');

export const episode = (id: string, extra: Partial<EpisodeSummary> = {}): EpisodeSummary => ({
  id,
  environment: `env-${id}`,
  steps: 2,
  total_reward: 0,
  score: 1,
  passed: true,
  has_verdict: true,
  error_type: null,
  created_at: '2026-10-23T10:00:00Z',
  ...extra,
});

/** The provider failed before the verifier judged it: no score, no pass. */
export const crashed = episode('crashed', {
  score: null,
  passed: null,
  has_verdict: false,
  error_type: 'provider_error',
});

/** Judged and failed: a real 0. */
export const zero = episode('zero', { score: 0, passed: false });

export const page = (episodes: EpisodeSummary[], total: number, environments = ['env-a', 'env-b']) =>
  Response.json({ episodes, total, environments } satisfies EpisodePage);

/** A stored episode with nothing to replay: enough for the page around the replay. */
const stored = (summary: EpisodeSummary): EpisodeDetail => ({
  ...summary,
  frames: [],
  result: null,
  trace: null,
});

/** The list for every request but the one for `open`, which gets that episode. Notes each URL asked for. */
export function serve(open: EpisodeSummary, list: () => Response, requested: string[] = []) {
  fakeFetch((url) => {
    requested.push(url);
    return url === `/api/episodes/${open.id}` ? Response.json(stored(open)) : list();
  });
  return requested;
}

export const heading = () => document.querySelector('h1')?.textContent;
