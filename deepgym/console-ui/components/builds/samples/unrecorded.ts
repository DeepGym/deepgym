/** The sample build that ran in the builder's own terminal, so it has no recorded session. */

import type { BuildDetail } from '@/components/builds/types';
import { check, controlsAsStated, functionChecks, gateReport } from './gate';
import { delivered, listed } from './gym';
import { SLUG_FILES } from './slug-files';

const CMS = '/home/demo/deepgym-build-b5n3xq4d';

/** Not recorded: Claude Code ran in the builder's own terminal, so the build has no session. */
export const UNRECORDED: BuildDetail = {
  id: '08d4e6a1b3f54c2e9a7d0e8f6c1b5a27',
  source: '/home/demo/cms',
  agent: 'claude',
  headless: false,
  status: 'gate_passed',
  gym: 'slug_normalize',
  started_at: '2026-12-01T16:40:00Z',
  finished_at: '2026-12-01T17:05:44Z',
  command: 'deepgym build /home/demo/cms --agent claude --mode docker',
  workspace: CMS,
  ...delivered(`${CMS}-gym-hbvejed0/envs/slug_normalize`),
  exit_code: 0,
  error: null,
  session: null,
  files: listed(SLUG_FILES),
  gate: gateReport(
    'pass',
    [
      ...functionChecks('slugify'),
      check('controls', 'pass', controlsAsStated('keeps_dashes.py')),
      check('mutants_killed', 'pass', 'mutation score 2/2 (100%) of 2 mutants in docker mode'),
    ],
    {
      mode: 'docker',
      checked_at: '2026-12-01T17:05:44Z',
      environment_sha256: 'c8e15a93d27f4b06a1d9e3c7f5b28460e9a4d1c6f3b70e2a5d8c1f4b96e3a7d0',
    },
  ),
};
