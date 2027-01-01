/** The sample build that was interrupted while Claude Code was still reading the source. */

import type { BuildDetail } from '@/components/builds/types';
import { called, git, returned, said } from './events';

const FEEDS = '/home/demo/deepgym-build-u8f3wz6n';

/** Interrupted (exit 130): the builder pressed Ctrl-C while Claude Code was still reading the source. */
export const INTERRUPTED: BuildDetail = {
  id: '6e0a4c18f9d24b6a8e3c7f1a5d0b2e94',
  source: '/home/demo/feeds',
  agent: 'claude',
  headless: true,
  status: 'interrupted',
  gym: null,
  started_at: '2026-12-02T09:41:07Z',
  finished_at: '2026-12-02T09:42:31Z',
  command: 'deepgym build /home/demo/feeds --agent claude --headless --mode docker',
  go_on_command: `deepgym build --resume ${FEEDS}`,
  workspace: FEEDS,
  gym_path: null,
  exit_code: 130,
  // Ctrl-C leaves no error line: the status says the build was stopped.
  error: null,
  environment: null,
  session: {
    trace_id: null,
    events: [
      {
        type: 'system',
        subtype: 'init',
        session_id: 'sample-session-4',
        model: 'claude-opus-5-5',
        cwd: FEEDS,
      },
      said('I will read the guide, then look through the history for a request that a later merge settled.'),
      called('t1', 'Read', { file_path: `${FEEDS}/CLAUDE.md` }),
      returned(
        't1',
        '# Build one DeepGym environment\n\n1. Read the supplied source as evidence. Leave it intact.',
      ),
      called('t2', 'Bash', {
        command: `${git('/tmp/deepgym-history-r5t1bn8e')} log --no-ext-diff --no-textconv --format='%h %p %s' -n 200`,
        description: 'List the latest 200 commits',
      }),
    ],
  },
  files: [],
  gate: null,
};
