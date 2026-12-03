/** The sample build whose agent crashed before it left a gym, so the gate never ran. */

import type { BuildDetail } from '@/components/builds/types';

/** Agent crashed (exit 1): Codex stopped before leaving a gym, so the gate never ran. */
export const CRASHED: BuildDetail = {
  id: '2f71b9d3a5c04e7d8f1b6a2e9c0d4f73',
  source: '/home/demo/notes/empty-export.md',
  agent: 'codex',
  headless: true,
  status: 'agent_crashed',
  gym: null,
  started_at: '2026-12-02T10:12:00Z',
  finished_at: '2026-12-02T10:12:19Z',
  command: 'deepgym build /home/demo/notes/empty-export.md --agent codex --headless --mode docker',
  workspace: '/home/demo/deepgym-build-h2k6rb1s',
  gym_path: null,
  exit_code: 1,
  error: 'codex exited with code 1. QA did not run.',
  environment: null,
  session: {
    trace_id: '0b4e7f1c6d2a44c9d5f0b7c1a3e6d89e',
    events: [
      { type: 'thread.started', thread_id: 'sample-thread-3' },
      { type: 'turn.started' },
      { stdout: 'warning: retrying after a stream error' },
      { type: 'error', message: 'stream disconnected before completion' },
      { type: 'turn.failed', error: { message: 'stream disconnected before completion' } },
    ],
  },
  files: [],
  gate: null,
};
