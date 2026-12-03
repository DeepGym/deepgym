/** The sample build that is still running, with its Codex session so far. */

import type { BuildDetail } from '@/components/builds/types';
import { CSV_FILES } from './csv-files';
import { item, scaffolded } from './events';
import { listed } from './gym';

const CSV = '/home/demo/csv-tools/deepgym-build-p7m2ah9w';

/**
 * Running: Codex is still working, with a command that has not finished. The build names its gym
 * once the agent has exited and left exactly one, so this one has no name yet.
 */
export const RUNNING: BuildDetail = {
  id: 'c7d20e5a91b44f3e8a6d2c0f7b15e9d4',
  source: 'https://git.example.com/tools/csv-tools/issues/88',
  agent: 'codex',
  headless: true,
  status: 'running',
  gym: null,
  started_at: '2026-12-02T12:28:10Z',
  finished_at: null,
  command:
    'deepgym build https://git.example.com/tools/csv-tools/issues/88 --agent codex --headless --mode docker',
  workspace: CSV,
  gym_path: null,
  exit_code: null,
  error: null,
  environment: null,
  session: {
    trace_id: null,
    events: [
      { type: 'thread.started', thread_id: 'sample-thread' },
      { type: 'turn.started' },
      item('item.completed', {
        id: 'i1',
        type: 'reasoning',
        text: 'Reading AGENTS.md and the issue before choosing a gym kind.',
      }),
      item('item.started', {
        id: 'i2',
        type: 'command_execution',
        command: "bash -lc 'cat AGENTS.md'",
        aggregated_output: '',
        status: 'in_progress',
      }),
      item('item.completed', {
        id: 'i2',
        type: 'command_execution',
        command: "bash -lc 'cat AGENTS.md'",
        aggregated_output: '# Build one DeepGym environment\n\n1. Read the supplied source as evidence.',
        exit_code: 0,
        status: 'completed',
      }),
      item('item.completed', {
        id: 'i3',
        type: 'agent_message',
        text:
          'Issue 88 asks that dedupe keeps the first row of each key. The change that closed it is linked, ' +
          'so the request and its answer make a pair. I am building a script gym from it.',
      }),
      item('item.completed', {
        id: 'i4',
        type: 'file_change',
        changes: [{ path: `${CSV}/SOURCE.md`, kind: 'add' }],
        status: 'completed',
      }),
      item('item.completed', {
        id: 'i5',
        type: 'command_execution',
        command: "bash -lc 'deepgym new csv_dedupe --kind script --dir envs'",
        aggregated_output: scaffolded('csv_dedupe', 'script', [
          'metadata.json',
          'reference_solution.py',
          'task.md',
          'variants.py',
          'verifier.py',
        ]),
        exit_code: 0,
        status: 'completed',
      }),
      item('item.completed', {
        id: 'i6',
        type: 'file_change',
        changes: [
          { path: `${CSV}/envs/csv_dedupe/task.md`, kind: 'update' },
          { path: `${CSV}/envs/csv_dedupe/verifier.py`, kind: 'update' },
        ],
        status: 'completed',
      }),
      item('item.started', {
        id: 'i7',
        type: 'command_execution',
        command: "bash -lc 'deepgym qa envs/csv_dedupe --mode docker --mutants'",
        aggregated_output: '',
        status: 'in_progress',
      }),
    ],
  },
  files: listed(CSV_FILES),
  gate: null,
};
