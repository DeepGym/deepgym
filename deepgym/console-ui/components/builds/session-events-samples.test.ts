/** The sample builds' own sessions folded into rows: the Claude Code one and the Codex one. */

import { expect, test } from 'bun:test';
import { PASSED, RUNNING, recorded } from './fixtures';
import { sessionEvents } from './session-events';
import type { RawEvent } from './types';

/** What each row is: a call by its name, anything else by its kind. */
const outline = (events: RawEvent[]) =>
  sessionEvents(events).map((row) => ('name' in row ? row.name : row.kind));

test('the sample Claude Code build reads as messages, commands, file edits and other tool calls', () => {
  const rows = sessionEvents(recorded(PASSED));
  expect(outline(recorded(PASSED))).toEqual([
    'start',
    'message',
    'Read',
    'Bash',
    'message',
    'Write',
    'Bash',
    'Write',
    'Write',
    'Write',
    'Bash',
    'message',
    'Edit',
    'Bash',
    'message',
    'end',
  ]);
  expect(rows[0]).toEqual({ kind: 'start', model: recorded(PASSED)[0].model });
  expect(rows[2]).toEqual({
    kind: 'tool',
    name: 'Read',
    rest: { file_path: `${PASSED.workspace}/CLAUDE.md` },
    output: '# Build one DeepGym environment\n\n1. Read the supplied source as evidence. Leave it intact.',
    status: 'done',
  });
  // The one form of git a build's agent may run, on the build's own copy of the history. What a
  // command was given besides the command stays with it.
  expect(rows[3]).toMatchObject({
    kind: 'command',
    command:
      'git --no-pager --git-dir=/tmp/deepgym-history-w3n8qk2c/.git --work-tree=/tmp/deepgym-history-w3n8qk2c ' +
      '-c core.fsmonitor=false -c core.hooksPath=/dev/null -c diff.submodule=short -c log.showSignature=false ' +
      '-c gpg.program=false -c gpg.openpgp.program=false -c gpg.ssh.program=false -c gpg.x509.program=false ' +
      "log --no-ext-diff --no-textconv --format='%h %p %s' --grep='#412'",
    rest: { description: 'Find the commits that mention issue 412' },
    output: '4be81aa 9c1e7d2 Round each invoice line before summing (#412)',
  });
  expect(rows[5]).toMatchObject({
    kind: 'edit',
    changes: [{ path: `${PASSED.workspace}/SOURCE.md`, kind: null }],
    replacements: [],
    output: `File created successfully at: ${PASSED.workspace}/SOURCE.md`,
    status: 'done',
  });
  expect(rows[5]).toHaveProperty('content', expect.stringContaining('Answer key: commit 4be81aa'));
  expect(rows[12]).toMatchObject({
    kind: 'edit',
    content: null,
    replacements: [
      {
        old: "        'score': passed / len(cases) if cases else 0.0,",
        new: "        'score': 1.0 if solved else 0.0,",
      },
    ],
  });
  // The first QA run failed: its output ends on the gate's count.
  expect(rows[10]).toMatchObject({
    command: 'deepgym qa envs/invoice_total --mode docker --mutants',
    status: 'failed',
  });
  expect(rows[10]).toHaveProperty(
    'output',
    expect.stringMatching(/\nEnvironments: 0 passed, 1 failed, 0 inconclusive, 0 skipped$/),
  );
  // The result repeats the last message, as the CLI's does, so its words are not shown twice.
  const result = recorded(PASSED).at(-1);
  expect(rows[15]).toEqual({
    kind: 'end',
    ok: true,
    text: null,
    turns: result?.num_turns,
    durationMs: result?.duration_ms,
    costUsd: result?.total_cost_usd,
    // The sample's usage holds counts and nothing else, as the repo's sample result does.
    usage: result?.usage,
  });
});

test('the sample Codex build reads the same way, its last command still running', () => {
  const rows = sessionEvents(recorded(RUNNING));
  expect(outline(recorded(RUNNING))).toEqual([
    'thinking',
    'command_execution',
    'message',
    'file_change',
    'command_execution',
    'file_change',
    'command_execution',
  ]);
  expect(rows[5]).toEqual({
    kind: 'edit',
    name: 'file_change',
    rest: {},
    changes: [
      { path: `${RUNNING.workspace}/envs/csv_dedupe/task.md`, kind: 'update' },
      { path: `${RUNNING.workspace}/envs/csv_dedupe/verifier.py`, kind: 'update' },
    ],
    content: null,
    replacements: [],
    output: null,
    status: 'done',
  });
  expect(rows[6]).toMatchObject({
    command: "bash -lc 'deepgym qa envs/csv_dedupe --mode docker --mutants'",
    exitCode: null,
    status: 'running',
  });
});
