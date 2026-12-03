/**
 * The files of the `csv_dedupe` gym by path from the workspace down, as far as the agent of the
 * sample build still running has written them.
 */

/** What a Codex build still running has written so far: the evidence and the task. */
export const CSV_FILES: Record<string, string> = {
  'SOURCE.md': `# Source

Request: https://git.example.com/tools/csv-tools/issues/88, "dedupe drops the wrong row", opened 2026-05-19
Answer key: the change that closed it on 2026-05-22 keeps the first row of each key.
`,
  'envs/csv_dedupe/task.md': `# dedupe drops the wrong row

\`dedupe.py\` reads CSV on stdin and writes it to stdout without repeated keys. Keep the first row of each key.
`,
};
