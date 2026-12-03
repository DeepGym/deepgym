import type { Provenance } from '@/lib/types';
import type { Fact } from './fact-list';

/** The file hashes a trace records of its environment, each with the label it is listed under. */
export const ENV_HASHES = [
  ['environment_sha256', 'Environment'],
  ['task_sha256', 'Task'],
  ['verifier_sha256', 'Verifier'],
  ['step_verifier_sha256', 'Step verifier'],
  ['reference_sha256', 'Reference'],
] as const;

const hash = (label: string, value: string | null, missing = 'not recorded'): Fact => ({
  label,
  value,
  copy: true,
  missing,
});

/**
 * The hashes a run was judged against, in the order a person compares two runs: two runs with the
 * same hashes were graded by the same environment, task and verifier.
 */
export const judgedAgainst = ({ env }: Provenance): Fact[] => [
  ...ENV_HASHES.map(([key, label]) =>
    // Most environments have no step verifier, so its hash is not a gap in the record.
    hash(label, env[key], key === 'step_verifier_sha256' ? 'none: no step verifier ran' : undefined),
  ),
  hash('Image digest', env.image_digest, env.digest_unavailable ?? undefined),
  hash('Snapshot', env.snapshot),
];
