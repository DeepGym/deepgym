import type { EnvironmentSummary } from './types';

/**
 * Whether the server lists `env` as a Harbor task: by its type and its tag, as DeepGym's Harbor
 * loader registers one. The tag alone is no proof: an author may give it to a gym about harbors.
 */
export const isHarborTask = ({ type, tags }: EnvironmentSummary): boolean =>
  type === 'tool-use' && tags.includes('harbor');
