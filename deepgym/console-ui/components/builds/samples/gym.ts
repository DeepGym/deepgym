/**
 * What a sample build says of the gym it made: the list of its files, and the folder of the copy
 * the gate checked.
 */

import type { BuildFile } from '@/components/builds/types';

export const listed = (files: Record<string, string>): BuildFile[] =>
  Object.entries(files).map(([path, text]) => ({ path, bytes: new TextEncoder().encode(text).length }));

/**
 * The copy of a gym the gate checked: its folder. The route names no environment for now, since
 * the Environments page opens a registered name and this folder is in no registry.
 */
export const delivered = (path: string) => ({ gym_path: path, environment: null });
