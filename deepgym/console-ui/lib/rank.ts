import { formatScore } from './format';

/**
 * The rank of each score on a leaderboard: one more than the scores above it, so equal scores share
 * a rank and the next rank counts every one of them. Null, a row with nothing judged, has no rank
 * and holds no place.
 */
export function sharedRanks(scores: (number | null)[]): (number | null)[] {
  // As the board shows them, so a rank never sets apart two rows that read the same score.
  const shown = scores.map((score) => (score === null ? null : Number(formatScore(score))));
  return shown.map((score) =>
    score === null ? null : 1 + shown.filter((other) => other !== null && other > score).length,
  );
}
