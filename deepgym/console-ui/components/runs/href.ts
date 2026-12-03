/**
 * The Runs list on the solution runs of one environment or one provider. Runs opens on model runs,
 * so a link that means the reference's and pasted solutions' runs names their chip.
 */
export const solutionRunsHref = (filter: { environment: string } | { provider: string }): string =>
  `/runs/?${new URLSearchParams({ kind: 'solutions', ...filter })}`;
