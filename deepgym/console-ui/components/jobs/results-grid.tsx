import Link from 'next/link';
import { Focusable } from 'react-aria-components';
import { Chip } from '@/components/base/badges/chip';
import { Tooltip, TooltipTrigger } from '@/components/base/tooltip/tooltip';
import { StatusBadge } from '@/components/ui/status-badge';
import { formatDuration, formatPercent, formatScore } from '@/lib/format';
import type { JobDetail, JobEpisode } from '@/lib/types';
import { cx } from '@/utils/cx';

/** The inspector's page for a recorded trace. */
export const traceHref = (traceId: string): string => `/traces/detail?id=${traceId}`;

/** What an episode's chip says on hover: why it stopped, its error type and error. */
function detail(episode: JobEpisode): string {
  const parts = [episode.termination ?? episode.status, episode.error_type, episode.error];
  return parts.filter(Boolean).join(' - ');
}

/** A run's verdict (pass or fail and its score), "no verdict", or its state while not finished. */
export function EpisodeChip({ episode }: { episode: JobEpisode }) {
  if (episode.has_verdict === null) return <StatusBadge status={episode.status} />;
  if (!episode.has_verdict) {
    return (
      <Chip variant="caption" color="yellow">
        no verdict
      </Chip>
    );
  }
  return (
    <Chip variant="caption" color={episode.passed ? 'lime' : 'rose'} className="gap-1 font-mono tabular-nums">
      {episode.passed ? 'pass' : 'fail'} {formatScore(episode.score)}
    </Chip>
  );
}

/** What hovering or focusing a run's chip previews: its verdict, how it stopped, how long it took and its error. */
function EpisodePreview({ episode }: { episode: JobEpisode }) {
  const stopped = [
    episode.termination && `stopped: ${episode.termination}`,
    episode.duration_ms !== null && formatDuration(episode.duration_ms),
  ]
    .filter(Boolean)
    .join(', ');
  const error = [episode.error_type, episode.error].filter(Boolean).join(': ');
  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-mono text-text-primary">
          {episode.environment} #{episode.repeat + 1}
        </span>
        <EpisodeChip episode={episode} />
      </div>
      {stopped && <span className="text-text-secondary">{stopped}</span>}
      {/* Clamped here; the trace shows the whole error. */}
      {error && <span className="line-clamp-6 font-mono break-words text-text-error-primary">{error}</span>}
      <span className="text-text-tertiary">Opens the trace</span>
    </div>
  );
}

function EpisodeCell({ episode }: { episode: JobEpisode }) {
  const label = `${episode.environment} #${episode.repeat + 1}: ${detail(episode)}`;
  if (!episode.trace_id) {
    return (
      <span title={label}>
        <EpisodeChip episode={episode} />
      </span>
    );
  }
  return (
    <TooltipTrigger>
      <Focusable>
        <Link
          href={traceHref(episode.trace_id)}
          prefetch={false}
          aria-label={`Trace of ${label}`}
          className="inline-flex rounded-full outline-none focus-visible:ring-2 focus-visible:ring-border-focus-ring"
        >
          <EpisodeChip episode={episode} />
        </Link>
      </Focusable>
      <Tooltip className="max-w-80">
        <EpisodePreview episode={episode} />
      </Tooltip>
    </TooltipTrigger>
  );
}

const HEAD = 'px-3 py-2 text-section-label font-normal text-text-tertiary whitespace-nowrap';
const CELL = 'px-3 py-2 whitespace-nowrap';

/**
 * Every episode, one row per environment and one column per repeat, each chip linking to its
 * trace; then the environment's pass@1, mean score (judged episodes only) and no-verdict count.
 */
export function ResultsGrid({ job }: { job: JobDetail }) {
  const byEnvironment = Map.groupBy(job.episodes, (episode) => episode.environment);
  const repeats = Array.from({ length: job.repeats }, (_, index) => index);
  return (
    <div className="scrollbar-thin overflow-x-auto">
      <table className="w-full text-start text-body-2-medium">
        <thead className="border-b border-separator-border">
          <tr>
            <th scope="col" className={cx(HEAD, 'text-start')}>
              Environment
            </th>
            {repeats.map((index) => (
              <th key={index} scope="col" className={cx(HEAD, 'text-start')}>
                #{index + 1}
              </th>
            ))}
            <th scope="col" className={cx(HEAD, 'text-end')}>
              pass@1
            </th>
            <th scope="col" className={cx(HEAD, 'text-end')}>
              Mean
            </th>
            <th scope="col" className={cx(HEAD, 'text-end')}>
              No verdict
            </th>
          </tr>
        </thead>
        <tbody>
          {job.environment_stats.map((stats) => (
            <tr key={stats.environment} className="border-b border-separator-border last:border-0">
              <th scope="row" className={cx(CELL, 'text-start font-mono text-text-primary')}>
                {stats.environment}
              </th>
              {byEnvironment.get(stats.environment)?.map((episode) => (
                <td key={episode.repeat} className={CELL}>
                  <EpisodeCell episode={episode} />
                </td>
              ))}
              <td className={cx(CELL, 'text-end font-mono text-text-primary')}>
                {formatPercent(stats.pass_at_1)}
              </td>
              <td className={cx(CELL, 'text-end font-mono text-text-secondary')}>
                {formatScore(stats.mean_score)}
              </td>
              <td
                className={cx(
                  CELL,
                  'text-end font-mono',
                  stats.no_verdict > 0 ? 'text-status-yellow-text' : 'text-text-secondary',
                )}
              >
                {stats.no_verdict}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
