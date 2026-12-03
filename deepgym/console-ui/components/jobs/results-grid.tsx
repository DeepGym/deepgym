import Link from 'next/link';
import { useId } from 'react';
import { HoverCard } from '@/components/affect/hover-card-clean';
import { ErrorTypeName } from '@/components/ui/explained-name';
import { NameLine } from '@/components/ui/name-column';
import { JudgedScore, NoVerdictCount, RunVerdictBadge, statusLabel } from '@/components/ui/status-badge';
import { formatDuration, formatPercent, formatScore } from '@/lib/format';
import { episodeName, outcome } from '@/lib/job-stats';
import type { JobDetail, JobEpisode } from '@/lib/types';
import { cx } from '@/utils/cx';

/** The inspector's page for a recorded trace. */
export const traceHref = (traceId: string): string => `/traces/detail/?id=${encodeURIComponent(traceId)}`;

/** A run in one line, for a tooltip: its name, then why it stopped, its error type and error. */
export function episodeTitle(episode: JobEpisode): string {
  // A run nothing judged stopped on an error: it has no verdict, and is never called failed.
  const state = episode.has_verdict === false ? 'no verdict' : statusLabel(episode.status);
  // The stop reason and the error type are often one word, which is said once.
  const parts = new Set([episode.termination ?? state, episode.error_type, episode.error]);
  return `${episodeName(episode)}: ${[...parts].filter(Boolean).join(' - ')}`;
}

/**
 * A run's error type and message on one line, or nothing when it has neither; the type explains
 * itself. Red is for a graded run that failed: a run nothing judged did not fail. `className` is
 * for layout.
 */
export function EpisodeError({ episode, className }: { episode: JobEpisode; className?: string }) {
  const { error_type: type, error } = episode;
  if (!type && !error) return null;
  const tone = episode.has_verdict === false ? 'text-text-secondary' : 'text-text-error-primary';
  return (
    <span className={cx(className, tone)}>
      {type && <ErrorTypeName errorType={type} hasVerdict={episode.has_verdict} />}
      {type && error && ': '}
      {error}
    </span>
  );
}

/**
 * A run's verdict badge: pass, partial or fail as the verdict strip draws it, "no verdict", or its
 * state while it has not finished. Why a run has no verdict follows the badge with `why`, for
 * whoever has the room for it.
 */
export function EpisodeChip({ episode, why = false }: { episode: JobEpisode; why?: boolean }) {
  return (
    <RunVerdictBadge
      run={why ? episode : { ...episode, error_type: null }}
      partial={outcome(episode) === 'partial'}
    />
  );
}

/** The badge, then the score of a graded run, as in "pass 1.00". A run nothing judged has no score. */
function EpisodeResult({ episode, id }: { episode: JobEpisode; id?: string }) {
  return (
    <span id={id} className="inline-flex items-center gap-1.5">
      <EpisodeChip episode={episode} />
      <JudgedScore run={episode} />
    </span>
  );
}

/** What resting on or focusing a run's chip previews: its verdict, how it stopped, how long it took and its error. */
function EpisodePreview({ episode }: { episode: JobEpisode }) {
  const stopped = [
    episode.termination && `stopped: ${episode.termination}`,
    episode.duration_ms !== null && formatDuration(episode.duration_ms),
  ]
    .filter(Boolean)
    .join(', ');
  return (
    <div className="flex flex-col gap-1.5 text-caption-1-regular">
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-mono text-body-2-medium text-text-primary">{episodeName(episode)}</span>
        <EpisodeResult episode={episode} />
      </div>
      {stopped && <span className="text-text-secondary">{stopped}</span>}
      {/* The whole error, scrolling when it is long. */}
      <EpisodeError
        episode={episode}
        className="scrollbar-thin max-h-40 overflow-y-auto font-mono break-words whitespace-pre-wrap"
      />
      <span className="text-text-tertiary">Opens the trace</span>
    </div>
  );
}

function EpisodeCell({ episode }: { episode: JobEpisode }) {
  const label = episodeTitle(episode);
  // The link is named by where it goes, so a screen reader gets its badge and score as its description.
  const resultId = useId();
  if (!episode.trace_id) {
    return (
      <span title={label}>
        <EpisodeResult episode={episode} />
      </span>
    );
  }
  return (
    <HoverCard content={<EpisodePreview episode={episode} />}>
      <Link
        href={traceHref(episode.trace_id)}
        prefetch={false}
        aria-label={`Trace of ${label}`}
        aria-describedby={resultId}
        className="inline-flex rounded-sm outline-none focus-visible:ring-2 focus-visible:ring-border-focus-ring"
      >
        <EpisodeResult episode={episode} id={resultId} />
      </Link>
    </HoverCard>
  );
}

// The first and the last cell of a row are inset 16px, in line with the card's title.
const INSET = 'px-3 first:ps-4 last:pe-4';
const HEAD = `h-8 ${INSET} text-caption-1-medium text-text-tertiary whitespace-nowrap`;
const CELL = `h-9 ${INSET} whitespace-nowrap`;
const FIGURE = 'text-end tabular-nums';
/** A column the grid leaves out where its card is too narrow for it. */
const WIDE = '@max-[40rem]:hidden';

/**
 * Every episode, one row per environment and one column per repeat, each chip linking to its
 * trace; then the environment's pass@1, mean score (judged episodes only) and no-verdict count.
 * In a card too narrow for a column per repeat the chips go under the environment's name and the
 * mean is left out, so the name, pass@1 and the no-verdict count are in view with no sideways
 * scroll.
 */
export function ResultsGrid({ job }: { job: JobDetail }) {
  const byEnvironment = Map.groupBy(job.episodes, (episode) => episode.environment);
  const repeats = Array.from({ length: job.repeats }, (_, index) => index);
  return (
    // The container the narrow layout measures: the card's own width, not the window's.
    <div className="@container">
      <div className="scrollbar-thin overflow-x-auto">
        <table className="w-full text-start text-body-2-regular">
          <thead className="border-b border-separator-border">
            <tr>
              <th scope="col" className={cx(HEAD, 'text-start')}>
                Environment
              </th>
              {repeats.map((index) => (
                <th key={index} scope="col" className={cx(HEAD, WIDE, 'text-start')}>
                  #{index + 1}
                </th>
              ))}
              <th scope="col" className={cx(HEAD, 'text-end')}>
                pass@1
              </th>
              <th scope="col" className={cx(HEAD, WIDE, 'text-end')}>
                Mean
              </th>
              <th scope="col" className={cx(HEAD, 'text-end')}>
                No verdict
              </th>
            </tr>
          </thead>
          <tbody>
            {job.environment_stats.map((stats) => {
              const runs = byEnvironment.get(stats.environment) ?? [];
              return (
                <tr key={stats.environment} className="border-b border-separator-border last:border-0">
                  {/* In a narrow card it takes the room the two figures leave; the name is a `NameLine`. */}
                  <th
                    scope="row"
                    className={cx(
                      CELL,
                      'text-start font-mono text-body-2-medium text-text-primary',
                      '@max-[40rem]:w-full @max-[40rem]:max-w-0 @max-[40rem]:py-1.5',
                    )}
                  >
                    <NameLine text={stats.environment} className="block" />
                    <span className="mt-1 hidden flex-wrap gap-x-2 gap-y-1 font-sans text-body-2-regular whitespace-normal @max-[40rem]:flex">
                      {runs.map((episode) => (
                        <EpisodeCell key={episode.repeat} episode={episode} />
                      ))}
                    </span>
                  </th>
                  {runs.map((episode) => (
                    <td key={episode.repeat} className={cx(CELL, WIDE)}>
                      <EpisodeCell episode={episode} />
                    </td>
                  ))}
                  <td className={cx(CELL, FIGURE, 'text-text-primary')}>{formatPercent(stats.pass_at_1)}</td>
                  <td className={cx(CELL, WIDE, FIGURE, 'text-text-secondary')}>
                    {formatScore(stats.mean_score)}
                  </td>
                  <td className={cx(CELL, FIGURE)}>
                    <NoVerdictCount count={stats.no_verdict} />
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
