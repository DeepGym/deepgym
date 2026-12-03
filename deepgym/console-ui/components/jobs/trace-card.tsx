'use client';

import Link from 'next/link';
import type { ReactNode } from 'react';
import { Badge } from '@/components/affect/badge-clean';
import { Card, CardContent, CardHeader } from '@/components/affect/card-clean';
import { useInView } from '@/components/replay/use-in-view';
import { useScreenshot } from '@/components/replay/use-screenshot';
import { JudgedScore } from '@/components/ui/status-badge';
import { formatDuration, plural, timeAgo } from '@/lib/format';
import { episodeName, NO_REASON, thumbnailPath } from '@/lib/job-stats';
import type { JobEpisode } from '@/lib/types';
import { isActive } from '@/lib/verdict';
import { EpisodeChip, episodeTitle, traceHref } from './results-grid';

/** The screen a card shows for a run on a desktop. */
interface CardScreen {
  /** API path of its screenshot; null when there is none to ask for. */
  path: string | null;
  /** The screenshot is the run's first, from before the agent acted, not its last. */
  first?: boolean;
  /** The run is still going, so a screen with no path may yet come. */
  active?: boolean;
}

/** The run's screen, fetched only once the card has come on screen. */
function Thumbnail({ screen: { path, first, active }, label }: { screen: CardScreen; label: string }) {
  const [frame, seen] = useInView<HTMLDivElement>({ once: true });
  const { url, error } = useScreenshot(seen ? path : null);
  return (
    <div
      ref={frame}
      className="relative flex aspect-video items-center justify-center overflow-hidden rounded-md bg-background-secondary-default text-caption-1-regular text-text-tertiary"
    >
      {url ? (
        <>
          {/* biome-ignore lint/performance/noImgElement: static export shows API screenshots as-is; next/image can't optimise them. */}
          <img
            src={url}
            alt={`${first ? 'First' : 'Last'} screen of ${label}`}
            className="h-full w-full object-cover object-top"
          />
          {first && (
            <span className="absolute start-1.5 bottom-1.5 rounded-sm bg-background-primary-default px-1.5 py-0.5 text-caption-2-medium text-text-secondary">
              First screen
            </span>
          )}
        </>
      ) : path === null ? (
        // A run that stopped with no trace has no screen to wait for.
        active ? (
          'No screen yet'
        ) : (
          'No screen'
        )
      ) : (
        error && 'No screenshot'
      )}
    </div>
  );
}

interface TraceCardProps {
  /** The trace the card opens; null for a run with no trace yet, whose card links nowhere. */
  traceId: string | null;
  /** What the card is called. */
  name: string;
  /** Set when the name is made of ids, as a job's run is: it is set in mono. */
  mono?: boolean;
  /** A quiet line under the name. */
  description?: string;
  /** The name's tooltip: what the card has no room for. */
  hint?: string;
  /** The run's screen, for a run on a desktop. */
  screen?: CardScreen;
  /** Steps taken; left out when not recorded. */
  steps?: number | null;
  /** Its verdict and score, or "no verdict" and why. */
  verdict: ReactNode;
  /** How long it took; null until it ends. */
  durationMs: number | null;
  /** When it ended, or started if it has not; null before it starts. */
  when: string | null;
}

/**
 * One run as a card in a list, as the job page and the traces list show it: its screen on a
 * desktop, its name, step count, verdict and score or "no verdict" and why, then how long it took
 * and when. The whole card opens the trace; a run with no trace yet links nowhere.
 */
export function TraceCard(props: TraceCardProps) {
  const { traceId, name, mono, description, hint, screen, steps, verdict, durationMs, when } = props;
  const label = mono ? <span className="font-mono">{name}</span> : name;
  const timing = [durationMs !== null && formatDuration(durationMs), when && timeAgo(when)]
    .filter(Boolean)
    .join(', ');
  return (
    <Card as="li" interactive={traceId !== null}>
      {screen && <Thumbnail screen={screen} label={name} />}
      <CardHeader
        titleAs="p"
        title={
          traceId ? (
            // The card stretches a link in its title over itself, so all of it opens the trace.
            <Link href={traceHref(traceId)} prefetch={false} title={hint}>
              {label}
            </Link>
          ) : (
            <span title={hint}>{label}</span>
          )
        }
        description={description}
        action={typeof steps === 'number' && <Badge>{plural(steps, 'step')}</Badge>}
      />
      <CardContent>
        <div className="flex flex-col gap-2">
          <div className="flex min-h-5 flex-wrap items-center gap-1.5">{verdict}</div>
          {timing && <span className="text-caption-1-regular text-text-tertiary">{timing}</span>}
        </div>
      </CardContent>
    </Card>
  );
}

/** A job's run as a card: named by its environment and repeat, with its screen on a computer-use job. */
export function EpisodeCard({ episode, screen }: { episode: JobEpisode; screen: boolean }) {
  return (
    <TraceCard
      traceId={episode.trace_id}
      name={episodeName(episode)}
      mono
      // Why the run stopped and its error.
      hint={episodeTitle(episode)}
      screen={
        screen
          ? {
              path: thumbnailPath(episode),
              first: typeof episode.steps !== 'number',
              active: isActive(episode),
            }
          : undefined
      }
      steps={episode.steps}
      verdict={
        <>
          <EpisodeChip episode={episode} why />
          <JudgedScore run={episode} className="text-body-2-medium" />
          {episode.has_verdict === false && !episode.error_type && (
            <span className="text-caption-1-regular text-text-secondary">{NO_REASON}</span>
          )}
        </>
      }
      durationMs={episode.duration_ms}
      when={episode.finished_at ?? episode.started_at}
    />
  );
}
