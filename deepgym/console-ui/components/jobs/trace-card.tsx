'use client';

import Link from 'next/link';
import { useEffect, useRef, useState } from 'react';
import { Badge } from '@/components/affect/badge-clean';
import { Card, CardContent, CardHeader } from '@/components/affect/card-clean';
import { useScreenshot } from '@/components/replay/screenshot-viewer';
import { JudgedScore } from '@/components/ui/status-badge';
import { formatDuration, plural, timeAgo } from '@/lib/format';
import { episodeName, NO_REASON, thumbnailPath } from '@/lib/job-stats';
import type { JobEpisode } from '@/lib/types';
import { isActive } from '@/lib/verdict';
import { EpisodeChip, episodeTitle, traceHref } from './results-grid';

/** The run's screen, fetched only once the card has come on screen. */
function Thumbnail({ episode, label }: { episode: JobEpisode; label: string }) {
  const frame = useRef<HTMLDivElement>(null);
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    if (!frame.current) return;
    const observer = new IntersectionObserver((entries) => {
      if (!entries.some((entry) => entry.isIntersecting)) return;
      setSeen(true);
      observer.disconnect();
    });
    observer.observe(frame.current);
    return () => observer.disconnect();
  }, []);
  const path = thumbnailPath(episode);
  const { url, error } = useScreenshot(seen ? path : null);
  // Without a step count the screen is the run's first, from before the agent acted: it says so.
  const first = typeof episode.steps !== 'number';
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
        isActive(episode) ? (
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

/** The run's verdict and score, "no verdict" and why, or its status while it has not finished. */
function Verdict({ episode }: { episode: JobEpisode }) {
  return (
    <>
      <EpisodeChip episode={episode} why />
      <JudgedScore run={episode} className="text-body-2-medium" />
      {episode.has_verdict === false && !episode.error_type && (
        <span className="text-caption-1-regular text-text-secondary">{NO_REASON}</span>
      )}
    </>
  );
}

interface TraceCardProps {
  episode: JobEpisode;
  /** Show the run's screen: only a computer-use job records one. */
  screen: boolean;
}

/**
 * One run of a job as a card in a list: its screen (computer-use jobs), environment and repeat,
 * step count, verdict and score or "no verdict" and why, then how long it took and when. The whole
 * card opens the trace; a run with no trace yet shows its status and links nowhere.
 */
export function TraceCard({ episode, screen }: TraceCardProps) {
  const label = episodeName(episode);
  const when = episode.finished_at ?? episode.started_at;
  const timing = [episode.duration_ms !== null && formatDuration(episode.duration_ms), when && timeAgo(when)]
    .filter(Boolean)
    .join(', ');
  // The name's tooltip: why the run stopped and its error.
  const title = episodeTitle(episode);
  const name = <span className="font-mono">{label}</span>;
  return (
    <Card as="li" interactive={episode.trace_id !== null}>
      {screen && <Thumbnail episode={episode} label={label} />}
      <CardHeader
        titleAs="p"
        title={
          episode.trace_id ? (
            // The card stretches a link in its title over itself, so all of it opens the trace.
            <Link href={traceHref(episode.trace_id)} prefetch={false} title={title}>
              {name}
            </Link>
          ) : (
            <span title={title}>{name}</span>
          )
        }
        action={typeof episode.steps === 'number' && <Badge>{plural(episode.steps, 'step')}</Badge>}
      />
      <CardContent>
        <div className="flex flex-col gap-2">
          <div className="flex min-h-5 flex-wrap items-center gap-1.5">
            <Verdict episode={episode} />
          </div>
          {timing && <span className="text-caption-1-regular text-text-tertiary">{timing}</span>}
        </div>
      </CardContent>
    </Card>
  );
}
