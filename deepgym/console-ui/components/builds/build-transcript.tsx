'use client';

import type { ReactNode } from 'react';
import { ThinkingLoader } from '@/components/affect/thinking-loader-clean';
import { ExpandableText } from '@/components/traces/expandable-text';
import { MoreLines } from '@/components/traces/more-lines';
import { CommandLine } from '@/components/ui/command-line';
import { EmptyState } from '@/components/ui/empty-state';
import { formatCost, formatDuration, plural } from '@/lib/format';
import { fields, text } from '@/lib/json-fields';
import type { JsonValue } from '@/lib/types';
import { cx } from '@/utils/cx';
import { agentLabel, isBuilding } from './build';
import { SessionCall } from './session-call';
import { sessionEvents } from './session-events';
import type { SessionEvent } from './session-types';
import { QUIET_TEXT, TEXT_TONE } from './text-tone';
import type { BuildDetail, RawEvent } from './types';
import { useFollowEnd } from './use-follow-end';

type EndRow = Extract<SessionEvent, { kind: 'end' }>;

/** What the Session tab says while a recorded build has sent no event. */
const WAITING = "Waiting for the agent's first event";

/** How the session ended, in one quiet line, then the CLI's last words when no message said them. */
function SessionEnd({ row }: { row: EndRow }) {
  const { turns, durationMs, costUsd, usage } = row;
  const facts = [
    turns !== null && plural(turns, 'turn'),
    durationMs !== null && formatDuration(durationMs),
    costUsd !== null && formatCost(costUsd),
    // Each count under the CLI's own name for it, singular for one: "cached_input_tokens" reads
    // "1 cached input token" or "2 cached input tokens".
    ...Object.entries(usage ?? {}).map(([name, tokens]) =>
      plural(tokens, name.replaceAll('_', ' ').replace(/s$/, '')),
    ),
  ].filter((fact) => fact !== false);
  return (
    <div className="flex flex-col gap-1">
      <p className={cx(QUIET_TEXT, 'tabular-nums', !row.ok && 'text-verdict-fail')}>
        {row.ok ? 'Session ended' : 'Session ended with an error'}
        {facts.length > 0 && `: ${facts.join(', ')}`}
      </p>
      {row.text !== null && <ExpandableText text={row.text} />}
    </div>
  );
}

/**
 * A row that is not the agent speaking, under a label only a screen reader gets. The eye tells such
 * a row from a message by the rule beside it, its tone or its typeface; the label says it in a word.
 */
function Labeled({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div>
      <span className="sr-only">{label}: </span>
      {children}
    </div>
  );
}

/** What an event or a part of one is, in the CLI's words: Codex names it on the item inside the event. */
function eventType(value: JsonValue): string {
  const event = fields(value);
  const type = text(fields(event?.item)?.type) ?? text(event?.type) ?? 'no type';
  const subtype = text(event?.subtype);
  return subtype === null ? type : `${type} ${subtype}`;
}

/** One row: plain text for what the agent said, a line that opens for what it did, quiet text for the rest. */
function Row({ row, over, build }: { row: SessionEvent; over: boolean; build: BuildDetail }) {
  switch (row.kind) {
    case 'start':
      return (
        <p className={QUIET_TEXT}>
          Session started
          {row.model !== null && (
            <>
              {' with '}
              <code className="font-mono">{row.model}</code>
            </>
          )}
        </p>
      );
    case 'message':
      return <ExpandableText text={row.text} />;
    case 'thinking':
      return (
        <Labeled label="Thinking">
          <ExpandableText
            text={row.text}
            className={cx('border-s border-separator-border ps-3', TEXT_TONE.secondary)}
          />
        </Labeled>
      );
    case 'command':
    case 'edit':
    case 'tool':
      return <SessionCall row={row} over={over} workspace={build.workspace} />;
    case 'notice':
      return (
        <Labeled label="Notice">
          <ExpandableText text={row.text} className={cx(TEXT_TONE.caption, TEXT_TONE.tertiary)} />
        </Labeled>
      );
    case 'error':
      return <ExpandableText text={`Error: ${row.message}`} className={TEXT_TONE.fail} />;
    case 'end':
      return <SessionEnd row={row} />;
    case 'stdout':
      return (
        <Labeled label="CLI output">
          <ExpandableText text={row.text} mono className={TEXT_TONE.secondary} />
        </Labeled>
      );
    case 'raw':
      return (
        <MoreLines
          summary={`${agentLabel(build.agent)} event we don't know yet: ${eventType(row.value)}`}
          text={JSON.stringify(row.value, null, 2)}
          mono
          className={QUIET_TEXT}
        />
      );
  }
}

/** The rows of a recorded session and, while the agent may still write, a working row the page follows. */
function Rows({ build, events }: { build: BuildDetail; events: RawEvent[] }) {
  const rows = sessionEvents(events);
  // A build can go on after its session ended. The CLI then starts again, and what came before is over.
  const begun = rows.findLastIndex((row) => row.kind === 'start');
  // The agent may still write: the build runs and the CLI has not said the session is over.
  const live = isBuilding(build) && !rows.some((row, index) => row.kind === 'end' && index > begun);
  const end = useFollowEnd(live);

  return (
    <>
      {rows.length === 0 && <EmptyState title={live ? WAITING : 'The agent wrote nothing to its output'} />}
      {/* ponytail: each poll reads every event again. Window the list if sessions reach thousands of rows. */}
      {rows.map((row, index) => (
        <Row key={index} row={row} over={!live || index < begun} build={build} />
      ))}
      {live && rows.length > 0 && (
        <div>
          <ThinkingLoader phases={[`${agentLabel(build.agent)} is working`]} variant="plain" size="sm" />
        </div>
      )}
      <span ref={end} aria-hidden className="pointer-events-none absolute bottom-0 size-px" />
    </>
  );
}

/** Why there is no session to read, in one line; with the command that records one when that helps. */
function NoSession({ build }: { build: BuildDetail }) {
  const building = isBuilding(build);
  // A recorded build sends its events as soon as it has any.
  if (build.headless) {
    return <EmptyState title={building ? WAITING : 'This build kept no session'} />;
  }
  return (
    <EmptyState title={building ? 'This session is not recorded' : 'This session was not recorded'}>
      <span>
        Add <code className="font-mono text-text-primary">--headless</code> to record the next one:
      </span>
      <CommandLine text={`${build.command} --headless`} />
    </EmptyState>
  );
}

/**
 * The authoring session in reading order: what the agent said, the commands it ran and the files
 * it edited, following the newest event while the build runs. Says so in one line when there is
 * no session to read.
 */
export function BuildTranscript({ build }: { build: BuildDetail }) {
  return (
    <div className="relative flex flex-col gap-2">
      {build.session ? <Rows build={build} events={build.session.events} /> : <NoSession build={build} />}
    </div>
  );
}
