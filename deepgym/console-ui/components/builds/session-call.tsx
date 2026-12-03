'use client';

import { RiArrowDownSLine } from '@remixicon/react';
import { useId, useState } from 'react';
import { Badge } from '@/components/affect/badge-clean';
import { CodeBlock } from '@/components/affect/code-block-clean';
import { Collapse } from '@/components/ui/collapse';
import { type DiffLine, lineDiff } from '@/lib/line-diff';
import type { JsonValue } from '@/lib/types';
import { cx } from '@/utils/cx';
import { statusLabel } from './build';
import { FileText } from './file-text';
import type { CallStatus, Replacement, SessionEvent } from './session-types';
import { QUIET_TEXT } from './text-tone';

type CallRow = Extract<SessionEvent, { status: CallStatus }>;

const MARK = { ctx: ' ', add: '+', del: '-' } satisfies Record<DiffLine['type'], string>;

/** Codex names an item by its type; the line says the same in a word. A Claude Code tool keeps its name. */
const CODEX_NAME = new Map([
  ['command_execution', 'Command'],
  ['file_change', 'Files'],
]);

/** Past this height a block scrolls inside itself: long text is folded, never cut. */
const BLOCK_HEIGHT = '24rem';

/**
 * One swap as a diff, every line of both texts: a removed line after "-", an added one after "+",
 * a kept one after a space.
 */
const diffText = ({ old, new: next }: Replacement): string =>
  lineDiff(old, next)
    .map((line) => MARK[line.type] + line.text)
    .join('\n');

/** A field that holds lines of text: it gets a block of its own, where it reads and copies as written. */
const isLines = (value: JsonValue): value is string => typeof value === 'string' && value.includes('\n');

/** A path as the Files tab names it: from the workspace down. One outside the workspace stays whole. */
const fromWorkspace = (path: string, workspace: string): string =>
  path.startsWith(`${workspace}/`) ? path.slice(workspace.length + 1) : path;

/** The one line of a call: the command, the files, or the tool's input (alone when it is one text). */
function callSummary(row: CallRow, workspace: string): string {
  switch (row.kind) {
    case 'command':
      return row.command;
    case 'edit':
      return row.changes
        .map(({ path, kind }) => (kind === null ? '' : `${kind} `) + fromWorkspace(path, workspace))
        .join(', ');
    case 'tool': {
      const values = Object.values(row.rest);
      const only = values.length === 1 ? values[0] : null;
      return typeof only === 'string' ? fromWorkspace(only, workspace) : JSON.stringify(row.rest);
    }
  }
}

interface SessionCallProps {
  row: CallRow;
  /** The session is over, so a call still without an answer will not get one. */
  over: boolean;
  /** The build's workspace: the line names a path under it from there down. */
  workspace: string;
}

/** How far the call got, in a word. A call that returned as it should carries no mark. */
function CallMark({ row, over }: Pick<SessionCallProps, 'row' | 'over'>) {
  if (row.status === 'done') return null;
  if (row.status === 'failed') return <Badge tone="danger">failed</Badge>;
  // A status of the CLI's that this page has no reading for, in the CLI's own words.
  if (row.status !== 'running') return <Badge>{statusLabel(row.status)}</Badge>;
  return over ? (
    <Badge>no result</Badge>
  ) : (
    <Badge tone="info" live>
      running
    </Badge>
  );
}

/**
 * All of one call: what it was given (the command, the files with the text written or the lines
 * swapped, every other field), then what came back. A block of text copies it as it arrived. Two
 * blocks are drawn from what arrived instead: the swaps of an edit as a diff, and the fields that
 * hold no lines of text together as JSON.
 */
function CallBody({ row, over, workspace }: SessionCallProps) {
  const [first] = row.kind === 'edit' ? row.changes : [];
  const fields = Object.entries(row.rest);
  const texts = fields.filter((field): field is [string, string] => isLines(field[1]));
  const others = Object.fromEntries(fields.filter(([, value]) => !isLines(value)));
  // A tool with nothing to show above still shows its input, empty or not.
  const whole = row.kind === 'tool' && texts.length === 0;
  return (
    <div className="flex flex-col gap-2 border-t border-separator-border p-3">
      {row.kind === 'command' && (
        <CodeBlock code={row.command} filename="Command" language="bash" wrap maxHeight={BLOCK_HEIGHT} />
      )}
      {row.kind === 'edit' && (
        <>
          <ul className="font-mono text-body-2-regular text-text-primary">
            {row.changes.map(({ path, kind }, index) => (
              <li key={index} className="break-all">
                {kind !== null && <span className="text-text-secondary">{kind} </span>}
                {path}
              </li>
            ))}
          </ul>
          {first && row.content !== null && (
            <FileText
              path={fromWorkspace(first.path, workspace)}
              text={row.content}
              label="Written"
              maxHeight={BLOCK_HEIGHT}
            />
          )}
          {row.replacements.length > 0 && (
            <CodeBlock
              code={row.replacements.map(diffText).join('\n@@\n')}
              filename="Changed lines"
              maxHeight={BLOCK_HEIGHT}
            />
          )}
        </>
      )}
      {texts.map(([name, value]) => (
        <CodeBlock key={name} code={value} filename={name} wrap maxHeight={BLOCK_HEIGHT} />
      ))}
      {(whole || Object.keys(others).length > 0) && (
        <CodeBlock
          code={JSON.stringify(others, null, 2)}
          filename={whole ? 'Input' : 'Other fields'}
          language="json"
          wrap
          maxHeight={BLOCK_HEIGHT}
        />
      )}
      {/* Wrapped, as a terminal does it: a QA table is often wider than this column, and its last
          word is the verdict. */}
      {row.output && <CodeBlock code={row.output} filename="Output" wrap maxHeight={BLOCK_HEIGHT} />}
      {row.kind === 'command' && row.exitCode !== null && (
        <p className={cx(QUIET_TEXT, 'tabular-nums')}>Exit code {row.exitCode}</p>
      )}
      {row.status === 'running' && over && (
        <p className={QUIET_TEXT}>The session ended before this call returned.</p>
      )}
    </div>
  );
}

/**
 * One command, file edit or other tool call: a line that opens. The line names the call and says
 * how far it got; under it is all of the call. It is open while the call has no answer and when
 * it did not return as it should, until the reader opens or closes it: then it stays as they left it.
 *
 * The trace viewer draws a step with the vendored tool call card. A session's call cannot use it:
 * the card knows running, success and error, and a call here also ends with no result or in a
 * status of Codex's own; it times a running call from when the card appears, and the events carry
 * no start time; it prints text that parses as JSON again, re-indented, so a copy is not what
 * arrived; and it takes arguments and a result, with no place for a written file or changed lines.
 */
export function SessionCall({ row, over, workspace }: SessionCallProps) {
  const bodyId = useId();
  const [chosen, setChosen] = useState<boolean>();
  const open = chosen ?? row.status !== 'done';
  return (
    <div className="overflow-hidden rounded-md border border-separator-border">
      <button
        type="button"
        aria-expanded={open}
        aria-controls={bodyId}
        onClick={() => setChosen(!open)}
        className="flex min-h-9 w-full cursor-pointer items-center gap-2 px-3 text-start outline-none transition-colors hover:bg-background-secondary-hover focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-border-focus-ring"
      >
        <code className="shrink-0 font-mono text-caption-1-medium text-text-primary">
          {CODEX_NAME.get(row.name) ?? row.name}
        </code>
        <span className="min-w-0 flex-1 truncate text-body-2-regular text-text-secondary">
          {callSummary(row, workspace)}
        </span>
        <CallMark row={row} over={over} />
        <RiArrowDownSLine
          aria-hidden
          className={cx('size-3.5 shrink-0 text-text-tertiary transition-transform', open && 'rotate-180')}
        />
      </button>
      {/* The blocks are drawn only while the line is open: a long session has hundreds of calls. */}
      <Collapse open={open} id={bodyId}>
        {open && (
          // A reader at work inside the call has left it open: it does not close under them when
          // its answer arrives.
          // biome-ignore lint/a11y/noStaticElementInteractions: takes no input itself; it hears focus reach the blocks inside it.
          <div onFocus={() => setChosen(true)}>
            <CallBody row={row} over={over} workspace={workspace} />
          </div>
        )}
      </Collapse>
    </div>
  );
}
