import type { ReactNode } from 'react';
import { CopyButton } from '@/components/ui/copy-button';
import { Dash } from '@/components/ui/dash';

export interface Fact {
  label: string;
  value: string | number | boolean | null | undefined;
  /** Offer a copy button (ids, hashes, digests). */
  copy?: boolean;
  /** Said in place of a missing value, where there is more to say than that it is missing. */
  missing?: string;
  /** Draws a recorded value that is more than its text, such as a name that explains itself. */
  show?: (text: string) => ReactNode;
}

const shown = (value: Fact['value']) =>
  value === null || value === undefined || value === '' ? null : String(value);

/**
 * Labelled values, one to a row: a recorded value in mono, with a copy button where it is one to
 * paste, and quiet words where the trace has none.
 */
export function FactList({ facts }: { facts: Fact[] }) {
  return (
    <dl className="grid grid-cols-[minmax(6rem,auto)_minmax(0,1fr)] gap-x-4 gap-y-1.5 text-caption-1-medium">
      {facts.map(({ label, value, copy, missing, show }) => {
        const text = shown(value);
        return (
          <div key={label} className="col-span-2 grid grid-cols-subgrid items-start">
            <dt className="pt-0.5 text-text-tertiary">{label}</dt>
            <dd className="flex min-w-0 items-start gap-1">
              <span
                className={
                  text === null ? 'pt-0.5 text-text-tertiary' : 'pt-0.5 font-mono break-all text-text-primary'
                }
              >
                {text === null ? (missing ?? <Dash />) : (show?.(text) ?? text)}
              </span>
              {/* Always shown: a hover-only button cannot be reached by touch. */}
              {copy && text !== null && (
                <CopyButton text={text} label={`Copy ${label.toLowerCase()}`} className="shrink-0" />
              )}
            </dd>
          </div>
        );
      })}
    </dl>
  );
}
