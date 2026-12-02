'use client';

import {
  type RemixiconComponentType,
  RiSettings3Line,
  RiSparkling2Line,
  RiToolsLine,
  RiUser3Line,
} from '@remixicon/react';
import { Card } from '@/components/ui/card';
import { CopyButton } from '@/components/ui/copy-button';
import type { TraceMessage } from '@/lib/types';
import { ExpandableText } from './expandable-text';

const ROLE: Record<TraceMessage['role'], { label: string; icon: RemixiconComponentType }> = {
  system: { label: 'System', icon: RiSettings3Line },
  user: { label: 'User', icon: RiUser3Line },
  assistant: { label: 'Assistant', icon: RiSparkling2Line },
  tool: { label: 'Tool', icon: RiToolsLine },
};

/** Token count and mean logprob, when the trace recorded them. */
function tokenNote({ token_ids, logprobs }: TraceMessage): string | null {
  if (!token_ids) return null;
  const count = `${token_ids.length} ${token_ids.length === 1 ? 'token' : 'tokens'}`;
  if (!logprobs?.length) return count;
  return `${count}, mean logprob ${(logprobs.reduce((sum, value) => sum + value, 0) / logprobs.length).toFixed(3)}`;
}

/** One model message on the card surface: its role, tokens and copy action in the header, then its whole text. */
export function TranscriptMessage({ message }: { message: TraceMessage }) {
  const { label, icon: Icon } = ROLE[message.role];
  const tokens = tokenNote(message);
  return (
    <article aria-label={`${label} message`}>
      <Card>
        <header className="-mt-1 mb-1.5 flex min-h-6 flex-wrap items-center gap-x-1.5 text-section-label text-text-tertiary">
          <Icon aria-hidden className="size-4 text-foreground-icon-secondary" />
          {label}
          <span className="ms-auto flex items-center gap-2">
            {tokens && <span>{tokens}</span>}
            <CopyButton
              text={message.content}
              label={`Copy ${label.toLowerCase()} message`}
              className="-me-1.5"
            />
          </span>
        </header>
        <ExpandableText text={message.content} mono={message.role === 'tool'} />
      </Card>
    </article>
  );
}
