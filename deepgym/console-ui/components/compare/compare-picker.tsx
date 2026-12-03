'use client';

import { useState } from 'react';
import { Button } from '@/components/affect/button-clean';
import { TextField } from '@/components/affect/text-field-clean';

/** What each side is: every delta on the page is B, the candidate, minus A, the baseline. */
const PART = { A: 'Baseline', B: 'Candidate' } as const;

interface EvalFieldProps {
  side: keyof typeof PART;
  value: string;
  onChange: (value: string) => void;
}

function EvalField({ side, value, onChange }: EvalFieldProps) {
  return (
    <TextField
      size="sm"
      aria-label={`Eval ${side}, the ${PART[side].toLowerCase()}`}
      placeholder={`${PART[side]} id`}
      // Set apart from the id: A and B are hex digits too.
      prefix={<span className="pe-1.5">{side}</span>}
      value={value}
      onChange={(event) => onChange(event.target.value)}
      inputClassName="font-mono"
      // Wide enough for a 12-character id; a longer one scrolls inside the field. Narrower on a
      // phone, so both fields and the button share one line at 390px, and no narrower than that:
      // next to a prefix the field keeps 6em for its value, and the letter is what gives way.
      className="w-32 sm:w-44"
    />
  );
}

interface ComparePickerProps {
  /** The evals in the URL, which the fields start from. */
  a: string | null;
  b: string | null;
  /** Both ids, trimmed, once both fields are filled in. */
  onCompare: (a: string, b: string) => void;
}

/**
 * The two evals to compare, typed or pasted as ids: no route lists evals to choose from yet.
 * Key it by the pair in the URL, so the fields follow back and forward.
 */
export function ComparePicker({ a, b, onCompare }: ComparePickerProps) {
  const [draftA, setDraftA] = useState(a ?? '');
  const [draftB, setDraftB] = useState(b ?? '');
  const [nextA, nextB] = [draftA.trim(), draftB.trim()];
  return (
    <form
      className="flex flex-wrap items-center gap-2"
      onSubmit={(event) => {
        event.preventDefault();
        if (nextA && nextB) onCompare(nextA, nextB);
      }}
    >
      <EvalField side="A" value={draftA} onChange={setDraftA} />
      <EvalField side="B" value={draftB} onChange={setDraftB} />
      <Button type="submit" size="sm" disabled={!nextA || !nextB}>
        Compare
      </Button>
    </form>
  );
}
