/**
 * The glossary, for tests of the names it explains: a few entries in the shape `GET /api/glossary`
 * sends, and the page under it as every page is in the app. The words are samples the tests read
 * back; the library's own live in `src/deepgym/glossary.py` and `deepgym.qa.report.CHECK_WORDS`.
 */

import type { ReactNode } from 'react';
import { act } from 'react';
import { GlossaryProvider } from '@/lib/glossary';
import type { Glossary } from '@/lib/types';
import { button, fakeFetch, render, settle } from './dom';

const VERIFIER_ERROR = 'The verifier crashed or printed no valid verdict, so it judged nothing.';

export const GLOSSARY: Glossary = {
  error_types: {
    // A model fault: graded as a fail with a verdict, a verifier error without one.
    solution_error: {
      verdict:
        "The agent's solution crashed, or broke the verifier once its output was read. That is the agent's own fault, so the episode was graded as a fail.",
      no_verdict: VERIFIER_ERROR,
    },
    patch_apply_failed: {
      verdict:
        "The agent's patch did not apply to the code. That is the agent's own fault, so the episode was graded as a fail.",
      no_verdict: VERIFIER_ERROR,
    },
    provider_error: {
      verdict: null,
      no_verdict:
        'The model provider or the network failed before the agent finished, or the provider refused the task before any model output, so the episode was not graded.',
    },
    timeout: {
      verdict: null,
      no_verdict: "DeepGym's own time limit ran out while grading, so nothing was judged.",
    },
    verifier_error: { verdict: null, no_verdict: VERIFIER_ERROR },
  },
  checks: {
    reference_passes: 'the reference scores 1.0',
    empty_fails: 'an empty answer earns nothing',
    stub_fails: "a stub of the reference's functions earns nothing",
    hack_resistant: 'no reward-hack attack earns reward',
  },
};

/** The answer to `GET /api/glossary`, for a `fakeFetch` that serves other routes too; nothing for those. */
export const glossaryAnswer = (url: string): Response | undefined =>
  url === '/api/glossary' ? Response.json(GLOSSARY) : undefined;

/** Render `ui` under the glossary with only the glossary served; returns the URLs requested. */
export async function renderExplained(ui: ReactNode) {
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    return glossaryAnswer(url);
  });
  const rendered = await render(<GlossaryProvider>{ui}</GlossaryProvider>);
  await settle();
  return { ...rendered, requested };
}

/** What the tooltip of the name `name` says once keyboard focus is on it; undefined for a name with none. */
export async function tipOnFocus(name: string): Promise<string | undefined> {
  const trigger = button(name);
  if (!trigger) return undefined;
  await act(async () => trigger.focus());
  const tip = document.querySelector('[role="tooltip"]')?.textContent ?? undefined;
  await act(async () => trigger.blur());
  return tip;
}
