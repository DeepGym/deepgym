'use client';

import { Select } from '@/components/affect/select-clean';
import { Notice } from '@/components/ui/notice';
import { useApi } from '@/lib/api';
import { RUN_MODES, type RunMode } from '@/lib/types';

const PROVIDERS = RUN_MODES.map((value) => ({ value, label: value }));

/** Whether DeepGym refuses to run untrusted code on its own machine: it was started without --allow-local-exec. */
export function useLocalExecOff(): boolean {
  const { data: config } = useApi<{ local_custom_code: boolean }>('/runs/config');
  return config?.local_custom_code === false;
}

interface ProviderSelectProps {
  label: string;
  value: RunMode;
  onChange: (mode: RunMode) => void;
}

/** Where the code runs: on this machine, or in a sandbox of one of the providers. */
export function ProviderSelect({ label, value, onChange }: ProviderSelectProps) {
  return (
    <Select label={label} options={PROVIDERS} value={value} onChange={(next) => onChange(next as RunMode)} />
  );
}

interface LocalExecNoticeProps {
  mode: RunMode;
  /** What would run on this machine, as in "Local runs of custom code are disabled". */
  what: string;
}

/**
 * Says that `mode` would run code on this machine while that is off, and the two ways around it.
 * Nothing for a provider that never runs here.
 */
export function LocalExecNotice({ mode, what }: LocalExecNoticeProps) {
  if (mode !== 'local' && mode !== 'auto') return null;
  return (
    <Notice tone="warning">
      Local runs of {what} are disabled. Pick docker, apple, daytona, modal or e2b, or start DeepGym with{' '}
      <code className="font-mono">deepgym console --allow-local-exec</code>.
      {mode === 'auto' && ' Auto runs locally unless DAYTONA_API_KEY is set.'}
    </Notice>
  );
}
