'use client';

import { RiPlayLine } from '@remixicon/react';
import { useState } from 'react';
import { CodeBlock } from '@/components/affect/code-block-clean';
import { FormField } from '@/components/affect/form-field-clean';
import { SegmentedControl } from '@/components/affect/segmented-control-clean';
import { TextArea } from '@/components/affect/text-area-clean';
import { FormDialog } from '@/components/ui/form-dialog';
import { Loading } from '@/components/ui/loading';
import { LoadError } from '@/components/ui/not-loaded';
import { Notice } from '@/components/ui/notice';
import { TextLink } from '@/components/ui/text-link';
import { api, envPath, errorText, useApi } from '@/lib/api';
import { formatDuration, plural } from '@/lib/format';
import type { EnvironmentDetail, EnvironmentSummary, RunMode, RunSummary } from '@/lib/types';
import { EnvPicker } from './env-picker';
import { KEEPS_GOING, useTypicalDuration } from './run-progress';
import { LocalExecNotice, ProviderSelect, useLocalExecOff } from './sandbox-provider';

interface NewRunDialogProps {
  open: boolean;
  /** Environment to preselect, e.g. from an environment's "New run" button. */
  initialEnv: string | null;
  /** Cancel: close without starting anything. */
  onClose: () => void;
  /** The started runs. The parent navigates to them, which also closes the dialog. */
  onCreated: (runs: RunSummary[]) => void;
}

type Source = 'reference' | 'custom';

const SOURCES: { value: Source; label: string }[] = [
  { value: 'reference', label: 'Reference' },
  { value: 'custom', label: 'Paste code' },
];

/**
 * The task of the one selected environment, as the environment states it: it names what a pasted
 * solution must define, which differs from one environment to the next.
 */
function TaskText({ environment }: { environment: string }) {
  const { data, error } = useApi<EnvironmentDetail>(`/environments/${envPath(environment)}`);
  if (error) return <LoadError what={`the task of ${environment}`} error={error} />;
  if (!data) return <Loading label={`Loading the task of ${environment}`} />;
  return <CodeBlock code={data.task} filename={`${environment} task.md`} wrap />;
}

/** Why the environment the dialog was opened for is not selected: a run cannot start it. */
function NotRunnable({ id, environment }: { id: string; environment: EnvironmentSummary | undefined }) {
  if (!environment) return <Notice tone="warning">No environment is named {id}.</Notice>;
  return (
    <Notice tone="warning">
      {id} is a {environment.kind} environment: it needs an agent, not a solution, so a run cannot start it.
      Start it from <TextLink href="/jobs/?new=1">New job</TextLink>.
    </Notice>
  );
}

/** The open dialog and its form. It mounts when the dialog opens, so every opening starts blank. */
function NewRunForm({ initialEnv, onClose, onCreated }: Omit<NewRunDialogProps, 'open'>) {
  const { data: all, error: envError } = useApi<EnvironmentSummary[]>('/environments');
  const localExecOff = useLocalExecOff();
  const [selected, setSelected] = useState(() => new Set(initialEnv ? [initialEnv] : []));
  const [mode, setMode] = useState<RunMode>('local');
  const [source, setSource] = useState<Source>('reference');
  const [solution, setSolution] = useState('');
  const [error, setError] = useState<string>();
  const [submitting, setSubmitting] = useState(false);

  // A run grades a solution, so it starts single-turn environments only. An id from the URL may
  // name one that needs an agent, or none at all: it counts once it is found among these.
  const envs = all?.filter((env) => env.kind === 'single-turn');
  const picked = envs?.filter((env) => selected.has(env.id)).map((env) => env.id) ?? [];
  const typical = useTypicalDuration(picked.length === 1 ? picked[0] : null);

  // Custom code may only run on this machine when DeepGym was started with --allow-local-exec.
  const localBlocked = source === 'custom' && localExecOff;
  const ready =
    picked.length > 0 &&
    (source === 'reference' || solution.trim() !== '') &&
    !(localBlocked && mode === 'local');
  const submit = async () => {
    setSubmitting(true);
    setError(undefined);
    try {
      const body = { environments: picked, mode, solution: source === 'custom' ? solution : null };
      // Stays submitting: onCreated's navigation closes the dialog, so it can't start the runs twice.
      onCreated(await api<RunSummary[]>('/runs', { method: 'POST', body: JSON.stringify(body) }));
    } catch (caught) {
      setError(errorText(caught));
      setSubmitting(false);
    }
  };

  return (
    <FormDialog
      title="New run"
      description="One run per environment; several environments make a small eval."
      note={
        <>
          {KEEPS_GOING}
          {typical !== null && ` ${picked[0]} usually takes about ${formatDuration(typical)}.`}
        </>
      }
      submitLabel={
        submitting ? 'Starting' : picked.length ? `Start ${plural(picked.length, 'run')}` : 'Start runs'
      }
      submitIcon={<RiPlayLine />}
      ready={ready}
      busy={submitting}
      error={error}
      onClose={onClose}
      onSubmit={() => void submit()}
    >
      {all && initialEnv && !envs?.some((env) => env.id === initialEnv) && (
        <NotRunnable id={initialEnv} environment={all.find((env) => env.id === initialEnv)} />
      )}
      <EnvPicker envs={envs} error={envError} selected={new Set(picked)} onChange={setSelected} />
      <div className="grid gap-4 sm:grid-cols-2">
        <ProviderSelect label="Provider" value={mode} onChange={setMode} />
        <FormField label="Solution">
          {(control) => (
            <SegmentedControl
              aria-labelledby={control.labelId}
              options={SOURCES}
              value={source}
              onChange={setSource}
            />
          )}
        </FormField>
      </div>
      {source === 'custom' && picked.length === 1 && <TaskText environment={picked[0]} />}
      {source === 'custom' && (
        <TextArea
          label="Solution code"
          hint="The same code runs against every selected environment, so it must define what each task asks for."
          placeholder="Paste the code the task asks for"
          minRows={10}
          value={solution}
          onChange={(event) => setSolution(event.target.value)}
          inputClassName="font-mono"
        />
      )}
      {localBlocked && <LocalExecNotice mode={mode} what="custom code" />}
    </FormDialog>
  );
}

/** Dialog to start runs: environments, provider, and the reference or a pasted solution. */
export function NewRunDialog({ open, ...props }: NewRunDialogProps) {
  return open ? <NewRunForm {...props} /> : null;
}
