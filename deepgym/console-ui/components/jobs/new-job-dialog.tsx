'use client';

import { RiPlayLine } from '@remixicon/react';
import { useState } from 'react';
import { Badge } from '@/components/affect/badge-clean';
import { Checkbox } from '@/components/affect/checkbox-clean';
import { FormField } from '@/components/affect/form-field-clean';
import { SegmentedControl } from '@/components/affect/segmented-control-clean';
import { Select } from '@/components/affect/select-clean';
import { TextField } from '@/components/affect/text-field-clean';
import { EnvPicker } from '@/components/runs/env-picker';
import { LocalExecNotice, ProviderSelect, useLocalExecOff } from '@/components/runs/sandbox-provider';
import { FormDialog } from '@/components/ui/form-dialog';
import { LoadError } from '@/components/ui/not-loaded';
import { Notice } from '@/components/ui/notice';
import { api, errorText, useApi } from '@/lib/api';
import { plural } from '@/lib/format';
import { isHarborTask } from '@/lib/harbor';
import {
  type AgentKind,
  ENV_KINDS,
  type EnvironmentSummary,
  type EnvKind,
  type JobCreate,
  type JobProviders,
  type JobSummary,
  type RunMode,
} from '@/lib/types';

const KINDS = ENV_KINDS.map((value) => ({ value, label: value }));

/** Why the Agent list holds what it does: each environment kind has agents of its own. */
const AGENTS_FOR: Record<EnvKind, string> = {
  'single-turn':
    'Agents for single-turn environments: one model reply is the answer. Other kinds have their own.',
  'multi-turn':
    'Agents for multi-turn environments: they work in a session, through API tools or a CLI. Other kinds have their own.',
  'computer-use':
    'Agents for computer-use environments: they look at the screen and act on it. Other kinds have their own.',
};

interface NewJobDialogProps {
  open: boolean;
  /** Cancel: close without starting anything. */
  onClose: () => void;
  /** The started job. The parent navigates to it, which also closes the dialog. */
  onCreated: (job: JobSummary) => void;
}

/** A whole number of at least 1 from a text field, else null. */
function positiveInt(text: string): number | null {
  const value = Number(text);
  return Number.isInteger(value) && value >= 1 ? value : null;
}

/** The open dialog and its form. It mounts when the dialog opens, so every opening starts blank. */
function NewJobForm({ onClose, onCreated }: Omit<NewJobDialogProps, 'open'>) {
  const { data: options, error: optionsError } = useApi<JobProviders>('/jobs/providers');
  // Every run executes model output, so with local execution off none can start on this machine.
  const localBlocked = useLocalExecOff();
  const [envKind, setEnvKind] = useState<EnvKind>('single-turn');
  const { data: envs, error: envError } = useApi<EnvironmentSummary[]>(`/environments?kind=${envKind}`);
  const [selected, setSelected] = useState(() => new Set<string>());
  const [chosen, setChosen] = useState<AgentKind | null>(null);
  const [model, setModel] = useState('');
  const [repeats, setRepeats] = useState('1');
  const [mode, setMode] = useState<RunMode>('local');
  const [maxSeconds, setMaxSeconds] = useState('');
  const [exposeKey, setExposeKey] = useState(false);
  const [name, setName] = useState('');
  const [error, setError] = useState<string>();
  const [submitting, setSubmitting] = useState(false);

  const harbor =
    envKind === 'single-turn' &&
    selected.size > 0 &&
    envs?.filter((env) => selected.has(env.id) && isHarborTask(env)).length === selected.size;
  const agents = options?.agents.filter((agent) => agent.env_kind === envKind || (harbor && agent.cli)) ?? [];
  // The chosen agent, else the first that can run here.
  const agent =
    agents.find((item) => item.kind === chosen) ?? agents.find((item) => !item.unavailable) ?? agents[0];
  const harborCli = harbor && agent?.cli;
  const supported = !harborCli || mode === 'e2b';
  const key = options?.providers.find((provider) => provider.provider === agent?.provider);
  const k = positiveInt(repeats);
  const seconds = Number(maxSeconds);
  const runs = selected.size * (k ?? 0);
  const ready =
    agent !== undefined &&
    !agent.unavailable &&
    selected.size > 0 &&
    model.trim() !== '' &&
    k !== null &&
    supported &&
    (!agent.cli || (seconds > 0 && (harbor || exposeKey))) &&
    !(localBlocked && mode === 'local');

  const pickKind = (next: EnvKind) => {
    setEnvKind(next);
    setSelected(new Set());
    setChosen(null);
  };
  const submit = async () => {
    if (!agent || k === null) return;
    setSubmitting(true);
    setError(undefined);
    const body: JobCreate = {
      name: name.trim(),
      environments: [...selected],
      agent: agent.kind,
      model: model.trim(),
      repeats: k,
      mode,
      max_seconds: agent.cli ? seconds : null,
      allow_model_credentials: agent.cli && !harbor && exposeKey,
      ...(harborCli && { host_relay: true }),
    };
    try {
      // Stays submitting: onCreated's navigation closes the dialog, so it can't start the job twice.
      onCreated(await api<JobSummary>('/jobs', { method: 'POST', body: JSON.stringify(body) }));
    } catch (caught) {
      setError(errorText(caught));
      setSubmitting(false);
    }
  };

  return (
    <FormDialog
      title="New job"
      description="Each environment runs k times with the agent and model; every run is traced."
      note="You can leave the job page; the job keeps going."
      submitLabel={submitting ? 'Starting' : 'Start job'}
      submitIcon={<RiPlayLine />}
      ready={ready}
      busy={submitting}
      error={error}
      onClose={onClose}
      onSubmit={() => void submit()}
    >
      <FormField label="Environment kind">
        {(control) => (
          <SegmentedControl
            aria-labelledby={control.labelId}
            options={KINDS}
            value={envKind}
            onChange={pickKind}
          />
        )}
      </FormField>
      <EnvPicker envs={envs} error={envError} selected={selected} onChange={setSelected} />
      {/* Without the agents nothing can start, and an empty Agent list would not say why. */}
      <LoadError what="the agents" error={optionsError} />
      <div className="grid gap-4 sm:grid-cols-2">
        <Select
          label="Agent"
          hint={harbor ? 'Harbor accepts one Bash script or a live CLI session.' : AGENTS_FOR[envKind]}
          options={agents.map((item) => ({
            value: item.kind,
            label: item.label,
            // An agent that cannot be picked says why in the list.
            description: item.unavailable ?? undefined,
            disabled: item.unavailable !== null,
          }))}
          value={agent?.kind ?? null}
          onChange={(value) => setChosen(value as AgentKind)}
        />
        <TextField
          label="Model"
          placeholder="Provider model id"
          value={model}
          onChange={(event) => setModel(event.target.value)}
          required
        />
        <TextField
          label="Repeats (k)"
          type="number"
          inputMode="numeric"
          value={repeats}
          onChange={(event) => setRepeats(event.target.value)}
          error={k === null && 'A whole number, 1 or more'}
        />
        <ProviderSelect label="Sandbox provider" value={mode} onChange={setMode} />
      </div>
      {agent?.unavailable && (
        <Notice tone="warning">
          {agent.label} can't run here: {agent.unavailable}.
        </Notice>
      )}
      {agent?.cli && (
        <div className="flex flex-col gap-3 rounded-md bg-background-secondary-default p-3">
          <TextField
            label="Deadline per run (seconds)"
            hint="Required: the sandbox stops the CLI at this deadline."
            type="number"
            inputMode="numeric"
            value={maxSeconds}
            onChange={(event) => setMaxSeconds(event.target.value)}
            required
          />
          {harbor ? (
            <Notice tone={supported ? 'neutral' : 'warning'}>
              {!supported && 'Choose E2B for a Harbor CLI session. '}The provider key stays on the host.
            </Notice>
          ) : (
            <Checkbox
              checked={exposeKey}
              onChange={(event) => setExposeKey(event.target.checked)}
              label={`Let the commands the model runs read ${key?.env_var ?? 'the API key'}. ${agent.label} needs it inside the sandbox.`}
            />
          )}
        </div>
      )}
      <TextField
        label="Name"
        placeholder="Optional"
        value={name}
        onChange={(event) => setName(event.target.value)}
      />
      <div className="flex flex-wrap items-center gap-2 text-caption-1-medium text-text-tertiary">
        API keys, read where DeepGym was started:
        {options?.providers.map((provider) => (
          <Badge key={provider.provider} tone={provider.key_set ? 'success' : 'neutral'}>
            {provider.env_var} {provider.key_set ? 'set' : 'not set'}
          </Badge>
        ))}
      </div>
      {agent && (
        <Notice tone="warning">
          This calls {agent.provider} with your {key?.env_var ?? 'API key'} for every run
          {runs > 0 && ` (${plural(runs, 'run')})`}, and the provider bills each call. A job takes no output,
          turn or spend limit
          {agent.cli ? '; the deadline above is the only limit.' : ', and no time limit.'} To spend less, pick
          fewer environments or repeats. Cancelling the job from its page skips the runs that have not
          started.
        </Notice>
      )}
      {localBlocked && <LocalExecNotice mode={mode} what="model output" />}
    </FormDialog>
  );
}

/** Dialog to start a job: environments of one kind, an agent and model, repeats and sandbox provider. */
export function NewJobDialog({ open, ...props }: NewJobDialogProps) {
  return open ? <NewJobForm {...props} /> : null;
}
