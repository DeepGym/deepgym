'use client';

import { RiPlayLine } from '@remixicon/react';
import { useState } from 'react';
import { Checkbox } from 'react-aria-components';
import { Chip } from '@/components/base/badges/chip';
import { Button } from '@/components/base/buttons/button';
import { CheckboxGlyph } from '@/components/base/checkbox/checkbox-glyph';
import { Input } from '@/components/base/input/input';
import { Label } from '@/components/base/input/label';
import {
  SegmentedControl,
  SegmentedControlItem,
} from '@/components/base/segmented-control/segmented-control';
import { Select, SelectItem } from '@/components/base/select/select';
import { EnvPicker } from '@/components/runs/env-picker';
import { Notice } from '@/components/ui/notice';
import { Modal } from '@/components/ui/overlay';
import { api, errorText, useApi } from '@/lib/api';
import {
  type AgentKind,
  type EnvironmentSummary,
  type EnvKind,
  type JobCreate,
  type JobProviders,
  type JobSummary,
  RUN_MODES,
  type RunMode,
} from '@/lib/types';

const ENV_KINDS: EnvKind[] = ['single-turn', 'multi-turn', 'computer-use'];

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

function NewJobForm({ onClose, onCreated }: Omit<NewJobDialogProps, 'open'>) {
  const { data: options } = useApi<JobProviders>('/jobs/providers');
  const { data: config } = useApi<{ local_custom_code: boolean }>('/runs/config');
  const [envKind, setEnvKind] = useState<EnvKind>('single-turn');
  const { data: envs } = useApi<EnvironmentSummary[]>(`/environments?kind=${envKind}`);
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

  const agents = options?.agents.filter((agent) => agent.env_kind === envKind) ?? [];
  // The chosen agent, else the first that can run here.
  const agent =
    agents.find((item) => item.kind === chosen) ?? agents.find((item) => !item.unavailable) ?? agents[0];
  const key = options?.providers.find((provider) => provider.provider === agent?.provider);
  const k = positiveInt(repeats);
  const seconds = Number(maxSeconds);
  const episodes = selected.size * (k ?? 0);
  // Every episode runs model output: on this machine only with --allow-local-exec.
  const localBlocked = config?.local_custom_code === false;
  const ready =
    agent !== undefined &&
    !agent.unavailable &&
    selected.size > 0 &&
    model.trim() !== '' &&
    k !== null &&
    (!agent.cli || (seconds > 0 && exposeKey)) &&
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
      allow_model_credentials: agent.cli && exposeKey,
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
    <form
      className="flex flex-col gap-5"
      onSubmit={(event) => {
        event.preventDefault();
        if (ready) void submit();
      }}
    >
      <div className="flex flex-col gap-1.5">
        <Label>Environment kind</Label>
        <SegmentedControl
          aria-label="Environment kind"
          selectedKeys={[envKind]}
          onSelectionChange={(keys) => pickKind([...keys][0] as EnvKind)}
        >
          {ENV_KINDS.map((value) => (
            <SegmentedControlItem key={value} id={value}>
              {value}
            </SegmentedControlItem>
          ))}
        </SegmentedControl>
      </div>
      <EnvPicker envs={envs ?? []} selected={selected} onChange={setSelected} />
      <div className="grid gap-5 sm:grid-cols-2">
        <div className="flex flex-col gap-1.5">
          <Label>Agent</Label>
          <Select
            aria-label="Agent"
            selectedKey={agent?.kind ?? null}
            onSelectionChange={(value) => setChosen(value as AgentKind)}
            disabledKeys={agents.filter((item) => item.unavailable).map((item) => item.kind)}
          >
            {agents.map((item) => (
              <SelectItem key={item.kind} id={item.kind}>
                {item.label}
              </SelectItem>
            ))}
          </Select>
        </div>
        <Input label="Model" placeholder="Provider model id" value={model} onChange={setModel} isRequired />
        <Input
          label="Repeats (k)"
          type="number"
          inputMode="numeric"
          value={repeats}
          onChange={setRepeats}
          isInvalid={k === null}
        />
        <div className="flex flex-col gap-1.5">
          <Label>Sandbox provider</Label>
          <Select
            aria-label="Sandbox provider"
            selectedKey={mode}
            onSelectionChange={(v) => setMode(v as RunMode)}
          >
            {RUN_MODES.map((value) => (
              <SelectItem key={value} id={value}>
                {value}
              </SelectItem>
            ))}
          </Select>
        </div>
      </div>
      {agent?.unavailable && (
        <Notice tone="warning">
          {agent.label} can't run here: {agent.unavailable}.
        </Notice>
      )}
      {agent?.cli && (
        <div className="flex flex-col gap-3 rounded-xl bg-background-secondary-default p-3">
          <Input
            label="Deadline per episode (seconds)"
            hint="Required: the sandbox stops the CLI at this deadline."
            type="number"
            inputMode="numeric"
            value={maxSeconds}
            onChange={setMaxSeconds}
            isRequired
          />
          <Checkbox
            isSelected={exposeKey}
            onChange={setExposeKey}
            className="flex cursor-pointer items-start gap-2 text-body-2-medium text-text-primary outline-none"
          >
            {(state) => (
              <>
                <CheckboxGlyph size="sm" state={state} />
                <span>
                  Let the commands the model runs read {key?.env_var ?? 'the API key'}. {agent.label} needs it
                  inside the sandbox.
                </span>
              </>
            )}
          </Checkbox>
        </div>
      )}
      <Input label="Name" placeholder="Optional" value={name} onChange={setName} />
      <div className="flex flex-wrap items-center gap-2 text-caption-1-medium text-text-tertiary">
        API keys:
        {options?.providers.map((provider) => (
          <Chip key={provider.provider} variant="caption" color={provider.key_set ? 'lime' : 'neutral'}>
            {provider.env_var} {provider.key_set ? 'set' : 'not set'}
          </Chip>
        ))}
      </div>
      {agent && (
        <Notice tone="warning">
          This calls {agent.provider} with your {key?.env_var ?? 'API key'} for every episode
          {episodes > 0 && ` (${episodes} episode${episodes === 1 ? '' : 's'})`}, and the provider bills each
          call. No output, turn or spend limit is set
          {agent.cli ? '; the deadline above is the only limit.' : ', and no time limit.'}
        </Notice>
      )}
      {localBlocked && (mode === 'local' || mode === 'auto') && (
        <Notice tone="warning">
          Model output runs on this machine only with <code className="font-mono">--allow-local-exec</code>.
          Pick docker, apple, daytona, modal or e2b, or restart the console with it.
          {mode === 'auto' && ' Auto runs locally unless DAYTONA_API_KEY is set.'}
        </Notice>
      )}
      {error && <Notice tone="error">{error}</Notice>}
      <div className="flex flex-wrap items-center justify-end gap-2 border-t border-separator-border pt-4">
        <p className="me-auto min-w-0 flex-1 basis-60 text-caption-1-medium text-text-tertiary">
          You can leave the job page; the job keeps going.
        </p>
        <Button variant="secondary" onClick={onClose}>
          Cancel
        </Button>
        <Button type="submit" leadingIcon={RiPlayLine} disabled={!ready || submitting}>
          {submitting ? 'Starting' : 'Start job'}
        </Button>
      </div>
    </form>
  );
}

/** Modal to start a job: environments of one kind, an agent and model, repeats and sandbox provider. */
export function NewJobDialog({ open, ...props }: NewJobDialogProps) {
  return (
    <Modal
      isOpen={open}
      onClose={props.onClose}
      title="New job"
      description="Each environment runs k times with the agent and model; every episode is traced."
    >
      {open && <NewJobForm {...props} />}
    </Modal>
  );
}
