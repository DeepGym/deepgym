'use client';

import { useState } from 'react';
import { TextArea } from '@/components/affect/text-area-clean';
import { TextField } from '@/components/affect/text-field-clean';
import { EnvPicker } from '@/components/runs/env-picker';
import { FormDialog } from '@/components/ui/form-dialog';
import { api, errorText, useApi } from '@/lib/api';
import type { EnvironmentSummary, TaskSet } from '@/lib/types';

interface TaskSetDialogProps {
  open: boolean;
  /** The task set to edit; omit to create one. */
  taskset?: TaskSet;
  onClose: () => void;
  /** The created or updated task set. */
  onSaved: (taskset: TaskSet) => void;
}

/** The open dialog and its form. It mounts when the dialog opens, so every opening starts from the task set as it is. */
function TaskSetForm({ taskset, onClose, onSaved }: Omit<TaskSetDialogProps, 'open'>) {
  const { data: envs, error: envError } = useApi<EnvironmentSummary[]>('/environments');
  const [name, setName] = useState(taskset?.name ?? '');
  const [description, setDescription] = useState(taskset?.description ?? '');
  // A Set keeps insertion order: the set's order, then environments in the order picked.
  const [selected, setSelected] = useState(() => new Set(taskset?.environments ?? []));
  const [error, setError] = useState<string>();
  const [saving, setSaving] = useState(false);
  const ready = name.trim() !== '' && selected.size > 0;

  const save = async () => {
    setSaving(true);
    setError(undefined);
    try {
      const body = JSON.stringify({ name, description, environments: [...selected] });
      const saved = taskset
        ? await api<TaskSet>(`/tasksets/${taskset.id}`, { method: 'PATCH', body })
        : await api<TaskSet>('/tasksets', { method: 'POST', body });
      // Stays saving: onSaved closes the dialog, so it can't save the set twice.
      onSaved(saved);
    } catch (caught) {
      setError(errorText(caught));
      setSaving(false);
    }
  };

  return (
    <FormDialog
      title={taskset ? 'Edit task set' : 'New task set'}
      description="A named group of environments; its leaderboard compares every model that attempted them."
      submitLabel={saving ? 'Saving' : taskset ? 'Save changes' : 'Create task set'}
      ready={ready}
      busy={saving}
      error={error}
      onClose={onClose}
      onSubmit={() => void save()}
    >
      <TextField
        label="Name"
        required
        placeholder="e.g. Coding warm-up"
        value={name}
        onChange={(event) => setName(event.target.value)}
      />
      <TextArea
        label="Description"
        optional
        hint="What the set measures, and how to read its leaderboard."
        value={description}
        onChange={(event) => setDescription(event.target.value)}
      />
      <EnvPicker envs={envs} error={envError} selected={selected} onChange={setSelected} />
    </FormDialog>
  );
}

/** Dialog to create a task set, or edit one: name, description and its environments. */
export function TaskSetDialog({ open, ...props }: TaskSetDialogProps) {
  return open ? <TaskSetForm {...props} /> : null;
}
