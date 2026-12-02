'use client';

import { useState } from 'react';
import { Button } from '@/components/base/buttons/button';
import { Input } from '@/components/base/input/input';
import { Textarea } from '@/components/base/textarea/textarea';
import { EnvPicker } from '@/components/runs/env-picker';
import { Notice } from '@/components/ui/notice';
import { Modal } from '@/components/ui/overlay';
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
      onSaved(saved);
    } catch (caught) {
      setError(errorText(caught));
    } finally {
      setSaving(false);
    }
  };

  return (
    <form
      className="flex flex-col gap-5"
      onSubmit={(event) => {
        event.preventDefault();
        if (ready) void save();
      }}
    >
      <Input label="Name" isRequired placeholder="e.g. Coding warm-up" value={name} onChange={setName} />
      <Textarea
        label="Description"
        hint="What the set measures, and how to read its leaderboard."
        rows={3}
        value={description}
        onChange={setDescription}
      />
      <EnvPicker envs={envs ?? []} selected={selected} onChange={setSelected} />
      {envError && <Notice tone="error">Could not load environments: {envError}</Notice>}
      {error && <Notice tone="error">{error}</Notice>}
      <div className="flex items-center justify-end gap-2 border-t border-separator-border pt-4">
        <Button variant="secondary" onClick={onClose}>
          Cancel
        </Button>
        <Button type="submit" disabled={!ready || saving}>
          {saving ? 'Saving' : taskset ? 'Save changes' : 'Create task set'}
        </Button>
      </div>
    </form>
  );
}

/** Modal to create a task set, or edit one: name, description and its environments. */
export function TaskSetDialog({ open, ...props }: TaskSetDialogProps) {
  return (
    <Modal
      isOpen={open}
      onClose={props.onClose}
      title={props.taskset ? 'Edit task set' : 'New task set'}
      description="A named group of environments; its leaderboard compares every model that attempted them."
    >
      {open && <TaskSetForm {...props} />}
    </Modal>
  );
}
