'use client';

import { useId, useState } from 'react';
import { Button } from '@/components/affect/button-clean';
import { Dialog } from '@/components/affect/dialog-clean';
import { TextArea } from '@/components/affect/text-area-clean';
import { TextField } from '@/components/affect/text-field-clean';
import { Notice } from '@/components/ui/notice';
import { api, errorText } from '@/lib/api';
import { plural } from '@/lib/format';
import type { HarborImport, TaskSet } from '@/lib/types';

interface HarborImportDialogProps {
  open: boolean;
  onClose: () => void;
  /** The task set the import created. */
  onImported: (taskset: TaskSet) => void;
}

/** The last part of a folder path, the default name of its task set. */
const folderName = (path: string) =>
  path
    .trim()
    .replace(/[/\\]+$/, '')
    .split(/[/\\]/)
    .at(-1) ?? '';

/** What an import that left folders out created, and every folder it left out. */
function LeftOut({ result }: { result: HarborImport }) {
  const { taskset, invalid } = result;
  return (
    <div className="flex flex-col gap-3">
      <p className="text-body-2-regular text-text-secondary">
        Imported {plural(taskset.environments.length, 'task')} as{' '}
        <span className="text-text-primary">{taskset.name}</span>.{' '}
        {invalid.length === 1
          ? 'This folder is not a valid Harbor task and was left out:'
          : `These ${invalid.length} folders are not valid Harbor tasks and were left out:`}
      </p>
      <ul className="flex flex-col gap-2 rounded-md bg-background-secondary-default p-3">
        {invalid.map((task) => (
          <li key={task.folder} className="flex flex-col gap-0.5">
            <span className="font-mono text-body-2-medium text-text-primary">{task.folder}</span>
            <span className="font-mono text-caption-1-medium whitespace-pre-wrap text-text-error-primary">
              {task.error}
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

/**
 * The open dialog: the form, then what was left out when the import skipped folders. It mounts when
 * the dialog opens, so every opening starts blank. The one dialog stays open across both steps, so
 * it holds its own form and buttons where a dialog of one step takes `FormDialog`.
 */
function HarborImportForm({ onClose, onImported }: Omit<HarborImportDialogProps, 'open'>) {
  const [path, setPath] = useState('');
  // Follows the folder's name until the user types one.
  const [name, setName] = useState<string>();
  const [description, setDescription] = useState('');
  const [error, setError] = useState<string>();
  const [importing, setImporting] = useState(false);
  const [result, setResult] = useState<HarborImport>();
  const formId = useId();
  const shownName = name ?? folderName(path);
  const ready = path.trim() !== '' && shownName.trim() !== '';

  const submit = async () => {
    setImporting(true);
    setError(undefined);
    try {
      const body = JSON.stringify({ path, name: shownName, description });
      const imported = await api<HarborImport>('/tasksets/harbor-import', { method: 'POST', body });
      // Stays importing: the form gives way to the result or the dialog closes, so it can't import twice.
      if (imported.invalid.length) setResult(imported);
      else onImported(imported.taskset);
    } catch (caught) {
      setError(errorText(caught));
      setImporting(false);
    }
  };

  return (
    <Dialog
      open
      onOpenChange={(open) => !open && onClose()}
      title="Import from Harbor"
      description="Registers each valid task as an environment and groups them as a new task set."
      footer={
        result ? (
          <Button onClick={() => onImported(result.taskset)}>Open task set</Button>
        ) : (
          <>
            <Button variant="secondary" onClick={onClose}>
              Cancel
            </Button>
            <Button type="submit" form={formId} disabled={!ready || importing}>
              {importing ? 'Importing' : 'Import'}
            </Button>
          </>
        )
      }
    >
      {result ? (
        <LeftOut result={result} />
      ) : (
        <form
          id={formId}
          className="flex flex-col gap-4"
          onSubmit={(event) => {
            event.preventDefault();
            if (ready) void submit();
          }}
        >
          <TextField
            label="Folder"
            required
            placeholder="~/datasets/harbor/tasks"
            hint="A Harbor task folder (task.toml, instruction.md, tests/) or a folder of them, on this machine."
            value={path}
            onChange={(event) => setPath(event.target.value)}
            inputClassName="font-mono"
          />
          <TextField
            label="Name"
            required
            hint="Tasks become environments named <name>/<task folder>: letters, digits, '.', '_' and '-'."
            value={shownName}
            onChange={(event) => setName(event.target.value)}
          />
          <TextArea
            label="Description"
            optional
            value={description}
            onChange={(event) => setDescription(event.target.value)}
          />
          {error && <Notice tone="error">{error}</Notice>}
        </form>
      )}
    </Dialog>
  );
}

/** Dialog to import the Harbor tasks in a local folder as a new task set. */
export function HarborImportDialog({ open, ...props }: HarborImportDialogProps) {
  return open ? <HarborImportForm {...props} /> : null;
}
