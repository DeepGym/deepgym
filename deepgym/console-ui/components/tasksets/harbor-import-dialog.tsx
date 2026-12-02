'use client';

import { RiFolderDownloadLine } from '@remixicon/react';
import { useState } from 'react';
import { Button } from '@/components/base/buttons/button';
import { Input } from '@/components/base/input/input';
import { Textarea } from '@/components/base/textarea/textarea';
import { Notice } from '@/components/ui/notice';
import { Modal } from '@/components/ui/overlay';
import { api, errorText } from '@/lib/api';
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
function LeftOut({ result, onOpen }: { result: HarborImport; onOpen: () => void }) {
  const { taskset, invalid } = result;
  return (
    <div className="flex flex-col gap-4">
      <p className="text-body-regular text-text-secondary">
        Imported {taskset.environments.length} task{taskset.environments.length === 1 ? '' : 's'} as{' '}
        <span className="text-text-primary">{taskset.name}</span>. These {invalid.length} folders are not
        valid Harbor tasks and were left out:
      </p>
      <ul className="flex flex-col gap-2 rounded-xl bg-background-secondary-default p-3">
        {invalid.map((task) => (
          <li key={task.folder} className="flex flex-col gap-0.5">
            <span className="font-mono text-body-2-medium text-text-primary">{task.folder}</span>
            <span className="font-mono text-caption-1-medium whitespace-pre-wrap text-text-error-primary">
              {task.error}
            </span>
          </li>
        ))}
      </ul>
      <div className="flex justify-end border-t border-separator-border pt-4">
        <Button onClick={onOpen}>Open task set</Button>
      </div>
    </div>
  );
}

function HarborImportForm({ onClose, onImported }: Omit<HarborImportDialogProps, 'open'>) {
  const [path, setPath] = useState('');
  // Follows the folder's name until the user types one.
  const [name, setName] = useState<string>();
  const [description, setDescription] = useState('');
  const [error, setError] = useState<string>();
  const [importing, setImporting] = useState(false);
  const [result, setResult] = useState<HarborImport>();
  const shownName = name ?? folderName(path);
  const ready = path.trim() !== '' && shownName.trim() !== '';

  if (result) return <LeftOut result={result} onOpen={() => onImported(result.taskset)} />;

  const submit = async () => {
    setImporting(true);
    setError(undefined);
    try {
      const body = JSON.stringify({ path, name: shownName, description });
      const imported = await api<HarborImport>('/tasksets/harbor-import', { method: 'POST', body });
      if (imported.invalid.length) setResult(imported);
      else onImported(imported.taskset);
    } catch (caught) {
      setError(errorText(caught));
    } finally {
      setImporting(false);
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
      <Input
        label="Folder"
        isRequired
        placeholder="~/datasets/terminal-bench/tasks"
        hint="A Harbor task folder (task.toml, instruction.md, tests/) or a folder of them, on this machine."
        value={path}
        onChange={setPath}
        fieldClassName="font-mono"
      />
      <Input
        label="Name"
        isRequired
        hint="Tasks become environments named <name>/<task folder>: letters, digits, '.', '_' and '-'."
        value={shownName}
        onChange={setName}
      />
      <Textarea label="Description" rows={3} value={description} onChange={setDescription} />
      {error && <Notice tone="error">{error}</Notice>}
      <div className="flex items-center justify-end gap-2 border-t border-separator-border pt-4">
        <Button variant="secondary" onClick={onClose}>
          Cancel
        </Button>
        <Button type="submit" leadingIcon={RiFolderDownloadLine} disabled={!ready || importing}>
          {importing ? 'Importing' : 'Import'}
        </Button>
      </div>
    </form>
  );
}

/** Modal to import the Harbor tasks in a local folder as a new task set. */
export function HarborImportDialog({ open, ...props }: HarborImportDialogProps) {
  return (
    <Modal
      isOpen={open}
      onClose={props.onClose}
      title="Import from Harbor"
      description="Registers each valid task as an environment and groups them as a new task set."
    >
      {open && <HarborImportForm {...props} />}
    </Modal>
  );
}
