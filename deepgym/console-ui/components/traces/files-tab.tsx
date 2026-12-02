'use client';

import { RiFileEditLine } from '@remixicon/react';
import { type ReactNode, useMemo, useState } from 'react';
import { TreeView, TreeViewCollection, TreeViewItem } from '@/components/base/tree-view/tree-view';
import { CodeBlock } from '@/components/primitives/code-block';
import { EmptyState } from '@/components/ui/empty-state';
import { Notice } from '@/components/ui/notice';
import { lineDiff } from '@/lib/line-diff';
import { type FileHistory, type FileTreeNode, fileHistory, fileTree, folderIds, writeAt } from '@/lib/trace';
import type { TraceStep } from '@/lib/types';
import { cx } from '@/utils/cx';

function renderNode(node: FileTreeNode): ReactNode {
  const writes = node.history?.writes.length;
  return (
    <TreeViewItem
      id={node.id}
      label={node.name}
      trailingContent={writes === undefined ? undefined : `${writes} ${writes === 1 ? 'write' : 'writes'}`}
    >
      <TreeViewCollection items={node.children}>{renderNode}</TreeViewCollection>
    </TreeViewItem>
  );
}

interface FileVersionProps {
  file: FileHistory;
  /** The selected step's index (1-based). */
  step: number;
  onSelect: (index: number) => void;
}

/** One file as of the selected step, as a diff against its previous applied write, with every write to jump to. */
function FileVersion({ file, step, onSelect }: FileVersionProps) {
  const write = writeAt(file.writes, step);
  const diff = useMemo(
    () => (write?.before == null ? undefined : lineDiff(write.before, write.content)),
    [write],
  );
  return (
    <div className="flex min-w-0 flex-col gap-2">
      <fieldset aria-label={`Writes to ${file.path}`} className="flex flex-wrap items-center gap-1">
        {file.writes.map((item) => (
          <button
            key={item.step}
            type="button"
            aria-pressed={item === write}
            onClick={() => onSelect(item.step - 1)}
            className={cx(
              'cursor-pointer rounded-lg px-1.5 py-0.5 font-mono text-caption-1-medium outline-none transition-colors focus-visible:ring-2 focus-visible:ring-border-focus-ring',
              item === write
                ? 'bg-background-secondary-hover text-text-primary'
                : 'text-text-secondary hover:bg-background-secondary-hover',
              !item.applied && 'line-through decoration-status-rose-text',
            )}
          >
            step {item.step}
          </button>
        ))}
      </fieldset>
      {write === null ? (
        <p className="text-body-2-regular text-text-tertiary">
          Not written yet at step {step}; first written at step {file.writes[0].step}.
        </p>
      ) : (
        <>
          {!write.applied && (
            <Notice tone="warning">
              Step {write.step} tried this write but the session rejected it, so the file kept its earlier
              content.
            </Notice>
          )}
          <CodeBlock
            code={write.content}
            filename={`${file.path} at step ${write.step}${write.before === null ? '' : ', vs its previous write'}`}
            diff={diff}
          />
        </>
      )}
    </div>
  );
}

interface FilesTabProps {
  steps: TraceStep[];
  /** 0-based position of the selected step. */
  selected: number;
  onSelect: (index: number) => void;
}

/**
 * Every file the agent wrote with write_file, as a tree; the chosen file shows as of the selected
 * step. Selecting a step that writes a file opens that file; a file picked here stays until then.
 */
export function FilesTab({ steps, selected, onSelect }: FilesTabProps) {
  const files = useMemo(() => fileHistory(steps), [steps]);
  const tree = useMemo(() => fileTree(files), [files]);
  // A file picked here belongs to the step it was picked at; another step that writes a file wins.
  const [choice, setChoice] = useState<{ step: number; path: string }>();
  if (!files.length) {
    return (
      <EmptyState icon={RiFileEditLine} title="No files written">
        This agent made no write_file actions. Files its commands changed show in their output.
      </EmptyState>
    );
  }
  const action = steps[selected]?.action;
  const written = action?.action_type === 'write_file' ? action.path : null;
  const path = choice?.step === selected ? choice.path : (written ?? choice?.path ?? files[0].path);
  const file = files.find((item) => item.path === path) ?? files[0];
  return (
    <div className="flex flex-col gap-3">
      <TreeView
        aria-label="Written files"
        size="sm"
        items={tree}
        defaultExpandedKeys={folderIds(tree)}
        selectedKeys={[file.path]}
        disallowEmptySelection
        onSelectionChange={(keys) => {
          const [key] = keys === 'all' ? [] : [...keys];
          if (typeof key === 'string' && !key.endsWith('/')) setChoice({ step: selected, path: key });
        }}
      >
        {renderNode}
      </TreeView>
      <FileVersion file={file} step={selected + 1} onSelect={onSelect} />
    </div>
  );
}
