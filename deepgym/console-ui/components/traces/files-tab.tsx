'use client';

import { useMemo, useState } from 'react';
import { CodeBlock } from '@/components/affect/code-block-clean';
import { type TreeNode, TreeView } from '@/components/affect/tree-view-clean';
import { ChoiceChips } from '@/components/ui/choice-chips';
import { EmptyState } from '@/components/ui/empty-state';
import { Notice } from '@/components/ui/notice';
import { plural } from '@/lib/format';
import { lineDiff } from '@/lib/line-diff';
import {
  type FileHistory,
  type FileTreeNode,
  fileHistory,
  fileTree,
  folderIds,
  listedFiles,
  writeAt,
} from '@/lib/trace';
import type { Trace, TraceStep } from '@/lib/types';
import { ChangedFiles } from './changed-files';
import { MoreLines } from './more-lines';
import { SECTION, SECTION_TITLE } from './styles';

function treeNode(node: FileTreeNode): TreeNode {
  const writes = node.history?.writes.length;
  return {
    id: node.id,
    label: node.name,
    meta: writes === undefined ? undefined : plural(writes, 'write'),
    // Only a folder gets a list: any list, even an empty one, would draw a file as a branch.
    children: node.history ? undefined : node.children.map(treeNode),
  };
}

interface FileVersionProps {
  file: FileHistory;
  /** The selected step's index (1-based). */
  step: number;
  /** Show a step, by its 0-based position. */
  onSelect: (position: number) => void;
}

/** How a line of a diff starts: kept, added by the write, or removed by it. */
const MARK = { ctx: ' ', add: '+', del: '-' } as const;

/**
 * One file as of the selected step, with every write to jump to. Its first write shows the file;
 * a later one shows the whole file as a diff against its previous applied write, written out as
 * text: every line starts with its mark, and the added and removed lines are highlighted.
 */
function FileVersion({ file, step, onSelect }: FileVersionProps) {
  const write = writeAt(file.writes, step);
  // Held while the same write shows: a diff of two whole files is not redone for every step.
  const diff = useMemo(() => {
    if (write?.before == null) return undefined;
    const lines = lineDiff(write.before, write.content);
    const count = (type: 'add' | 'del') => lines.filter((line) => line.type === type).length;
    return {
      text: lines.map((line) => `${MARK[line.type]} ${line.text}`).join('\n'),
      changed: lines.flatMap((line, row) => (line.type === 'ctx' ? [] : [row + 1])),
      summary: `+${count('add')} -${count('del')} since its previous write`,
    };
  }, [write]);
  return (
    <div className="flex min-w-0 flex-col gap-2">
      <ChoiceChips
        label={`Writes to ${file.path}`}
        options={file.writes.map((item) => ({
          value: String(item.step),
          // Said in words: a struck-through number tells a screen reader nothing.
          label: item.applied ? `step ${item.step}` : `step ${item.step}, rejected`,
        }))}
        value={write ? String(write.step) : ''}
        onChange={(step) => onSelect(Number(step) - 1)}
      />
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
          {diff ? (
            <CodeBlock
              code={diff.text}
              filename={`${file.path} at step ${write.step}, ${diff.summary}`}
              highlightLines={diff.changed}
            />
          ) : (
            <CodeBlock
              code={write.content}
              filename={`${file.path} at step ${write.step}`}
              language={file.path.split('.').at(-1)}
              showLineNumbers
            />
          )}
        </>
      )}
    </div>
  );
}

interface WrittenFilesProps {
  steps: TraceStep[];
  /** 0-based position of the selected step. */
  selected: number;
  onSelect: (position: number) => void;
}

/**
 * Every file the agent wrote with write_file, as a tree; the chosen file shows as of the selected
 * step. Selecting a step that writes a file opens that file; a file picked here stays until then.
 */
function WrittenFiles({ steps, selected, onSelect }: WrittenFilesProps) {
  // Held between steps: the tree part works its rows out again whenever its items are a new list.
  const { files, tree, nodes } = useMemo(() => {
    const files = fileHistory(steps);
    const tree = fileTree(files);
    return { files, tree, nodes: tree.map(treeNode) };
  }, [steps]);
  // A file picked here belongs to the step it was picked at; another step that writes a file wins.
  const [choice, setChoice] = useState<{ step: number; path: string }>();
  if (!files.length) return null;
  const action = steps[selected]?.action;
  const written = action?.action_type === 'write_file' ? action.path : null;
  const path = choice?.step === selected ? choice.path : (written ?? choice?.path ?? files[0].path);
  const file = files.find((item) => item.path === path) ?? files[0];
  return (
    <div className="flex flex-col gap-3">
      <TreeView
        aria-label="Written files"
        items={nodes}
        defaultExpanded={folderIds(tree)}
        selected={file.path}
        onSelect={(id) => {
          // A folder's id ends with "/": picking one opens or closes it and keeps the file shown.
          if (!id.endsWith('/')) setChoice({ step: selected, path: id });
        }}
      />
      <FileVersion file={file} step={selected + 1} onSelect={onSelect} />
    </div>
  );
}

interface FilesTabProps {
  trace: Trace;
  /** 0-based position of the selected step. */
  selected: number;
  onSelect: (position: number) => void;
}

/** Why a desktop episode's files could not be listed: its first line, and the rest (a traceback, say) folded. */
function UnlistedNote({ reason }: { reason: string }) {
  const [first, ...rest] = reason.split('\n');
  return (
    <Notice tone="neutral">
      {`The files the episode changed on disk could not be listed: ${first}`}
      {rest.length > 0 && <MoreLines text={rest.join('\n')} mono className="mt-1" />}
    </Notice>
  );
}

/**
 * The files of a trace. A desktop episode's disk listing (`ChangedFiles`) is the list when there
 * is one: it holds what the agent wrote with its file tool too, which follows it under a name
 * that says so. Without one, the files written with write_file (`WrittenFiles`). A desktop
 * episode whose files could not be listed says why, as a note, and claims no file.
 */
export function FilesTab({ trace, selected, onSelect }: FilesTabProps) {
  const { steps, files_changed: changed, files_unlisted: unlisted } = trace;
  const written = <WrittenFiles steps={steps} selected={selected} onSelect={onSelect} />;
  if (!listedFiles(trace) && !fileHistory(steps).length && !unlisted) {
    return (
      <EmptyState title="No files written">
        This agent made no write_file actions. Files its commands changed show in their output.
      </EmptyState>
    );
  }
  return (
    <div className="flex flex-col gap-4">
      {unlisted && <UnlistedNote reason={unlisted} />}
      {changed ? (
        <>
          {changed.length > 0 && <ChangedFiles files={changed} />}
          {fileHistory(steps).length > 0 && (
            <section aria-label="Written with the file tool" className={SECTION}>
              <h2 className={SECTION_TITLE}>Written with the file tool</h2>
              {written}
            </section>
          )}
        </>
      ) : (
        written
      )}
    </div>
  );
}
