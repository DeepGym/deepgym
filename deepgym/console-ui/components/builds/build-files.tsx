'use client';

import { useEffect, useRef, useState } from 'react';
import { Button } from '@/components/affect/button-clean';
import { type TreeNode, TreeView } from '@/components/affect/tree-view-clean';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { LoadError } from '@/components/ui/not-loaded';
import { envPath, useApi } from '@/lib/api';
import { type FileTreeNode, fileTree, folderIds } from '@/lib/trace';
import { useQueryParam } from '@/lib/use-query-param';
import { cx } from '@/utils/cx';
import { isBuilding, REFRESH_MS } from './build';
import { FileText } from './file-text';
import type { BuildDetail, BuildFile, BuildFileContent } from './types';

/** The gym's task statement: the file opened first when there is one. */
const TASK = /(^|\/)task\.md$/;

/** A file size in decimal units: "812 B", "24.4 kB", "1.3 MB". */
function formatBytes(bytes: number): string {
  if (bytes < 1e3) return `${bytes} B`;
  // From 999 950 bytes up, one decimal of kB would round to "1000.0 kB".
  return bytes < 999_950 ? `${(bytes / 1e3).toFixed(1)} kB` : `${(bytes / 1e6).toFixed(1)} MB`;
}

interface OpenFileProps {
  buildId: string;
  /** Relative to the workspace. */
  path: string;
  /** Fetch it again this often, while the agent may still be writing it. */
  refreshMs?: number;
}

/**
 * One file of the workspace, fetched and shown whole; says so when it is not text or did not load.
 * A name that is not valid UTF-8 arrives with half a surrogate pair where the bad byte is. No
 * address can be written for it, so such a file is not asked for.
 */
function OpenFile({ buildId, path, refreshMs }: OpenFileProps) {
  const askable = path.isWellFormed();
  const { data, error } = useApi<BuildFileContent>(
    askable ? `/builds/${encodeURIComponent(buildId)}/files/${envPath(path)}` : null,
    refreshMs,
  );
  if (!askable) {
    return (
      <EmptyState title="Cannot show this file">
        Its name is not valid UTF-8, so the page cannot ask for it.
      </EmptyState>
    );
  }
  if (!data && !error) return <Loading label={`Loading ${path}`} />;
  return (
    <div className="flex min-w-0 flex-col gap-2">
      <LoadError what={path} error={error} stale={Boolean(data)} />
      {typeof data?.text === 'string' && <FileText path={path} text={data.text} />}
      {data && typeof data.text !== 'string' && (
        <EmptyState title="Not a text file">{formatBytes(data.bytes)}</EmptyState>
      )}
    </div>
  );
}

interface WorkspaceTreeProps {
  files: BuildFile[];
  /** The path of the open file. */
  selected: string;
  /** A file's row was pressed. A folder's row only opens and closes it. */
  onPick: (path: string) => void;
}

/** The workspace's files as a tree, each with its size, every folder open until the builder closes it. */
function WorkspaceTree({ files, selected, onPick }: WorkspaceTreeProps) {
  // The folders the builder closed. Every other folder is open, so one written later shows its files.
  const [closed, setClosed] = useState(() => new Set<string>());
  const tree = fileTree(files.map(({ path }) => ({ path, writes: [] })));
  const folders = folderIds(tree);
  const sizes = new Map(files.map((item) => [item.path, item.bytes]));
  /** A node of the shared file tree as a row: a file with its size, or a folder with its rows. */
  const row = (node: FileTreeNode): TreeNode => {
    const bytes = sizes.get(node.id);
    if (bytes === undefined) return { id: node.id, label: node.name, children: node.children.map(row) };
    // A deep row in a narrow tree cuts its size short, so the exact size is also the tooltip.
    return { id: node.id, label: node.name, meta: <span title={`${bytes} B`}>{formatBytes(bytes)}</span> };
  };
  return (
    <TreeView
      aria-label="Workspace files"
      items={tree.map(row)}
      expanded={folders.filter((id) => !closed.has(id))}
      onExpandedChange={(open) => setClosed(new Set(folders).difference(new Set(open)))}
      selected={selected}
      onSelect={(id, node) => {
        if (!node.children) onPick(id);
      }}
    />
  );
}

/** The row of the tree that Tab stops at: the row last focused, else the selected one, else the first. */
const TREE_STOP = '[role="treeitem"][tabindex="0"]';

/**
 * Focus for a panel too narrow to show the tree beside a file. There a press on a file's row hides
 * the tree, and a press on the way back hides its own button: the part pressed is gone, and focus
 * with it. `follow()` marks such a press; once the page has swapped the two, focus goes to the part
 * shown instead. A part that is not on screen takes no focus, so on a wide panel, where nothing is
 * swapped, focus stays on the row pressed.
 */
function useSwapFocus(pickedPath: string | undefined) {
  const tree = useRef<HTMLDivElement>(null);
  const back = useRef<HTMLButtonElement>(null);
  const pressed = useRef(false);
  useEffect(() => {
    if (!pressed.current) return;
    pressed.current = false;
    const shown = pickedPath ? back.current : tree.current?.querySelector<HTMLElement>(TREE_STOP);
    shown?.focus();
  }, [pickedPath]);
  const follow = () => {
    pressed.current = true;
  };
  return { tree, back, follow };
}

/**
 * The files the agent left in the workspace, as a tree beside the open file, which is fetched and
 * shown whole. A file picked from the tree is part of the address (?file=); until one is, the gym's
 * task is open. Where the panel is too narrow for both, the open file sits under the tree, and a
 * picked file takes the tree's place.
 */
export function BuildFiles({ build }: { build: BuildDetail }) {
  const { files } = build;
  const [picked, setPicked] = useQueryParam('file');
  const [shown, setShown] = useState<string>();
  // The address holds a name that is not valid UTF-8 with the half pair replaced. So a path that
  // is no file's as it arrived is looked for once more by each name read the same way.
  const at = (path: string | null | undefined) =>
    files.find((item) => item.path === path) ?? files.find((item) => item.path.toWellFormed() === path);
  // The address may name a file that is not there (deleted since, or mistyped): then none is picked.
  const pickedFile = at(picked);
  const focus = useSwapFocus(pickedFile?.path);
  const file = pickedFile ?? at(shown) ?? files.find((item) => TASK.test(item.path)) ?? files.at(0);
  // The file shown stays open while it exists, so a task.md written later does not replace it.
  if (file && file.path !== shown) setShown(file.path);

  if (!file) {
    return (
      <EmptyState title={isBuilding(build) ? 'No files yet' : 'The agent left no files in the workspace'} />
    );
  }
  return (
    // Split by the room the panel has, not by the window: side by side once it is 42rem wide.
    <div className="@container">
      <div className="grid grid-cols-1 items-start gap-3 @2xl:grid-cols-[16rem_minmax(0,1fr)]">
        {/* The wrapper is what hides: the tree sets its own display. */}
        <div ref={focus.tree} className={cx('min-w-0', pickedFile && '@max-2xl:hidden')}>
          <WorkspaceTree
            files={files}
            selected={file.path}
            // A picked file is a place of its own, so Back leads to what was open before it.
            onPick={(path) => {
              if (path === pickedFile?.path) return;
              focus.follow();
              setPicked(path, 'push');
            }}
          />
        </div>
        <div className="flex min-w-0 flex-col gap-3">
          {/* Too narrow for both: the picked file has the panel, and this is the way back to the tree. */}
          {pickedFile && (
            <div className="@2xl:hidden">
              <Button
                ref={focus.back}
                variant="secondary"
                onClick={() => {
                  focus.follow();
                  setPicked(null, 'push');
                }}
              >
                All files
              </Button>
            </div>
          )}
          <OpenFile
            buildId={build.id}
            path={file.path}
            refreshMs={isBuilding(build) ? REFRESH_MS : undefined}
          />
        </div>
      </div>
    </div>
  );
}
