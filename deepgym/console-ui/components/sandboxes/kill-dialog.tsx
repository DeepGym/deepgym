'use client';

import { ConfirmDialog } from '@/components/ui/confirm-dialog';
import type { KillTarget } from './sandboxes-page';

interface KillDialogProps {
  target: KillTarget | null;
  onClose: () => void;
  onConfirm: (target: KillTarget) => Promise<void>;
}

/** Confirm before force-removing a sandbox; shows the CLI's error if removal fails. */
export function KillDialog({ target, onClose, onConfirm }: KillDialogProps) {
  return (
    <ConfirmDialog
      isOpen={target !== null}
      title="Kill sandbox"
      confirmLabel="Kill"
      onClose={onClose}
      onConfirm={async () => {
        if (target) await onConfirm(target);
      }}
    >
      Force-remove <code className="font-mono text-text-primary">{target?.sandbox.id}</code>? Any run or
      session using it fails.
    </ConfirmDialog>
  );
}
