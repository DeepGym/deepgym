'use client';

import { type ReactNode, useState } from 'react';
import { AlertDialog } from '@/components/affect/dialog-clean';
import { errorText } from '@/lib/api';

interface ConfirmDialogProps {
  isOpen: boolean;
  title: string;
  /** The destructive button's label, e.g. "Delete". */
  confirmLabel: string;
  /** What will happen. */
  children: ReactNode;
  onClose: () => void;
  /** Do it; the dialog closes once it resolves, or stays open with the error if it rejects. */
  onConfirm: () => Promise<void>;
}

/** Ask before a destructive action; shows why it failed if it does. */
export function ConfirmDialog({
  isOpen,
  title,
  confirmLabel,
  children,
  onClose,
  onConfirm,
}: ConfirmDialogProps) {
  const [error, setError] = useState<string>();
  const close = () => {
    setError(undefined);
    onClose();
  };
  // The dialog stays open while the promise is pending and when it rejects, so rethrow after noting why.
  const confirm = async () => {
    setError(undefined);
    try {
      await onConfirm();
    } catch (caught) {
      setError(errorText(caught));
      throw caught;
    }
  };

  return (
    <AlertDialog
      open={isOpen}
      onOpenChange={(open) => !open && close()}
      title={title}
      confirmLabel={confirmLabel}
      danger
      onConfirm={confirm}
    >
      <div className="text-body-regular text-text-secondary">{children}</div>
      {error && <p className="mt-3 text-body-2-medium text-text-error-primary">{error}</p>}
    </AlertDialog>
  );
}
