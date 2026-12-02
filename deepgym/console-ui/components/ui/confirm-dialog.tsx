'use client';

import { RiDeleteBinLine } from '@remixicon/react';
import { type ReactNode, useState } from 'react';
import { Button } from '@/components/base/buttons/button';
import { Modal } from '@/components/ui/overlay';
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
  const [busy, setBusy] = useState(false);
  const close = () => {
    setError(undefined);
    onClose();
  };

  const confirm = async () => {
    setBusy(true);
    setError(undefined);
    try {
      await onConfirm();
      close();
    } catch (caught) {
      setError(errorText(caught));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal
      isOpen={isOpen}
      onClose={close}
      title={title}
      className="max-w-md"
      footer={
        <>
          <Button variant="secondary" onClick={close}>
            Cancel
          </Button>
          <Button variant="danger" leadingIcon={RiDeleteBinLine} disabled={busy} onClick={confirm}>
            {confirmLabel}
          </Button>
        </>
      }
    >
      <div className="text-body-regular text-text-secondary">{children}</div>
      {error && <p className="mt-3 text-body-2-medium text-text-error-primary">{error}</p>}
    </Modal>
  );
}
