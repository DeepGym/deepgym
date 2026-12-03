'use client';

import { type ReactNode, useId } from 'react';
import { Button } from '@/components/affect/button-clean';
import { Dialog } from '@/components/affect/dialog-clean';
import { Notice } from './notice';

interface FormDialogProps {
  title: string;
  description: string;
  /** A line beside the buttons, such as what goes on once the dialog has closed. */
  note?: ReactNode;
  submitLabel: string;
  /** Only for a button that starts something (DESIGN.md section 6). */
  submitIcon?: ReactNode;
  /** Whether the form can be sent as it stands; the submit button is off until it can. */
  ready: boolean;
  /** True while the form is being sent, so it is not sent twice. */
  busy: boolean;
  /** Why the last send failed; shown under the fields. */
  error: string | undefined;
  /** Cancel, Escape or a press outside the dialog: close without sending. */
  onClose: () => void;
  onSubmit: () => void;
  /** The fields. */
  children: ReactNode;
}

/**
 * A dialog that holds one form: its fields, why the last send failed under them, and Cancel and
 * the submit button in the footer. It is the wide dialog, since a form here has a list to pick
 * from or two columns of fields. Enter in a field sends the form as the button does, and only
 * once it is `ready`. It is open while it is mounted: mount it when it opens, so every opening
 * starts from fresh fields.
 */
export function FormDialog({
  title,
  description,
  note,
  submitLabel,
  submitIcon,
  ready,
  busy,
  error,
  onClose,
  onSubmit,
  children,
}: FormDialogProps) {
  const formId = useId();
  return (
    <Dialog
      open
      onOpenChange={(open) => !open && onClose()}
      title={title}
      description={description}
      size="lg"
      footer={
        <>
          {note && (
            <p className="me-auto min-w-0 flex-1 basis-60 text-caption-1-medium text-text-tertiary">{note}</p>
          )}
          <Button variant="secondary" onClick={onClose}>
            Cancel
          </Button>
          <Button type="submit" form={formId} icon={submitIcon} disabled={!ready || busy}>
            {submitLabel}
          </Button>
        </>
      }
    >
      <form
        id={formId}
        className="flex flex-col gap-4"
        onSubmit={(event) => {
          event.preventDefault();
          if (ready) onSubmit();
        }}
      >
        {children}
        {error && <Notice tone="error">{error}</Notice>}
      </form>
    </Dialog>
  );
}
