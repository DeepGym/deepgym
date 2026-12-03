'use client';

import type { ReactNode } from 'react';
import { Modal as AriaModal, Dialog, Heading, ModalOverlay } from 'react-aria-components';
import { CloseButton } from '@/components/base/buttons/close-button';
import { cx } from '@/utils/cx';

interface OverlayProps {
  isOpen: boolean;
  onClose: () => void;
  /** Accessible name and visible heading. */
  title: ReactNode;
  /** Plain-text name for assistive tech when `title` is not a string. */
  'aria-label'?: string;
  /** Rendered under the heading. */
  description?: ReactNode;
  children: ReactNode;
  className?: string;
}

const scrim = (state: { isEntering: boolean; isExiting: boolean }) =>
  cx(
    'fixed inset-0 z-50 flex bg-black/45 backdrop-blur-[2px] transition-opacity duration-200',
    (state.isEntering || state.isExiting) && 'opacity-0',
  );

function Header({ title, description, onClose }: Pick<OverlayProps, 'title' | 'description' | 'onClose'>) {
  return (
    <header className="flex items-start gap-3 border-b border-separator-border px-5 py-4">
      <div className="min-w-0 flex-1">
        <Heading slot="title" className="text-page-title text-text-primary">
          {title}
        </Heading>
        {description && <div className="mt-0.5 text-body-regular text-text-secondary">{description}</div>}
      </div>
      <CloseButton size="md" aria-label="Close" onClick={onClose} />
    </header>
  );
}

/** Right-side drawer for details (react-aria modal: focus trap, Esc to close) on BoardUI surfaces. */
export function Drawer({ isOpen, onClose, title, description, children, className, ...rest }: OverlayProps) {
  return (
    <ModalOverlay
      isOpen={isOpen}
      onOpenChange={(open) => !open && onClose()}
      isDismissable
      className={(state) => cx(scrim(state), 'justify-end')}
    >
      <AriaModal
        className={(state) =>
          cx(
            'flex h-full w-full max-w-180 flex-col border-s border-border-button-default bg-background-secondary-default shadow-xl transition-transform duration-250 ease-out sm:m-2 sm:h-[calc(100%-16px)] sm:rounded-lg sm:border',
            (state.isEntering || state.isExiting) && 'translate-x-full rtl:-translate-x-full',
            className,
          )
        }
      >
        <Dialog aria-label={rest['aria-label']} className="flex min-h-0 flex-1 flex-col outline-none">
          <Header title={title} description={description} onClose={onClose} />
          <div className="scrollbar-thin min-h-0 flex-1 overflow-y-auto px-5 py-4">{children}</div>
        </Dialog>
      </AriaModal>
    </ModalOverlay>
  );
}
