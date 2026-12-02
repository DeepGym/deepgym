import type { ReactNode } from 'react';
import { Breadcrumb, BreadcrumbItem } from '@/components/base/breadcrumb/breadcrumb';

export interface Crumb {
  label: ReactNode;
  href?: string;
}

interface PageHeaderProps {
  title: ReactNode;
  description?: ReactNode;
  /** A detail page's trail, parent first; the last crumb is the current page. */
  breadcrumb?: Crumb[];
  actions?: ReactNode;
}

/** Page title block: the breadcrumb on detail pages, title, one line of description, actions on the right. */
export function PageHeader({ title, description, breadcrumb, actions }: PageHeaderProps) {
  return (
    <div className="flex flex-col gap-3 pt-3 pb-6 sm:flex-row sm:items-end sm:justify-between">
      <div className="min-w-0">
        {breadcrumb && (
          <Breadcrumb className="mb-2 -ms-1">
            {breadcrumb.map((crumb, index) => (
              <BreadcrumbItem key={index} href={crumb.href} current={index === breadcrumb.length - 1}>
                {crumb.label}
              </BreadcrumbItem>
            ))}
          </Breadcrumb>
        )}
        <h1 className="break-words pb-0.5 font-display text-title-1-semibold tracking-tight text-text-primary">
          {title}
        </h1>
        {description && <p className="mt-1 text-body-regular text-text-secondary">{description}</p>}
      </div>
      {actions && <div className="flex shrink-0 flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}
