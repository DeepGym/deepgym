'use client';

import { RiMore2Line } from '@remixicon/react';
import type { ColumnDef } from '@tanstack/react-table';
import { useContext, useEffect, useState } from 'react';
import { TableStateContext } from 'react-aria-components';
import { Badge } from '@/components/affect/badge-clean';
import { DropdownMenu } from '@/components/affect/dropdown-menu-clean';
import { IconButton } from '@/components/affect/icon-button-clean';
import { DataTable, NAME_CELL } from '@/components/ui/data-table';
import { NameLine } from '@/components/ui/name-column';
import { timeAgo } from '@/lib/format';
import type { RunningSandbox } from '@/lib/types';

function RowActions({ sandbox, onKill }: { sandbox: RunningSandbox; onKill: () => void }) {
  const [open, setOpen] = useState(false);
  const pauseTableKeys = useContext(TableStateContext)?.setKeyboardNavigationDisabled;
  // The menu opens inside the table cell, where the table would take its arrow keys to move rows.
  useEffect(() => {
    if (!open) return;
    pauseTableKeys?.(true);
    return () => pauseTableKeys?.(false);
  }, [open, pauseTableKeys]);
  return (
    <DropdownMenu
      align="end"
      aria-label="Sandbox actions"
      open={open}
      onOpenChange={setOpen}
      trigger={({ triggerProps }) => (
        <IconButton size="sm" icon={<RiMore2Line />} label={`Actions for ${sandbox.id}`} {...triggerProps} />
      )}
      items={[
        { label: 'Copy name', onSelect: () => void navigator.clipboard.writeText(sandbox.id) },
        { label: 'Kill', danger: true, onSelect: onKill },
      ]}
    />
  );
}

/**
 * A start time as `docker ps` prints it: `2026-12-02 21:04:01 +0530 IST`. No browser reads that
 * the same way, so the cell hands the date parser `2026-12-02T21:04:01+05:30` in its place.
 */
const DOCKER_TIME = /^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}) ([+-]\d{2})(\d{2}) \S+$/;

/** Live containers of one provider. */
export function SandboxTable({
  sandboxes,
  onKill,
}: {
  sandboxes: RunningSandbox[];
  onKill: (sandbox: RunningSandbox) => void;
}) {
  // A phone keeps the name, the state and the menu that kills the container; the rest come back with
  // room. With the image in view the two share the width, so no column stands alone at the far end.
  const columns: ColumnDef<RunningSandbox>[] = [
    {
      id: 'id',
      accessorKey: 'id',
      header: 'Name',
      cell: ({ row }) => <NameLine text={row.original.id} className="block" />,
      meta: { className: `${NAME_CELL} font-mono text-text-primary @min-[56rem]:w-2/5` },
    },
    {
      id: 'image',
      accessorKey: 'image',
      header: 'Image',
      cell: ({ row }) => <NameLine text={row.original.image} className="block" />,
      meta: { className: 'w-1/3 max-w-0 truncate font-mono text-text-secondary', hideBelow: '56rem' },
    },
    {
      id: 'state',
      accessorKey: 'state',
      header: 'State',
      cell: ({ row }) => (
        <Badge tone={row.original.state === 'running' ? 'info' : 'neutral'}>{row.original.state}</Badge>
      ),
      meta: { className: 'whitespace-nowrap @min-[40rem]:min-w-24' },
    },
    {
      id: 'started',
      accessorKey: 'started',
      header: 'Started',
      cell: ({ row }) => {
        const started = new Date(row.original.started.replace(DOCKER_TIME, '$1T$2$3:$4'));
        return Number.isNaN(started.getTime()) ? row.original.started : timeAgo(started.toISOString());
      },
      meta: { className: 'min-w-28 whitespace-nowrap text-text-secondary', hideBelow: '40rem' },
    },
    {
      id: 'actions',
      header: '',
      enableSorting: false,
      cell: ({ row }) => <RowActions sandbox={row.original} onKill={() => onKill(row.original)} />,
      meta: { align: 'end', className: 'w-10' },
    },
  ];
  return <DataTable label="Sandboxes" data={sandboxes} columns={columns} />;
}
