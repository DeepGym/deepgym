import {
  type RemixiconComponentType,
  RiBox3Line,
  RiDashboardLine,
  RiFilmLine,
  RiListCheck3,
  RiPlayCircleLine,
  RiRobot2Line,
  RiRouteLine,
  RiShieldCheckLine,
  RiStackLine,
} from '@remixicon/react';

export interface NavItem {
  href: string;
  label: string;
  icon: RemixiconComponentType;
  /** Two-key shortcut, e.g. "g r". */
  chord: string;
}

/** The console's pages, shared by the sidebar, the command palette and the shortcuts. */
export const NAV: NavItem[] = [
  { href: '/', label: 'Overview', icon: RiDashboardLine, chord: 'g o' },
  { href: '/environments/', label: 'Environments', icon: RiStackLine, chord: 'g e' },
  { href: '/tasksets/', label: 'Task sets', icon: RiListCheck3, chord: 'g t' },
  { href: '/runs/', label: 'Runs', icon: RiPlayCircleLine, chord: 'g r' },
  { href: '/jobs/', label: 'Jobs', icon: RiRobot2Line, chord: 'g j' },
  { href: '/episodes/', label: 'Episodes', icon: RiFilmLine, chord: 'g p' },
  { href: '/traces/', label: 'Traces', icon: RiRouteLine, chord: 'g x' },
  { href: '/sandboxes/', label: 'Sandboxes', icon: RiBox3Line, chord: 'g s' },
  { href: '/qa/', label: 'QA', icon: RiShieldCheckLine, chord: 'g q' },
];

/** True if `pathname` is `href` or one of its sub-pages. */
export function isActive(href: string, pathname: string): boolean {
  return href === '/' ? pathname === '/' : pathname.startsWith(href.replace(/\/$/, ''));
}
