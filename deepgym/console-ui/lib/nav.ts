import {
  type RemixiconComponentType,
  RiBox3Line,
  RiDashboardLine,
  RiFilmLine,
  RiHammerLine,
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

export interface NavGroup {
  /** Sentence-case heading; the first group has none. Never the name of a page in the group. */
  label?: string;
  items: NavItem[];
}

/** The pages in the order the sidebar shows them, in plain groups. */
export const NAV_GROUPS: NavGroup[] = [
  { items: [{ href: '/', label: 'Overview', icon: RiDashboardLine, chord: 'g o' }] },
  {
    label: 'Build',
    items: [
      { href: '/environments/', label: 'Environments', icon: RiStackLine, chord: 'g e' },
      { href: '/tasksets/', label: 'Task sets', icon: RiListCheck3, chord: 'g t' },
      { href: '/builds/', label: 'Builds', icon: RiHammerLine, chord: 'g b' },
    ],
  },
  {
    label: 'Evaluate',
    items: [
      { href: '/jobs/', label: 'Jobs', icon: RiRobot2Line, chord: 'g j' },
      { href: '/traces/', label: 'Traces', icon: RiRouteLine, chord: 'g x' },
      { href: '/runs/', label: 'Runs', icon: RiPlayCircleLine, chord: 'g r' },
      { href: '/episodes/', label: 'Episodes', icon: RiFilmLine, chord: 'g p' },
    ],
  },
  {
    label: 'Resources',
    items: [
      { href: '/qa/', label: 'QA', icon: RiShieldCheckLine, chord: 'g q' },
      { href: '/sandboxes/', label: 'Sandboxes', icon: RiBox3Line, chord: 'g s' },
    ],
  },
];

/** Every page, shared by the command palette and the shortcuts. */
export const NAV: NavItem[] = NAV_GROUPS.flatMap((group) => group.items);

/** True if `pathname` is `href` or one of its sub-pages. */
export function isActive(href: string, pathname: string): boolean {
  return href === '/' ? pathname === '/' : pathname.startsWith(href.replace(/\/$/, ''));
}
