import type { ReactNode } from 'react';
import { Kbd } from '@/components/affect/kbd-clean';
import { cx } from '@/utils/cx';
import type { ActionMark, Point, ScrollDirection } from './describe-action';

const TOWARDS: Record<ScrollDirection, Point> = {
  up: { x: 0, y: -1 },
  down: { x: 0, y: 1 },
  left: { x: -1, y: 0 },
  right: { x: 1, y: 0 },
};

const round = (value: number) => Math.round(value * 10) / 10;

interface Arrow {
  /** The head's three corners, tip first, as SVG polygon points. */
  head: string;
  /** Where the shaft meets the head. */
  neck: Point;
}

/** An arrow from `from` whose tip is `to`, with a head `size` long (shorter on a short arrow); null when they are one point. */
export function arrow(from: Point, to: Point, size: number): Arrow | null {
  const length = Math.hypot(to.x - from.x, to.y - from.y);
  if (length === 0) return null;
  const along = { x: (to.x - from.x) / length, y: (to.y - from.y) / length };
  const reach = Math.min(size, length);
  const neck = { x: round(to.x - along.x * reach), y: round(to.y - along.y * reach) };
  const half = reach / 2;
  const corners = [
    to,
    { x: neck.x - along.y * half, y: neck.y + along.x * half },
    { x: neck.x + along.y * half, y: neck.y - along.x * half },
  ];
  return { head: corners.map((corner) => `${round(corner.x)},${round(corner.y)}`).join(' '), neck };
}

type ScrollMark = Extract<ActionMark, { kind: 'scroll' }>;

/** A scroll's arrow, `reach` long each way from its point, or from the frame's centre when it has none. */
export function scrollArrow(mark: ScrollMark, width: number, height: number, reach: number) {
  const at = mark.at ?? { x: width / 2, y: height / 2 };
  const towards = TOWARDS[mark.direction];
  return {
    at,
    from: { x: at.x - towards.x * reach, y: at.y - towards.y * reach },
    to: { x: at.x + towards.x * reach, y: at.y + towards.y * reach },
  };
}

/** Strokes keep their width at any display size; the white edge keeps a mark readable on any screen. */
const STROKE = { vectorEffect: 'non-scaling-stroke' } as const;

function Vector({ from, to, unit, dot }: { from: Point; to: Point; unit: number; dot?: boolean }) {
  const tip = arrow(from, to, unit * 2.4);
  return (
    <>
      {tip && (
        <>
          <line
            x1={from.x}
            y1={from.y}
            x2={tip.neck.x}
            y2={tip.neck.y}
            strokeWidth={5}
            className="stroke-white"
            {...STROKE}
          />
          <line
            data-shaft
            x1={from.x}
            y1={from.y}
            x2={tip.neck.x}
            y2={tip.neck.y}
            strokeWidth={2.5}
            className="stroke-accent"
            {...STROKE}
          />
          <polygon points={tip.head} strokeWidth={1} className="fill-accent stroke-white" {...STROKE} />
        </>
      )}
      {dot && (
        <circle
          cx={from.x}
          cy={from.y}
          r={unit * 0.6}
          strokeWidth={1.5}
          className="fill-accent stroke-white"
          {...STROKE}
        />
      )}
    </>
  );
}

function Ripple({ at, rings, unit }: { at: Point; rings: 1 | 2; unit: number }) {
  const each = Array.from({ length: rings }, (_, ring) => ring);
  return (
    <>
      {each.map((ring) => (
        <circle
          key={ring}
          data-ring
          cx={at.x}
          cy={at.y}
          r={unit * (1.6 + ring * 1.1)}
          strokeWidth={2}
          className={cx('stroke-accent', ring === 0 ? 'fill-accent/20' : 'fill-none')}
          {...STROKE}
        />
      ))}
      {/* A ring that expands twice, then rests on the first ring above. Reduced motion gives it no time, which leaves the rings above. */}
      {each.map((ring) => (
        <circle
          key={`wave-${ring}`}
          cx={at.x}
          cy={at.y}
          r={unit * 1.6}
          strokeWidth={2}
          className="origin-center animate-ping fill-none stroke-accent [animation-iteration-count:2] [transform-box:fill-box]"
          style={{ animationDelay: `${ring * 250}ms` }}
          {...STROKE}
        />
      ))}
      <circle
        cx={at.x}
        cy={at.y}
        r={unit * 0.45}
        strokeWidth={1.5}
        className="fill-accent stroke-white"
        {...STROKE}
      />
    </>
  );
}

interface TagProps {
  at: Point;
  width: number;
  height: number;
  /** Under the point instead of beside it, for a mark that runs sideways. */
  below?: boolean;
  children: ReactNode;
}

/** A word by a point, in display pixels so it reads at any size; left of a point near the right edge. */
function Tag({ at, width, height, below, children }: TagProps) {
  const place = below
    ? 'mt-4 -translate-x-1/2'
    : at.x > width * 0.8
      ? '-ms-4 -translate-x-full -translate-y-1/2'
      : 'ms-4 -translate-y-1/2';
  return (
    <span
      className={cx(
        'absolute rounded-sm bg-background-primary-default px-1.5 py-0.5 text-caption-1-medium text-text-primary tabular-nums shadow-card',
        place,
      )}
      style={{ left: `${(at.x / width) * 100}%`, top: `${(at.y / height) * 100}%` }}
    >
      {children}
    </span>
  );
}

/** A keycap-style pill at the bottom of the frame; long text wraps and scrolls inside it, never cut. */
function Pill({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="absolute inset-0 flex items-end justify-center p-2">
      {/* The shadow carries the hairline, as on a card. */}
      <div className="scrollbar-thin pointer-events-auto flex max-h-1/2 max-w-full items-baseline gap-2 overflow-y-auto rounded-md bg-background-primary-default px-2.5 py-1.5 shadow-popover">
        <span className="shrink-0 text-caption-1-medium text-text-tertiary">{label}</span>
        {children}
      </div>
    </div>
  );
}

interface ActionOverlayProps {
  mark: ActionMark;
  /** The screenshot's natural size: marks are placed in its pixels. */
  width: number;
  height: number;
}

/**
 * An action drawn over the screen it was taken from: a ripple where the pointer clicked, a vector
 * for a drag, an arrow for a scroll, a pill for typed text or a key chord. Decorative: the action
 * is also written out in text wherever a frame is shown.
 */
export function ActionOverlay({ mark, width, height }: ActionOverlayProps) {
  // Shapes are sized against the screenshot, so they keep their share of the frame at any size.
  const unit = Math.max(width, height) / 100;
  const scroll = mark.kind === 'scroll' ? scrollArrow(mark, width, height, unit * 3) : null;
  return (
    <div aria-hidden data-mark={mark.kind} className="pointer-events-none absolute inset-0">
      {(mark.kind === 'point' || mark.kind === 'drag' || scroll) && (
        <svg aria-hidden viewBox={`0 0 ${width} ${height}`} className="absolute inset-0 size-full">
          {mark.kind === 'point' && <Ripple at={mark.at} rings={mark.rings} unit={unit} />}
          {mark.kind === 'drag' && <Vector from={mark.from} to={mark.to} unit={unit} dot />}
          {scroll && <Vector from={scroll.from} to={scroll.to} unit={unit} />}
        </svg>
      )}
      {mark.kind === 'point' && mark.label && (
        <Tag at={mark.at} width={width} height={height}>
          {mark.label}
        </Tag>
      )}
      {mark.kind === 'scroll' && scroll && (
        <Tag
          at={scroll.at}
          width={width}
          height={height}
          below={mark.direction === 'left' || mark.direction === 'right'}
        >
          x{mark.amount}
        </Tag>
      )}
      {mark.kind === 'text' && (
        <Pill label="typed">
          <span className="min-w-0 font-mono text-body-2-medium break-words whitespace-pre-wrap text-text-primary">
            {mark.text}
          </span>
        </Pill>
      )}
      {mark.kind === 'keys' && (
        <Pill label="key">
          {/* Drawn as the keys were recorded: "ctrl" stays Ctrl on a Mac too. */}
          <Kbd keys={mark.keys} platform="other" size="md" />
        </Pill>
      )}
    </div>
  );
}
