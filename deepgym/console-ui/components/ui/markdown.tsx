import type { ReactNode } from 'react';
import { blocks, type Inline, inlines, type List } from '@/lib/markdown';
import { cx } from '@/utils/cx';
import { TextLink } from './text-link';

/** A link a reader can follow: to a web page or an email address. A path in a sandbox is none. */
const OPENS = /^(?:https?:\/\/|mailto:)/i;
/** The quiet fill of code, inline or fenced. */
const CODE_FILL = 'bg-background-secondary-default font-mono text-caption-1-regular';
/** A table cell's room: the head's in its label style, a row's at the top of the cell. */
const HEAD_CELL = 'px-2 py-1 text-start text-caption-1-medium text-text-tertiary';
const CELL = 'px-2 py-1 align-top break-words';

/** A piece of a line (`inlines`) as the page shows it; the words of a mark can hold marks of their own. */
function Piece({ piece }: { piece: Inline }): ReactNode {
  if (piece.kind === 'text') return piece.text;
  if (piece.kind === 'code') return <code className={cx(CODE_FILL, 'rounded-sm px-1')}>{piece.text}</code>;
  const words = <Line text={piece.text} />;
  if (piece.kind === 'strong') return <strong className="font-medium">{words}</strong>;
  if (piece.kind === 'em') return <em>{words}</em>;
  // A link to a file in the sandbox has nowhere to go from here: its words, and its path on hover.
  return OPENS.test(piece.href) ? (
    <TextLink href={piece.href} target="_blank" rel="noreferrer">
      {words}
    </TextLink>
  ) : (
    <span title={piece.href}>{words}</span>
  );
}

/** A line with its marks. */
function Line({ text }: { text: string }) {
  return inlines(text).map((piece, index) => <Piece key={index} piece={piece} />);
}

/** A list, and the lists indented under its items. */
function ListBlock({ list }: { list: List }) {
  const Tag = list.ordered ? 'ol' : 'ul';
  return (
    <Tag className={cx('flex flex-col gap-0.5 ps-5', list.ordered ? 'list-decimal' : 'list-disc')}>
      {list.items.map((item, index) => (
        <li key={index} className="break-words">
          <Line text={item.text} />
          {item.list && <ListBlock list={item.list} />}
        </li>
      ))}
    </Tag>
  );
}

/**
 * A text written in Markdown, as readable prose (`blocks`): a task statement, or what a model said.
 * In the size and color of where it is, which `className` can set. A table scrolls sideways when it
 * is wider than its place; nothing is cut.
 */
export function Markdown({ source, className }: { source: string; className?: string }) {
  return (
    <div className={cx('flex min-w-0 flex-col gap-2', className)}>
      {blocks(source).map((block, index) => {
        if (block.kind === 'heading') {
          return (
            <h3 key={index} className="pt-1 text-body-2-medium text-text-primary">
              <Line text={block.text} />
            </h3>
          );
        }
        if (block.kind === 'list') return <ListBlock key={index} list={block} />;
        if (block.kind === 'code') {
          return (
            <pre key={index} className={cx(CODE_FILL, 'scrollbar-thin overflow-x-auto rounded-md px-3 py-2')}>
              {block.text}
            </pre>
          );
        }
        if (block.kind === 'table') {
          return (
            <div key={index} className="scrollbar-thin overflow-x-auto">
              <table className="w-full">
                <thead className="border-b border-separator-border">
                  <tr>
                    {block.head.map((cell, at) => (
                      <th key={at} scope="col" className={HEAD_CELL}>
                        <Line text={cell} />
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {block.rows.map((row, at) => (
                    <tr key={at} className="border-b border-separator-border last:border-0">
                      {row.map((cell, column) => (
                        <td key={column} className={CELL}>
                          <Line text={cell} />
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        }
        return (
          <p key={index} className="break-words">
            <Line text={block.text} />
          </p>
        );
      })}
    </div>
  );
}
