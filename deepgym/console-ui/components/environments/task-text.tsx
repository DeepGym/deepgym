import type { ReactNode } from 'react';

/** A block of a task statement: a heading, a list, a fenced code block or a paragraph. */
type Block =
  | { kind: 'heading'; text: string }
  | { kind: 'list'; items: string[] }
  | { kind: 'code'; text: string }
  | { kind: 'paragraph'; text: string };

/**
 * Split a task statement written in Markdown into blocks. Only what task statements use: `#`
 * headings, `-` or `*` lists, ``` fences and paragraphs; anything else stays as plain text.
 */
export function blocks(source: string): Block[] {
  const out: Block[] = [];
  const lines = source.replace(/\r\n?/g, '\n').split('\n');
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index];
    if (line.trimStart().startsWith('```')) {
      const code: string[] = [];
      for (index++; index < lines.length && !lines[index].trimStart().startsWith('```'); index++) {
        code.push(lines[index]);
      }
      out.push({ kind: 'code', text: code.join('\n') });
    } else if (/^#{1,6}\s/.test(line)) {
      out.push({ kind: 'heading', text: line.replace(/^#+\s+/, '') });
    } else if (/^\s*[-*]\s/.test(line)) {
      const item = line.replace(/^\s*[-*]\s+/, '');
      const last = out.at(-1);
      if (last?.kind === 'list') last.items.push(item);
      else out.push({ kind: 'list', items: [item] });
    } else if (line.trim()) {
      const last = out.at(-1);
      if (last?.kind === 'paragraph' && lines[index - 1]?.trim()) last.text += ` ${line.trim()}`;
      else out.push({ kind: 'paragraph', text: line.trim() });
    }
  }
  return out;
}

/** `inline code` as code; the rest as text. */
function inline(text: string): ReactNode[] {
  return text.split(/(`[^`]+`)/).map((part, index) =>
    part.startsWith('`') && part.endsWith('`') && part.length > 1 ? (
      <code
        key={index}
        className="rounded-sm bg-background-secondary-default px-1 font-mono text-caption-1-regular"
      >
        {part.slice(1, -1)}
      </code>
    ) : (
      part
    ),
  );
}

/** A task statement as readable prose; the raw file is on the Files tab. */
export function TaskText({ source }: { source: string }) {
  const parsed = blocks(source);
  if (!parsed.length)
    return <p className="text-body-2-regular text-text-tertiary">This task has an empty statement.</p>;
  return (
    <div className="flex min-w-0 flex-col gap-2 text-body-2-regular text-text-primary">
      {parsed.map((block, index) => {
        if (block.kind === 'heading') {
          return (
            <h3 key={index} className="pt-1 text-body-2-medium text-text-primary">
              {inline(block.text)}
            </h3>
          );
        }
        if (block.kind === 'list') {
          return (
            <ul key={index} className="flex list-disc flex-col gap-0.5 ps-5">
              {block.items.map((item, at) => (
                <li key={at} className="break-words">
                  {inline(item)}
                </li>
              ))}
            </ul>
          );
        }
        if (block.kind === 'code') {
          return (
            <pre
              key={index}
              className="scrollbar-thin overflow-x-auto rounded-md bg-background-secondary-default px-3 py-2 font-mono text-caption-1-regular"
            >
              {block.text}
            </pre>
          );
        }
        return (
          <p key={index} className="break-words">
            {inline(block.text)}
          </p>
        );
      })}
    </div>
  );
}
