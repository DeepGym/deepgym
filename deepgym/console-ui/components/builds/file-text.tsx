import { CodeBlock } from '@/components/affect/code-block-clean';

/** Prose wraps; every other file keeps its lines and scrolls sideways. */
const PROSE = /\.(md|txt)$/;

/**
 * What to ask the block to color a file as: what follows the last dot of its path, which is the
 * extension of a file that has one. The block finds a language as a key of a plain object, where
 * "constructor" and "__proto__" find what every object has and stop the page. Such a word is no
 * language, so none is asked for.
 */
function languageOf(path: string): string | undefined {
  const extension = path.slice(path.lastIndexOf('.') + 1);
  return extension.toLowerCase() in Object.prototype ? undefined : extension;
}

interface FileTextProps {
  /** Where the file is: it picks the colors, by the extension, where the block knows the language. */
  path: string;
  /** The whole file. The block's copy button copies exactly this. */
  text: string;
  /** What the block is called; the path unless given. */
  label?: string;
  /** Past this height the text scrolls inside the block; without it the block is as tall as the file. */
  maxHeight?: string;
}

/** The text of one file, whole and numbered. */
export function FileText({ path, text, label = path, maxHeight }: FileTextProps) {
  return (
    <CodeBlock
      code={text}
      filename={label}
      // The block colors the languages it knows and shows the rest plain.
      language={languageOf(path)}
      showLineNumbers
      wrap={PROSE.test(path)}
      maxHeight={maxHeight}
    />
  );
}
