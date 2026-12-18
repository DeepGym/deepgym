import { Markdown } from '@/components/ui/markdown';

/** A task statement as readable prose (`Markdown`); the raw file is on the Files tab. */
export function TaskText({ source }: { source: string }) {
  if (!source.trim())
    return <p className="text-body-2-regular text-text-tertiary">This task has an empty statement.</p>;
  return <Markdown source={source} className="text-body-2-regular text-text-primary" />;
}
