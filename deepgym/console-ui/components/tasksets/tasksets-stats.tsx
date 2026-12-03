import { MetricStrip } from '@/components/ui/metric-strip';
import { Stat, untilLoaded } from '@/components/ui/stat';
import { formatCount, formatScore, plural, timeAgo } from '@/lib/format';
import type { TaskSetSummary } from '@/lib/types';
import { modelLabel } from './solver-name';

/**
 * The task sets page's headline over every task set, four cards: the sets, the environments they
 * group, the attempts at them, and the best mean score a model has on any one of them. While the
 * sets load each number is a dash with no note under it: nothing is known yet.
 */
export function TaskSetsStats({ tasksets }: { tasksets: TaskSetSummary[] | undefined }) {
  // Before the first task set the table's one line says so, and four empty stats would only repeat it.
  if (tasksets?.length === 0) return null;
  const all = tasksets ?? [];
  const environments = new Set(all.flatMap((set) => set.environments)).size;
  // An attempt at an environment two sets share is an attempt at each of them, and counts in both.
  const attempts = all.reduce((total, set) => total + set.attempts, 0);
  const attempted = all.filter((set) => set.attempts > 0).length;
  // A set no model was judged on has no best score, which is not a score of 0.
  const best = all
    .flatMap(({ name, best_model: model, best_mean_score: score }) =>
      model && score !== null ? [{ name, model, score }] : [],
    )
    .toSorted((a, b) => b.score - a.score)
    .at(0);
  const { value, note } = untilLoaded(tasksets !== undefined);

  return (
    <MetricStrip>
      <Stat
        label="Task sets"
        value={value(String(all.length))}
        // The sets come most recently updated first.
        note={all.length ? `last updated ${timeAgo(all[0].updated_at)}` : undefined}
      />
      <Stat label="Environments" value={value(String(environments))} note={note('each counted once')} />
      <Stat
        label="Attempts"
        value={value(String(attempts))}
        note={note(
          `models and solutions, ${formatCount(attempted)} of ${plural(all.length, 'set')} attempted`,
        )}
      />
      <Stat
        label="Best mean score"
        value={value(formatScore(best?.score))}
        note={note(best ? `${modelLabel(best.model)} on ${best.name}` : 'no model judged')}
      />
    </MetricStrip>
  );
}
