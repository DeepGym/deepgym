import { Button } from '@/components/affect/button-clean';

interface Choice {
  value: string;
  label: string;
  /** How many items the choice holds, shown after its label. */
  count?: number;
}

interface ChoiceChipsProps {
  /** What the choices are of; names the group to a screen reader. */
  label: string;
  options: Choice[];
  value: string;
  onChange: (value: string) => void;
}

/**
 * One choice out of a list too long, or too wordy, for one line: each is a button, the pressed one
 * is the choice, and they wrap onto as many lines as they need, so none is cut or scrolled out of
 * sight. Up to six short options that fit their row are a segmented control.
 */
export function ChoiceChips({ label, options, value, onChange }: ChoiceChipsProps) {
  return (
    <fieldset aria-label={label} className="flex min-w-0 flex-wrap gap-1">
      {options.map((option) => {
        const selected = option.value === value;
        return (
          <Button
            key={option.value}
            size="sm"
            variant={selected ? 'secondary' : 'ghost'}
            aria-pressed={selected}
            onClick={() => onChange(option.value)}
          >
            {option.label}
            {option.count !== undefined && (
              <span className="ms-1 tabular-nums text-text-secondary">{option.count}</span>
            )}
          </Button>
        );
      })}
    </fieldset>
  );
}
