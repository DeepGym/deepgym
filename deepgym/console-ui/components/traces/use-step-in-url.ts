import { useEffect, useRef } from 'react';
import { useQueryParam } from '@/lib/use-query-param';
import { type Stepper, useStepper } from '@/lib/use-stepper';

/**
 * The least time between two writes of the selected step to the URL. A browser refuses history
 * writes that come too fast (Safari: 100 in 30 seconds), and a held key steps many times a second.
 */
const STEP_URL_PAUSE_MS = 1000;

/**
 * The page's stepper, with the selected step kept in the URL as ?step= (counted from 1; the first
 * step leaves it out), so a refresh or a pasted link opens the same step. A step the trace does not
 * have falls back to the nearest one it has. While `held`, the step is not written.
 */
export function useStepInUrl(count: number, held: boolean): Stepper {
  const [asked] = useQueryParam('step');
  const stepper = useStepper(count, Number.parseInt(asked ?? '', 10) - 1 || 0);
  const wanted = stepper.index > 0 ? String(stepper.index + 1) : null;
  // When the step was last written, on the page's own clock.
  const written = useRef(Number.NEGATIVE_INFINITY);
  useEffect(() => {
    if (wanted === asked || held) return;
    // To the history entry itself, from the address as it is then.
    const write = () => {
      const url = new URL(window.location.href);
      if (wanted) url.searchParams.set('step', wanted);
      else url.searchParams.delete('step');
      window.history.replaceState(null, '', url);
      written.current = performance.now();
    };
    // At once, so a refresh right after a step opens that step: a browser reloads the address it
    // has when the refresh starts. A step that follows a write too closely waits its turn.
    const wait = written.current + STEP_URL_PAUSE_MS - performance.now();
    if (wait <= 0) {
      write();
      return;
    }
    const timer = setTimeout(write, wait);
    // A hidden page may be closed before the wait is over, and coming back to it (Back, or the
    // tab opened again) reads the address it was left with.
    const leave = () => {
      if (document.visibilityState === 'hidden') write();
    };
    document.addEventListener('visibilitychange', leave);
    return () => {
      clearTimeout(timer);
      document.removeEventListener('visibilitychange', leave);
    };
  }, [wanted, asked, held]);
  return stepper;
}
