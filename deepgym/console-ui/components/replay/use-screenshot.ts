'use client';

import { useEffect, useRef, useState } from 'react';
import { apiFetch, errorText } from '@/lib/api';

interface Screenshot {
  /** The API path it came from, which names its episode or trace and frame. */
  path: string;
  /** What it shows, as its caller named it when asking for it. */
  alt: string;
  url: string;
}

interface ScreenshotLoad {
  /** Object URL of the screenshot at the path asked for, once it has loaded. */
  url?: string;
  /** Why that screenshot failed to load. */
  error?: string;
  /** The screenshot that loaded last, which may be an earlier path's. */
  last?: Screenshot;
}

/** A screenshot on hand: one request and one object URL, shared by everything that shows it. */
interface Held {
  path: string;
  /** How many places hold it. */
  readers: number;
  /** Its object URL, or why it did not load. */
  url: Promise<string>;
  /** Ended when the last reader lets go: that stops the request, or frees the URL it brought. */
  lifetime: AbortController;
}

/**
 * The screenshots on hand, by API path. The server sends no cache header, so without this the
 * frame, its thumb and a copy fetched ahead would each ask for the same file.
 */
const onHand = new Map<string, Held>();

/** Fetch the screenshot at `path` as an object URL that lasts until `ended` aborts. */
async function objectUrl(path: string, ended: AbortSignal): Promise<string> {
  const response = await apiFetch(path, { signal: ended });
  const blob = await response.blob();
  // Let go of once the answer was past stopping: no URL is made for it.
  ended.throwIfAborted();
  const url = URL.createObjectURL(blob);
  ended.addEventListener('abort', () => URL.revokeObjectURL(url));
  return url;
}

/** A failure is not kept on hand: whatever asks next tries again. */
async function forgetIfFailed(held: Held) {
  try {
    await held.url;
  } catch {
    if (onHand.get(held.path) === held) onHand.delete(held.path);
  }
}

/** Take a share of the screenshot at `path`, asking for it when nothing holds it yet. */
function hold(path: string): Held {
  const found = onHand.get(path);
  if (found) {
    found.readers += 1;
    return found;
  }
  const lifetime = new AbortController();
  const held: Held = { path, readers: 1, url: objectUrl(path, lifetime.signal), lifetime };
  onHand.set(path, held);
  void forgetIfFailed(held);
  return held;
}

/** Give a share back. The last one ends the screenshot's lifetime. */
function release(held: Held) {
  held.readers -= 1;
  if (held.readers > 0) return;
  if (onHand.get(held.path) === held) onHand.delete(held.path);
  held.lifetime.abort();
}

/**
 * The screenshot at API `path`, fetched with the DeepGym token (an <img src> can't send it) once
 * for everything that shows it. `url` and `error` are never another path's, so a frame never gets
 * the previous frame's image by accident. `last` is kept until a newer screenshot loads, so a
 * frame that fails can leave it on screen instead of a blank viewer.
 */
export function useScreenshot(path: string | null, alt = ''): ScreenshotLoad {
  const [last, setLast] = useState<Screenshot>();
  const [failed, setFailed] = useState<{ path: string; error: string }>();
  // The share behind `last`, readable by a load without restarting it.
  const kept = useRef<Held | undefined>(undefined);
  const name = useRef(alt);
  name.current = alt;

  useEffect(() => {
    if (path === null || kept.current?.path === path) return;
    let cancelled = false;
    // A path that failed earlier is asked for again, so it shows as loading, not its old error.
    setFailed(undefined);
    const held = hold(path);
    void (async () => {
      try {
        const url = await held.url;
        if (cancelled) return;
        if (kept.current) release(kept.current);
        kept.current = held;
        setLast({ path, alt: name.current, url });
      } catch (caught) {
        if (!cancelled) setFailed({ path, error: errorText(caught) });
      }
    })();
    return () => {
      cancelled = true;
      // Once it has loaded the share is `kept`'s, to give back when a newer screenshot loads.
      if (kept.current !== held) release(held);
    };
  }, [path]);

  useEffect(
    () => () => {
      if (kept.current) release(kept.current);
      kept.current = undefined;
    },
    [],
  );

  return {
    url: last?.path === path ? last.url : undefined,
    error: failed?.path === path ? failed.error : undefined,
    last,
  };
}
