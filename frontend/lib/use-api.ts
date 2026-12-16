"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, request } from "./api";

interface State<T> {
  key: string | null;
  scope: string | null;
  data: T | undefined;
  error: ApiError | null;
  updatedAt: number | null;
}

export interface ApiResult<T> {
  data: T | undefined;
  error: ApiError | null;
  /** First load of this key (nothing to show yet). */
  loading: boolean;
  /** A (re)fetch is running while older data may still be on screen. */
  refreshing: boolean;
  updatedAt: number | null;
  refresh: () => void;
}

/**
 * GET `path` through the dashboard proxy, again whenever `tick` changes.
 *
 * - `path === null` disables the hook.
 * - Data of the same `scope` (e.g. the same model) stays on screen while a new key loads, so
 *   changing the window refetches "in place" instead of flashing a skeleton.
 * - A slow response never overwrites a newer one, and a tick is skipped while the previous
 *   request for the same key is still running (no pile-up against a slow API).
 */
export function useApi<T>(path: string | null, tick = 0, scope: string | null = null): ApiResult<T> {
  const [state, setState] = useState<State<T>>({
    key: null,
    scope: null,
    data: undefined,
    error: null,
    updatedAt: null,
  });
  const [inflight, setInflight] = useState(0);
  const seq = useRef(0);
  const applied = useRef(0);
  const running = useRef<string | null>(null);
  const [manual, setManual] = useState(0);

  useEffect(() => {
    if (path === null) return;
    if (running.current === path) return;
    running.current = path;
    const id = ++seq.current;
    void (async () => {
      setInflight((n) => n + 1);
      try {
        const data = await request<T>(path);
        if (id > applied.current) {
          applied.current = id;
          setState({ key: path, scope, data, error: null, updatedAt: Date.now() });
        }
      } catch (e) {
        if (id > applied.current) {
          applied.current = id;
          const error = e instanceof ApiError ? e : new ApiError(0, String(e));
          // Keep whatever we already showed for this scope; just flag the error.
          setState((prev) => ({
            key: path,
            scope,
            data: prev.scope === scope ? prev.data : undefined,
            error,
            updatedAt: prev.updatedAt,
          }));
        }
      } finally {
        if (running.current === path) running.current = null;
        setInflight((n) => n - 1);
      }
    })();
  }, [path, tick, manual, scope]);

  const refresh = useCallback(() => setManual((n) => n + 1), []);

  const sameKey = state.key === path;
  const usable = sameKey || (scope !== null && state.scope === scope);
  return {
    data: usable ? state.data : undefined,
    error: sameKey ? state.error : null,
    loading: path !== null && !sameKey && !(usable && state.data !== undefined),
    refreshing: inflight > 0,
    updatedAt: usable ? state.updatedAt : null,
    refresh,
  };
}
