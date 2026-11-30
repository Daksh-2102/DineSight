import { useState, useEffect, useRef, useCallback } from 'react';

/**
 * Custom polling hook:
 * - Automatically calls fetchFn at intervalMs
 * - Prevents overlapping requests (concurrency lock)
 * - Safely stops when component unmounts
 * - Returns data, loading, error, and lastUpdated
 */
export function usePolling(fetchFn, intervalMs = 3000, enabled = true) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [lastUpdated, setLastUpdated] = useState(null);

  const inFlightRef = useRef(false);
  const isMountedRef = useRef(true);

  const execute = useCallback(async (isInitial = false) => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    if (isInitial) setLoading(true);

    try {
      const res = await fetchFn();
      if (isMountedRef.current) {
        setData(res);
        setError(null);
        setLastUpdated(new Date());
      }
    } catch (err) {
      if (isMountedRef.current) {
        setError(err);
      }
    } finally {
      if (isMountedRef.current) {
        setLoading(false);
      }
      inFlightRef.current = false;
    }
  }, [fetchFn]);

  useEffect(() => {
    isMountedRef.current = true;
    if (!enabled) return;

    execute(true);

    const timer = setInterval(() => {
      execute(false);
    }, intervalMs);

    return () => {
      isMountedRef.current = false;
      clearInterval(timer);
    };
  }, [execute, intervalMs, enabled]);

  return { data, loading, error, lastUpdated, refetch: () => execute(false) };
}
