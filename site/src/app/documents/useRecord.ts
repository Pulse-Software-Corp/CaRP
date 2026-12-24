import { useEffect, useState } from "react";

export function useRecord<T>(url: string | null) {
  const [result, setResult] = useState<{ url: string; data: T | null }>();
  useEffect(() => {
    if (!url) return;
    const controller = new AbortController();
    fetch(url, { signal: controller.signal })
      .then((response) => (response.ok ? response.json() : null))
      .then((data) => {
        if (!controller.signal.aborted) setResult({ url, data });
      })
      .catch(() => {
        if (!controller.signal.aborted) setResult({ url, data: null });
      });
    return () => controller.abort();
  }, [url]);
  return result?.url === url ? result.data : undefined;
}
