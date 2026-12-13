import { useCallback, useEffect, useRef, useState } from "react";
import { ConnectionHealth, SimState } from "../types/mesh";

export function useMeshSocket() {
  const [state, setState] = useState<SimState | null>(null);
  const [connHealth, setConnHealth] = useState<ConnectionHealth>("loading");
  const [lastReceivedAt, setLastReceivedAt] = useState<number>(0);
  const [errorText, setErrorText] = useState<string>("");
  const wsRef = useRef<WebSocket | null>(null);
  const lastAtRef = useRef<number>(0);

  const apiCall = useCallback(async <T = SimState>(url: string, opts?: RequestInit): Promise<T> => {
    try {
      const res = await fetch(url, {
        headers: { "Content-Type": "application/json" },
        ...opts,
      });
      if (!res.ok) {
        const msg = await res.text();
        const err = `${res.status} ${msg}`;
        setErrorText(err);
        setConnHealth("error");
        throw new Error(err);
      }
      setErrorText("");
      return (await res.json()) as T;
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Network error";
      setErrorText(msg);
      setConnHealth("error");
      throw err;
    }
  }, []);

  const refreshState = useCallback(async () => {
    try {
      const data = await apiCall<SimState>("/api/state");
      setState(data);
      const now = Date.now();
      lastAtRef.current = now;
      setLastReceivedAt(now);
      setConnHealth(wsRef.current?.readyState === WebSocket.OPEN ? "live" : "stale");
    } catch {
      // handled in apiCall
    }
  }, [apiCall]);

  useEffect(() => {
    refreshState();
    let closed = false;
    let timer: number | undefined;

    const connect = () => {
      if (closed) return;
      const proto = location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(`${proto}://${location.host}/ws`);
      wsRef.current = ws;

      ws.onopen = () => {
        const now = Date.now();
        lastAtRef.current = now;
        setLastReceivedAt(now);
        setConnHealth("live");
        setErrorText("");
      };
      ws.onmessage = (ev) => {
        const parsed = JSON.parse(ev.data) as SimState;
        setState(parsed);
        const now = Date.now();
        lastAtRef.current = now;
        setLastReceivedAt(now);
        setConnHealth("live");
      };
      ws.onclose = () => {
        if (!closed) {
          setConnHealth("disconnected");
          timer = window.setTimeout(connect, 2000);
        }
      };
      ws.onerror = () => {
        setConnHealth("disconnected");
      };
    };

    connect();

    const stalenessWatch = window.setInterval(() => {
      if (lastAtRef.current > 0 && Date.now() - lastAtRef.current > 5000) {
        setConnHealth((prev) => (prev === "live" ? "stale" : prev));
      }
    }, 1500);

    return () => {
      closed = true;
      if (timer) window.clearTimeout(timer);
      window.clearInterval(stalenessWatch);
      wsRef.current?.close();
    };
  }, [refreshState]);

  const applyNewState = useCallback((next: SimState) => {
    setState(next);
    const now = Date.now();
    lastAtRef.current = now;
    setLastReceivedAt(now);
  }, []);

  return {
    state,
    connHealth,
    lastReceivedAt,
    errorText,
    apiCall,
    refreshState,
    applyNewState,
  };
}
