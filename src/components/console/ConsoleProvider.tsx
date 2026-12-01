"use client";

import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import type { Choice, Health, Meta, SimResponse } from "@/lib/types";

export const SESSION = "web-console";

export interface LogEntry {
  n: number;
  time: string;
  response: SimResponse;
  revealed: boolean;
}

interface ConsoleState {
  online: boolean | null;
  meta: Meta | null;
  history: number | null;
  channel: string;
  setChannel: (c: string) => void;
  log: LogEntry[];
  last: LogEntry | null;
  busy: boolean;
  error: string | null;
  send: (choice: Choice) => void;
  reveal: () => void;
  clearLog: () => void;
  clearHistory: () => void;
}

const Context = createContext<ConsoleState | null>(null);

export function useConsole() {
  const value = useContext(Context);
  if (!value) throw new Error("useConsole needs ConsoleProvider");
  return value;
}

/** Console state lives above the pages, so the request log survives navigation. */
export function ConsoleProvider({ children }: { children: React.ReactNode }) {
  const [online, setOnline] = useState<boolean | null>(null);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [history, setHistory] = useState<number | null>(null);
  const [channel, setChannel] = useState("auto");
  const [log, setLog] = useState<LogEntry[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const count = useRef(0);
  const inFlight = useRef(false);

  useEffect(() => {
    let alive = true;
    const check = async () => {
      try {
        const health = await api<Health>("/health");
        const info = health.model_loaded ? await api<Meta>(`/meta?session_id=${SESSION}`) : null;
        if (!alive) return;
        setOnline(health.model_loaded);
        setMeta(info);
        setHistory(info?.history_size ?? null);
      } catch {
        if (alive) setOnline(false);
      }
    };
    check();
    const id = setInterval(check, 8000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, []);

  const send = useCallback(
    async (choice: Choice) => {
      if (inFlight.current) return;
      inFlight.current = true;
      setBusy(true);
      setError(null);
      try {
        const response = await api<SimResponse>("/sim/request", { choice, channels: channel, session_id: SESSION });
        const entry: LogEntry = {
          n: ++count.current,
          // UTC, to match the clock in the top bar.
          time: new Date().toISOString().slice(11, 19),
          response,
          revealed: !response.hidden,
        };
        // Sending again gives up on guessing earlier mystery windows, so show them.
        setLog((entries) => [entry, ...entries.map((e) => ({ ...e, revealed: true }))].slice(0, 100));
        setHistory(response.history.samples);
        setOnline(true);
      } catch (e) {
        setError((e as Error).message);
      } finally {
        inFlight.current = false;
        setBusy(false);
      }
    },
    [channel],
  );

  const reveal = useCallback(
    () => setLog((entries) => entries.map((e, i) => (i === 0 ? { ...e, revealed: true } : e))),
    [],
  );

  const clearHistory = useCallback(async () => {
    try {
      await api(`/sim/reset/${SESSION}`, {});
      setHistory(0);
      setError(null);
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);

  return (
    <Context.Provider
      value={{
        online,
        meta,
        history,
        channel,
        setChannel,
        log,
        last: log[0] ?? null,
        busy,
        error,
        send,
        reveal,
        clearLog: () => setLog([]),
        clearHistory,
      }}
    >
      {children}
    </Context.Provider>
  );
}
