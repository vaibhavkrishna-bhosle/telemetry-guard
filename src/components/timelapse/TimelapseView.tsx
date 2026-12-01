"use client";

import { useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import type { Scenario, Timelapse } from "@/lib/types";
import { FrameView } from "./FrameView";
import { TalkingPoints } from "./talkingPoints";

export function TimelapseView() {
  const [scenarios, setScenarios] = useState<Scenario[]>([]);
  const [key, setKey] = useState("drift");
  // Results are stored per scenario, so a late response can't replace the one on screen.
  const [loaded, setLoaded] = useState<Record<string, Timelapse>>({});
  const [failed, setFailed] = useState<{ key: string; message: string } | null>(null);
  const [listError, setListError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [pos, setPos] = useState(1);
  const [playing, setPlaying] = useState(false);
  const [fps, setFps] = useState(2);
  const pending = useRef(new Set<string>());

  const data = loaded[key];
  const total = data?.frames.length ?? 0;
  const position = Math.min(Math.max(pos, 1), Math.max(total, 1));
  const running = playing && position < total;
  const error = failed?.key === key ? failed.message : listError;

  useEffect(() => {
    let alive = true;
    api<Scenario[]>("/sim/scenarios").then(
      (list) => {
        if (!alive) return;
        setScenarios(list);
        setListError(null);
      },
      (e: Error) => alive && setListError(e.message),
    );
    return () => {
      alive = false;
    };
  }, [attempt]);

  useEffect(() => {
    if (data || pending.current.has(key)) return;
    pending.current.add(key);
    api<Timelapse>(`/sim/timelapse/${key}`)
      .then(
        (result) => {
          setLoaded((all) => ({ ...all, [key]: result }));
          setFailed((f) => (f?.key === key ? null : f));
        },
        (e: Error) => setFailed({ key, message: e.message }),
      )
      .finally(() => pending.current.delete(key));
  }, [key, data, attempt]);

  // The cleanup also runs when the page is hidden, which stops the timer.
  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => setPos((p) => Math.min(p + 1, total)), 1000 / fps);
    return () => clearInterval(id);
  }, [running, fps, total]);

  const choose = (next: string) => {
    setKey(next);
    setPos(1);
    setPlaying(false);
    setFailed(null);
  };
  const start = () => {
    if (position >= total) setPos(1);
    setPlaying(true);
  };
  const stop = () => {
    setPlaying(false);
    setPos(1);
  };
  const step = (delta: number) => {
    setPlaying(false);
    setPos(Math.min(Math.max(position + delta, 1), total));
  };
  const scrub = (value: number) => {
    // Dragging back from the end must not restart a finished playback.
    setPlaying((was) => was && position < total);
    setPos(value);
  };

  const story = data?.story ?? scenarios.find((s) => s.key === key)?.story;

  return (
    <div className="space-y-4">
      <section className="panel space-y-3">
        <div>
          <h1 className="text-xl font-semibold">Time-lapse: watch the data that drives each verdict</h1>
          <p className="hint mt-1 max-w-3xl">
            Pick a situation, press Start, and the detector slides across the stream one window at a time. The tiles show
            the measurements each check computes and the threshold they must cross; the zoomed chart shows the samples
            that produce those numbers.
          </p>
        </div>

        <div role="group" aria-label="Situation" className="flex flex-wrap gap-2">
          {scenarios.map((s) => (
            <button key={s.key} type="button" className="btn" aria-pressed={s.key === key} onClick={() => choose(s.key)}>
              {s.title}
            </button>
          ))}
        </div>

        {story && (
          <p className="rounded-lg border-l-2 border-beam bg-beam/10 px-3 py-2 text-sm">
            <strong>What is injected:</strong> {story}
          </p>
        )}

        <div className="flex flex-wrap items-center gap-2">
          <button type="button" className="btn btn-primary" onClick={start} disabled={!data || running}>
            Start
          </button>
          <button type="button" className="btn" onClick={() => setPlaying(false)} disabled={!running}>
            Pause
          </button>
          <button type="button" className="btn" onClick={stop} disabled={!data}>
            Stop
          </button>
          <button type="button" className="btn" onClick={() => step(-1)} disabled={!data || position <= 1}>
            Step back
          </button>
          <button type="button" className="btn" onClick={() => step(1)} disabled={!data || position >= total}>
            Step
          </button>
          <label className="hint ml-auto flex w-full items-center gap-2 sm:w-72">
            <span className="whitespace-nowrap">Speed: {fps} windows/sec</span>
            <input type="range" min={1} max={8} value={fps} onChange={(e) => setFps(Number(e.target.value))} />
          </label>
        </div>

        <label className="hint block">
          Scrub to window {data ? `${position} of ${total}` : ""}
          <input
            type="range"
            min={1}
            max={Math.max(total, 1)}
            value={position}
            disabled={!data}
            onChange={(e) => scrub(Number(e.target.value))}
          />
        </label>
      </section>

      {error && !data ? (
        <div role="alert" className="panel flex flex-wrap items-center justify-between gap-3" style={{ borderColor: "#ff4d6a" }}>
          <p className="text-sm">{error}</p>
          <button
            type="button"
            className="btn"
            onClick={() => {
              setFailed(null);
              setListError(null);
              setAttempt((a) => a + 1);
            }}
          >
            Try again
          </button>
        </div>
      ) : !data ? (
        <p role="status" className="panel hint py-10 text-center">
          Running the detector across the scenario. The first load can take about 10 seconds.
        </p>
      ) : (
        <FrameView data={data} index={position - 1} playing={running} />
      )}

      <TalkingPoints scenario={key} />
    </div>
  );
}
