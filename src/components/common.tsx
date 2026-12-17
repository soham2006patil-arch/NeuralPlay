import { useState, useEffect, useRef, type ReactNode } from "react";
import {
  Play,
  Pause,
  RotateCcw,
  SkipBack,
  SkipForward,
  Expand,
  Shrink,
} from "lucide-react";
import { fmt } from "../algorithms/data";
export function Range({
  name,
  v,
  set,
  min,
  max,
  step = 1,
}: {
  name: string;
  v: number;
  set: (n: number) => void;
  min: number;
  max: number;
  step?: number;
}) {
  return (
    <label className="field">
      {name}
      <output>{fmt(v, 5)}</output>
      <input
        aria-label={name}
        type="range"
        min={min}
        max={max}
        step={step}
        value={v}
        onChange={(e) => set(+e.target.value)}
      />
    </label>
  );
}
export function Select({
  name,
  v,
  set,
  options,
}: {
  name: string;
  v: string;
  set: (v: string) => void;
  options: string[];
}) {
  return (
    <label className="field">
      {name}
      <select value={v} onChange={(e) => set(e.target.value)}>
        {options.map((x) => (
          <option key={x}>{x}</option>
        ))}
      </select>
    </label>
  );
}
export function usePlayback(
  last: number,
  key: unknown,
  initial = 0,
  delay?: number,
  keepPosition = false,
) {
  const [i, go] = useState(initial),
    [playing, play] = useState(false),
    [speed, change] = useState(1);
  const previousEnd = useRef(last);
  useEffect(() => {
    const oldEnd = previousEnd.current;
    previousEnd.current = last;
    go((current) =>
      keepPosition
        ? oldEnd > 0 && current === oldEnd
          ? last
          : Math.min(current, last)
        : initial,
    );
    play(false);
  }, [key, initial, last, keepPosition]);
  useEffect(() => {
    if (!playing) return;
    if (i >= last) {
      play(false);
      return;
    }
    let t = setTimeout(
      () => go(i + 1),
      Math.max(24, (delay ?? Math.min(820, 8500 / last)) / speed),
    );
    return () => clearTimeout(t);
  }, [playing, i, last, speed, delay]);
  const seek = (n: number) => {
    play(false);
    go(Math.max(0, Math.min(last, n)));
  };
  const toggle = () => {
    if (i >= last) go(0);
    play(!playing);
  };
  return { i: Math.min(i, last), last, playing, speed, change, seek, toggle };
}
export type Playback = ReturnType<typeof usePlayback>;
export function Controls({ p, unit = "Step" }: { p: Playback; unit?: string }) {
  return (
    <div className="controls">
      <button className="primary" onClick={p.toggle} disabled={!p.last}>
        {p.playing ? <Pause /> : <Play fill="currentColor" />}
        {p.playing ? "Pause" : "Play"}
      </button>
      <button
        title="Previous step"
        onClick={() => p.seek(p.i - 1)}
        disabled={!p.i}
      >
        <SkipBack />
      </button>
      <button
        title="Next step"
        onClick={() => p.seek(p.i + 1)}
        disabled={p.i === p.last}
      >
        <SkipForward />
      </button>
      <button title="Restart" onClick={() => p.seek(0)}>
        <RotateCcw />
      </button>
      <input
        aria-label="Timeline"
        type="range"
        min={0}
        max={p.last}
        value={p.i}
        onChange={(e) => p.seek(+e.target.value)}
      />
      <code>
        {unit} {p.i}/{p.last}
      </code>
      <select
        aria-label="Speed"
        value={p.speed}
        onChange={(e) => p.change(+e.target.value)}
      >
        {[0.25, 0.5, 1, 2, 4].map((x) => (
          <option value={x} key={x}>
            {x}×
          </option>
        ))}
      </select>
    </div>
  );
}
export function Panel({
  title,
  children,
  reset,
}: {
  title: string;
  children: ReactNode;
  reset?: () => void;
}) {
  let [full, set] = useState(false);
  useEffect(() => {
    function escape(e: KeyboardEvent) {
      if (e.key === "Escape") set(false);
    }
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, []);
  return (
    <section className={"panel " + (full ? "full" : "")}>
      <div className="bar">
        <h3>{title}</h3>
        {reset && <button onClick={reset}>Reset example</button>}
        <button
          title={full ? "Exit full screen" : "Full screen"}
          onClick={() => set(!full)}
        >
          {full ? <Shrink /> : <Expand />}
        </button>
      </div>
      {children}
    </section>
  );
}
export function Stats({ items }: { items: Record<string, number | string> }) {
  return (
    <div className="stats">
      {Object.entries(items).map(([k, v]) => (
        <div key={k}>
          <small>{k}</small>
          <code>{typeof v === "number" ? fmt(v) : v}</code>
        </div>
      ))}
    </div>
  );
}
export function download(name: string, text: string) {
  let link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 500);
}
