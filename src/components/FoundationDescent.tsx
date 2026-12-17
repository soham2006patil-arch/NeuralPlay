import { useMemo, useState } from "react";
import { fmt, seq } from "../algorithms/data";
import {
  objective,
  slope,
  optimize,
  optimizers,
} from "../algorithms/FoundationDescent";
import { Controls, Panel, Range, Select, Stats, usePlayback } from "./common";
import { Surface } from "./Model";
const surfaces = ["Convex bowl", "Two valleys"];
const views = ["2D curve", "3D surface"];
function LossGraph({ wells, points }: { wells: boolean; points: number[] }) {
  const fx = (x: number) => objective(wells, x),
    last = points.at(-1)!;
  const max = Math.max(fx(-1.25), fx(1.25));
  const x = (n: number) => 180 + 119 * n,
    y = (v: number) => 196 - (v * 170) / max;
  const at = (n: number) => [x(n), y(fx(n))].join(",");
  return (
    <svg
      className="graph"
      viewBox="0 0 360 230"
      aria-label="Loss curve and descent path"
    >
      {seq(5, (i) => (
        <path
          key={i}
          stroke="var(--border)"
          d={
            "M" + x((i - 2) * 0.5) + " 12V196 M30 " + y((max * i) / 4) + "H330"
          }
        />
      ))}
      <path d="M30 15V196H330" stroke="var(--grid)" fill="none" />
      <text x="8" y="12">
        Loss
      </text>
      <text x="336" y="200">
        x
      </text>
      {[-1, 0, 1].map((n) => (
        <text key={n} x={x(n)} y={213} textAnchor="middle">
          {n}
        </text>
      ))}
      <text x="4" y={y(max)}>
        {fmt(max, 1)}
      </text>
      <polyline
        points={seq(201, (i) => at(-1.25 + i / 80)).join(" ")}
        fill="none"
        stroke="var(--accent)"
        strokeWidth="2.4"
      />
      <polyline
        points={points.map(at).join(" ")}
        fill="none"
        stroke="var(--orange)"
        strokeWidth="1.8"
        strokeDasharray="4 3"
      />
      {points.map((v, i) => (
        <circle key={i} r={3} cx={x(v)} cy={y(fx(v))} fill="var(--orange)" />
      ))}
      <line
        x1={x(last - 0.11)}
        x2={x(last + 0.11)}
        y1={y(fx(last) - 0.11 * slope(wells, last))}
        y2={y(fx(last) + 0.11 * slope(wells, last))}
        stroke="var(--blue)"
        strokeWidth={2}
      />
      <circle
        r={5}
        cx={x(last)}
        cy={y(fx(last))}
        fill="var(--red)"
        stroke="var(--surface)"
      />
    </svg>
  );
}
export function Descent({ topic }: { topic: number }) {
  const [view, change] = useState(views[0]),
    [surface, shape] = useState(surfaces[topic === 6 ? 1 : 0]);
  const [method, choose] = useState(optimizers[[0, 1, 2, 0, 3, 4, 0][topic]]);
  const [start, set] = useState(0.8),
    [z, adjust] = useState(0.6),
    [rate, pace] = useState(method === "Adam" ? 0.05 : 0.2);
  const wells = surface === surfaces[1],
    three = view === views[1];
  const frames = useMemo(
    () => optimize(wells, method, start, three ? z : 0, rate),
    [wells, method, start, three, z, rate],
  );
  const p = usePlayback(frames.length - 1, frames),
    f = frames[p.i],
    trail = frames.slice(0, p.i + 1);
  const vector = (v: number[]) =>
    three ? "(" + v.map((q) => fmt(q, 4)).join(", ") + ")" : fmt(v[0], 4);
  return (
    <Panel
      title="Descent laboratory"
      reset={() => {
        set(0.8);
        adjust(0.6);
        pace(topic === 5 ? 0.05 : 0.2);
        choose(optimizers[[0, 1, 2, 0, 3, 4, 0][topic]]);
        shape(surfaces[topic === 6 ? 1 : 0]);
        change(views[0]);
        p.seek(0);
      }}
    >
      <div className="fields">
        <Select name="Plot" v={view} set={change} options={views} />
        <Select name="Loss" v={surface} set={shape} options={surfaces} />
        <Select
          name="Update rule"
          v={method}
          set={choose}
          options={optimizers}
        />
        <Range
          name="Learning rate"
          v={rate}
          set={pace}
          min={0.01}
          max={1.4}
          step={0.01}
        />
        <Range
          name="Start x"
          v={start}
          set={set}
          min={-1}
          max={1}
          step={0.05}
        />
        {three && (
          <Range
            name="Start z"
            v={z}
            set={adjust}
            min={-1}
            max={1}
            step={0.05}
          />
        )}
      </div>
      <div className="pair">
        <div>
          {three ? (
            <Surface
              fn={(x, z) => objective(wells, x, z)}
              trail={trail.map((f) => [f.x, f.z])}
            />
          ) : (
            <LossGraph wells={wells} points={trail.map((f) => f.x)} />
          )}
          <small>
            Purple loss · orange path · red current point
            {!three && " · blue tangent"}
          </small>
          <Controls p={p} />
        </div>
        <div>
          <h3>Parameter update</h3>
          <p>
            L = {wells ? "(x² − 0.36)² + 0.06x + 0.05" : "x²"}
            {three ? " + z²/2" : ""}. The x slope is{" "}
            {wells ? "4x(x² − 0.36) + 0.06" : "2x"}
            {three ? " and the z slope is z" : ""}.
          </p>
          <Stats
            items={{
              "Current point": vector([f.x, f.z]),
              "Current loss": fmt(f.loss, 5),
              "Gradient used": vector(f.g),
              "Direction term": vector(f.direction),
              "Next point": vector([f.nx, f.nz]),
              "Next loss": fmt(f.nextLoss, 5),
            }}
          />
          <code>
            {vector([f.x, f.z])} − {rate} × {vector(f.direction)} ≈{" "}
            {vector([f.nx, f.nz])}
          </code>
          {f.sample.length > 0 && (
            <p>
              Draw {f.sample.length} offset{f.sample.length > 1 ? "s" : ""} with
              replacement from ±0.1 and ±0.3. Each sample adds offset × x to L,
              so the mean objective stays unchanged. Add the mean of [
              {f.sample.join(", ")}] to the x slope.
            </p>
          )}
          {method === "Momentum" && (
            <p>
              Add 0.9 times previous velocity to the gradient. The initial
              velocity is zero.
            </p>
          )}
          {method === "Adam" && (
            <p>
              Use decay rates 0.9 and 0.999 for the first and second moments.
              Divide the corrected mean by the root of the corrected second
              moment plus 10⁻⁸.
            </p>
          )}
          {f.outside ? (
            <p role="status">
              Replay stopped before the next step would leave ±1.25. Check for
              divergence by lowering the rate.
            </p>
          ) : (
            <p>
              {f.nextLoss > f.loss
                ? "This update increases the full loss."
                : f.nextLoss === f.loss
                  ? "The full loss is unchanged."
                  : "This update reduces the full loss."}{" "}
              {wells
                ? "Try opposite starting points to find different valleys."
                : "With plain gradient descent try rates 0.02, 0.6 and 1.1 for slow progress, overshooting and divergence."}
            </p>
          )}
        </div>
      </div>
    </Panel>
  );
}
