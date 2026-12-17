import { useId, useMemo, useRef, type ReactNode } from "react";
import { contours } from "d3-contour";
import { seq, fmt, type Point } from "../algorithms/data";
import { forward, type Net } from "../algorithms/network";
export const colors = [
  "var(--blue)",
  "var(--orange)",
  "var(--green)",
  "var(--accent)",
  "#e85599",
  "#099bad",
  "#8e6d48",
  "#84942c",
];
export const color = (i: number) =>
  i < 0 ? "var(--muted)" : colors[i % colors.length];
export function Curve({
  values,
  other,
  h = 96,
  mini = false,
  x0 = 0,
  dx = 1,
  top,
}: {
  values: number[];
  other?: number[];
  h?: number;
  mini?: boolean;
  x0?: number;
  dx?: number;
  top?: number;
}) {
  const max = top ?? Math.max(...values, ...(other ?? []), 1e-8),
    w = mini ? 164 : 300;
  const x = (i: number) => 3 + (i * (w - 6)) / Math.max(values.length - 1, 1),
    y = (v: number) => h - 5 - ((h - 11) * v) / max;
  const points = (a: number[]) =>
    a.map((v, i) => [x(i), y(v)].join(",")).join(" ");
  return (
    <svg
      viewBox={mini ? "0 0 " + w + " " + h : "-48 -4 365 " + (h + 24)}
      className="curve graph"
      role="img"
      aria-label="Values over steps"
    >
      {seq(4, (i) => (
        <path
          key={i}
          d={"M2 " + (5 + (i * (h - 10)) / 3) + "h" + (w - 4)}
          stroke="var(--border)"
          strokeDasharray="3 3"
        />
      ))}
      {!mini && (
        <>
          <text x="-3" y="10" textAnchor="end">
            {max > 999 || max < 0.001 ? max.toExponential(1) : fmt(max)}
          </text>
          <text x="-3" y={h - 3} textAnchor="end">
            0
          </text>
          <text x="3" y={h + 11} textAnchor="middle">
            {x0}
          </text>
          {values.length > 1 && (
            <text x={w - 3} y={h + 11} textAnchor="middle">
              {fmt(x0 + (values.length - 1) * dx, 2)}
            </text>
          )}
        </>
      )}
      {values.length > 1 && (
        <polygon
          points={"3," + h + " " + points(values) + " " + (w - 3) + "," + h}
          fill="var(--accent)"
          opacity=".09"
        />
      )}
      {[values, other].map(
        (a, i) =>
          a && (
            <g key={i}>
              <polyline
                points={points(a)}
                fill="none"
                stroke={i ? "var(--orange)" : "var(--accent)"}
                strokeWidth="2.2"
                strokeLinejoin="round"
              />
              {a.map((v, j) => (
                <circle
                  key={j}
                  cx={x(j)}
                  cy={y(v)}
                  r={j === a.length - 1 ? 2.7 : 1.7}
                  fill={i ? "var(--orange)" : "var(--accent)"}
                  opacity={j === a.length - 1 ? 1 : 0}
                >
                  <title>
                    {fmt(x0 + j * dx)} · {fmt(v, 5)}
                  </title>
                </circle>
              ))}
            </g>
          ),
      )}
    </svg>
  );
}
export function Architecture({
  w,
  p,
  fn,
  select,
  phase = -1,
}: {
  w: Net;
  p: Point;
  fn: string;
  select?: (l: number, j: number) => void;
  phase?: number;
}) {
  let { a } = forward(w, p, fn),
    wid = Math.max(180, 60 * w.length),
    h = Math.max(144, 22 * Math.max(...a.map((l) => l.length)));
  const x = (l: number) => 10 + (l * (wid - 20)) / w.length,
    y = (l: number, j: number) =>
      h / 2 +
      Math.min(26, (h - 20) / (a[l].length - 1)) * (j - (a[l].length - 1) / 2);
  return (
    <svg
      viewBox={"0 0 " + wid + " " + h}
      className="net"
      aria-label="Weighted neural network"
    >
      {w.map((layer, l) =>
        layer.map((v, j) =>
          v.slice(0, -1).map((s, i) => (
            <line
              key={i}
              x1={x(l)}
              y1={y(l, i)}
              x2={x(l + 1)}
              y2={y(l + 1, j)}
              stroke={
                phase === l
                  ? "var(--orange)"
                  : s < 0
                    ? "var(--blue)"
                    : "var(--accent)"
              }
              strokeOpacity={Math.min(0.78, 0.22 + Math.abs(s) * 0.26)}
              strokeWidth={Math.min(2, 0.65 + Math.abs(s) * 0.5)}
            >
              <title>Weight {fmt(s)}</title>
            </line>
          )),
        ),
      )}
      {a.map((v, l) =>
        v.map((s, i) => (
          <circle
            key={i}
            onClick={() => l && select?.(l - 1, i)}
            className={l && select ? "clickable" : ""}
            cx={x(l)}
            cy={y(l, i)}
            r="7.2"
            fill={
              l === 0
                ? "var(--blue)"
                : l === w.length
                  ? "var(--green)"
                  : "var(--accent)"
            }
            stroke="var(--surface)"
            strokeWidth="1.2"
          >
            <title>
              {l ? "Activation" : "Input"} {fmt(s)}
            </title>
          </circle>
        )),
      )}
    </svg>
  );
}
export type Scale = {
  x: (x: number) => number;
  y: (y: number) => number;
  r: number;
};
type Props = {
  data: Point[];
  predict?: (p: Point) => number;
  threshold?: number;
  margin?: (p: Point) => number;
  labels?: number[];
  highlight?: number[];
  render?: (s: Scale) => ReactNode;
  onPoint?: (p: Point, i: number) => void;
  drag?: boolean;
  limit?: number;
  hero?: boolean;
  axes?: string[];
  coarse?: boolean;
};
export function Scatter({
  data,
  predict,
  threshold = 0.5,
  margin,
  labels,
  highlight,
  render,
  onPoint,
  drag,
  limit = 1.2,
  hero,
  axes = ["x₁", "x₂"],
  coarse,
}: Props) {
  let id = useId(),
    held = useRef(-1),
    w = 360,
    h = hero ? 310 : 320,
    r = w / (2 * limit),
    x = (v: number) => w / 2 + v * r,
    y = (v: number) => h / 2 - v * r;
  const area = useMemo(() => {
    if (!predict) return null;
    let nx = coarse ? 36 : 84,
      ny = Math.round((nx * h) / w);
    let vals = seq(nx * ny, (i) => {
      const p = {
        x: (((i % nx) + 0.5) / nx - 0.5) * 2 * limit,
        y: ((0.5 - (Math.floor(i / nx) + 0.5) / ny) * 2 * limit * h) / w,
        z: 0,
        c: 0,
      };
      return margin ? margin(p) : predict(p);
    });
    let operating =
      threshold === 0
        ? -1e9
        : threshold === 1
          ? 1e9
          : Math.log(threshold / (1 - threshold));
    let levels = margin
      ? Array.from(new Set([-1, operating, 1])).sort((a, b) => a - b)
      : [threshold];
    let shapes = contours().size([nx, ny]).thresholds(levels)(vals);
    return (
      <>
        <rect width={w} height={h} fill="var(--blue)" opacity=".105" />
        {shapes.map((s, i) => {
          let main = margin ? s.value === operating : true;
          let d = s.coordinates
            .flat()
            .map(
              (poly) =>
                "M" +
                poly
                  .map(([u, v]) => (u * w) / nx + "," + (v * h) / ny)
                  .join("L") +
                "Z",
            )
            .join("");
          return (
            <g key={i}>
              {main && (
                <>
                  <path d={d} fill="var(--surface)" fillRule="evenodd" />
                  <path
                    d={d}
                    fill="var(--orange)"
                    opacity=".135"
                    fillRule="evenodd"
                  />
                </>
              )}
              <path
                clipPath={"url(#line" + id + ")"}
                d={d}
                fill="none"
                stroke={main ? "var(--accent)" : "var(--muted)"}
                strokeDasharray={main ? "6 5" : "3 5"}
                strokeWidth={main ? 2.4 : 1.4}
              />
            </g>
          );
        })}
      </>
    );
  }, [predict, threshold, margin, limit, h, coarse]);
  function point(e: React.PointerEvent<SVGSVGElement>) {
    let m = e.currentTarget.getScreenCTM()!.inverse(),
      v = new DOMPoint(e.clientX, e.clientY).matrixTransform(m);
    return {
      x: (Math.min(w, Math.max(0, v.x)) - w / 2) / r,
      y: (h / 2 - Math.min(h, Math.max(0, v.y))) / r,
      z: 0,
      c: 0,
    };
  }
  return (
    <svg
      className={"scatter " + (onPoint ? "edit" : "")}
      viewBox={hero ? "0 0 360 310" : "-38 -8 410 363"}
      onPointerDown={(e) => {
        if (!onPoint) return;
        let p = point(e),
          i = data.findIndex((a) => Math.hypot(a.x - p.x, a.y - p.y) * r < 9);
        if (drag && i >= 0) {
          held.current = i;
          e.currentTarget.setPointerCapture(e.pointerId);
        }
        onPoint(p, i);
      }}
      onPointerMove={(e) => {
        if (drag && held.current >= 0 && e.buttons)
          onPoint?.(point(e), held.current);
      }}
      onLostPointerCapture={() => (held.current = -1)}
      onPointerUp={() => (held.current = -1)}
    >
      <defs>
        <clipPath id={"line" + id}>
          <rect x={2} y={2} width={w - 4} height={h - 4} />
        </clipPath>
        <clipPath id={id}>
          <rect width={w} height={h} rx="8" />
        </clipPath>
      </defs>
      <g clipPath={"url(#" + id + ")"}>
        <rect width={w} height={h} fill="var(--sub)" />
        {area}
        {seq(13, (i) => (
          <path
            key={i}
            d={
              "M" +
              i * 30 +
              " 0V" +
              h +
              " M0 " +
              (h / 2 + (i - 6) * 30) +
              "H360"
            }
            stroke="var(--grid)"
            strokeOpacity={i === 6 ? 0.75 : 0.4}
            strokeDasharray={i === 6 ? "4 3" : undefined}
          />
        ))}
        {render?.({ x, y, r })}
        {data.map((p, i) => (
          <circle
            key={i}
            cx={x(p.x)}
            cy={y(p.y)}
            r={highlight?.includes(i) ? 6.3 : hero ? 5.15 : 4.4}
            fill={color(labels?.[i] ?? p.c)}
            stroke={highlight?.includes(i) ? "var(--text)" : "var(--surface)"}
            strokeWidth={highlight?.includes(i) ? 2 : 1.15}
          >
            <title>
              #{i} ({fmt(p.x)}, {fmt(p.y)}) · {labels?.[i] ?? p.c}
            </title>
          </circle>
        ))}
      </g>
      {!hero && (
        <>
          {[-1, 0, 1].map((i) => (
            <g key={i}>
              <text x={x(0.8 * limit * i)} y={h + 15} textAnchor="middle">
                {fmt(0.8 * limit * i, 2)}
              </text>
              <text y={y(0.75 * limit * i) + 4} x="-4" textAnchor="end">
                {fmt(0.75 * limit * i, 2)}
              </text>
            </g>
          ))}
          <text x={w / 2} y={h + 32}>
            {axes[0]}
          </text>
          <text x="-32" y="8">
            {axes[1]}
          </text>
        </>
      )}
    </svg>
  );
}
