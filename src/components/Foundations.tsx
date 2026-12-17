import { useState } from "react";
import { useSearchParams } from "react-router-dom";
import katex from "katex";
import "katex/dist/katex.min.css";
import { fmt, seq } from "../algorithms/data";
import {
  exercises,
  snippetPair,
  type Exercise,
} from "../content/FoundationExercises";
import { foundationTopics } from "../content/FoundationTopics";
import { Panel, Range, Select, Stats } from "./common";
import { Code } from "./Python";
import { Descent } from "./FoundationDescent";

const labels: Record<string, string[][]> = {
  algebra: [
    ["Input", "Scaled"],
    ["Horizontal", "Vector"],
    ["Start", "Sum"],
    ["Start", "Difference"],
    ["Inputs", "Products"],
    ["Column 1", "Column 2"],
    ["Row 1", "New row 1"],
    ["Row 1", "New row 1"],
    ["Input", "Sheared"],
    ["Input", "Image"],
    ["Row 2", "Reduced"],
  ],
  statistics: [
    ["Data", "Mean"],
    ["Input", "Sorted"],
    [],
    ["Data", "Squared deviations"],
    ["V", "Products"],
    ["U", "V"],
  ],
  prepare: [
    ["Hours", "Mark"],
    ["Quantity", "Price × count"],
    ["Readings", "Missing flag"],
    ["Raw", "Filled"],
    ["Raw", "Filled"],
    ["Raw", "Filled"],
    ["ID", "Kept"],
    ["Value", "Flag"],
  ],
  scale: [
    ["Raw", "Standardized"],
    ["Raw", "Scaled"],
    ["Code", "Indicator"],
    ["Code", "Rank"],
    ["Length", "Area"],
  ],
  split: [
    ["Row", "Test flag"],
    ["Raw", "Processed"],
    ["Actual", "Predicted"],
    ["Clean", "Leaked"],
    ["Count", "Weighted"],
  ],
};
type Series = (number | null)[];
function Bars({ a, b, names }: { a: Series; b: Series; names: string[] }) {
  const vs = [...a, ...b].map((v) => v ?? 0),
    min = Math.min(0, ...vs),
    max = Math.max(0, ...vs);
  const scale = (v: number) => 140 - (115 * (v - min)) / (max - min || 1);
  const width = 316 / a.length;
  return (
    <>
      <svg className="graph" viewBox="0 0 350 177">
        <path stroke="var(--grid)" d={"M17 " + scale(0) + "H333"} />
        {[a, b].map((v, j) =>
          v.map((number, i) => {
            const x = 17 + width * (i + 0.25 + j / 2),
              y = scale(number ?? 0);
            return (
              <g key={i}>
                {number !== null && (
                  <rect
                    x={x - width * 0.19}
                    y={Math.min(y, scale(0))}
                    width={width * 0.38}
                    height={Math.abs(y - scale(0))}
                    fill={j ? "var(--accent)" : "var(--blue)"}
                    rx="2"
                  >
                    <title>
                      {names[j]} · {fmt(number, 5)}
                    </title>
                  </rect>
                )}
                {(a.length < 7 || number === null) && (
                  <text
                    x={x}
                    y={y + ((number ?? 0) >= 0 ? -5 : 12)}
                    textAnchor="middle"
                  >
                    {number === null ? "×" : fmt(number, 1)}
                  </text>
                )}
              </g>
            );
          }),
        )}
        {a.map((_, i) => (
          <text key={i} x={17 + width * (i + 0.5)} y={173} textAnchor="middle">
            {i + 1}
          </text>
        ))}
      </svg>
      <small>
        By position · blue {names[0]} · purple {names[1]}
        {vs.length !== [...a, ...b].filter((v) => v !== null).length
          ? " · × absent"
          : ""}
      </small>
    </>
  );
}
function VectorPlot({
  a,
  b,
  names,
  item,
}: {
  a: Series;
  b: Series;
  names: string[];
  item: Exercise;
}) {
  // The vector examples depend affinely on the slider. The endpoint extrema
  // give a fixed scale so changes in length stay visible as the slider moves.
  const limit = Math.max(
    1,
    ...item.slider.slice(2, 4).flatMap((input) => {
      const [, , source, target] = item.calc(+input);
      return [...source!, ...target!].map((v) => Math.abs(v ?? 0));
    }),
  );
  const s = 100 / limit;
  return (
    <>
      <svg className="graph" viewBox="0 0 330 230">
        {seq(9, (i) => (
          <path
            key={i}
            d={"M" + (65 + i * 25) + " 15V215 M65 " + (15 + i * 25) + "H265"}
            stroke={i === 4 ? "var(--grid)" : "var(--border)"}
          />
        ))}
        <text x="270" y="120">
          x
        </text>
        <text x="162" y="11">
          y
        </text>
        {[-1, 1].map((t) => (
          <text key={t} x={165 + 100 * t} y={130} textAnchor="middle">
            {limit * t}
          </text>
        ))}
        {[-1, 1].map((t) => (
          <text key={t} x="156" y={119 - 100 * t} textAnchor="end">
            {limit * t}
          </text>
        ))}
        {[a, b].map(([u, v], j) => {
          const x = (u ?? 0) * s,
            y = -(v ?? 0) * s,
            angle = (Math.atan2(y, x) * 180) / Math.PI;
          return (
            <g
              key={j}
              transform="translate(165 115)"
              style={{ color: j ? "var(--accent)" : "var(--blue)" }}
            >
              <line
                x2={x}
                y2={y}
                stroke="currentColor"
                strokeWidth={j ? 2 : 4}
                strokeDasharray={j ? undefined : "5 4"}
              />
              {x || y ? (
                <path
                  d="M0 0 L-9 4 L-9 -4Z"
                  transform={
                    "translate(" + x + " " + y + ") rotate(" + angle + ")"
                  }
                  fill="currentColor"
                />
              ) : (
                <circle r="4" fill="currentColor" />
              )}
            </g>
          );
        })}
      </svg>
      <small>
        Blue {names[0]} ({a.map((v) => fmt(v ?? 0)).join(", ")}) · purple{" "}
        {names[1]} ({b.map((v) => fmt(v ?? 0)).join(", ")})
      </small>
    </>
  );
}
function FunctionPlot({ item, value }: { item: Exercise; value: number }) {
  const [label, , lo, hi, step] = item.slider;
  const samples = seq(
    1 + Math.round((hi - lo) / step),
    (i) => +fmt(lo + i * step, 8),
  );
  const values = samples.map((v) => item.calc(v)[0]);
  const low = Math.min(0, ...values),
    high = Math.max(0, ...values);
  const sx = (u: number) => 47 + ((u - lo) * 278) / (hi - lo),
    sy = (v: number) => 164 - (141 * (v - low)) / (high - low || 1);
  const x = sx(value),
    y = sy(item.calc(value)[0]);
  return (
    <>
      <svg className="graph" viewBox="0 0 350 196">
        {seq(5, (i) => {
          let v = low + ((high - low) * i) / 4,
            h = sy(v);
          return (
            <g key={i}>
              <path d={"M47 " + h + "H325"} stroke="var(--border)" />
              <text textAnchor="end" x={42} y={h + 4}>
                {fmt(v, 2)}
              </text>
            </g>
          );
        })}
        <path
          d={"M47 23V164 M47 " + sy(0) + "H325"}
          stroke="var(--grid)"
          fill="none"
        />
        {samples.length > 24 ? (
          <polyline
            points={samples
              .map((v, i) => sx(v) + "," + sy(values[i]))
              .join(" ")}
            fill="none"
            stroke="var(--accent)"
            strokeWidth={2.4}
          />
        ) : (
          samples.map((v, i) => (
            <g key={i}>
              <line
                x1={sx(v)}
                x2={sx(v)}
                y1={sy(0)}
                y2={sy(values[i])}
                stroke="var(--accent)"
                strokeWidth="3"
              />
              <circle cx={sx(v)} cy={sy(values[i])} r="3" fill="var(--accent)">
                <title>
                  {v} → {fmt(values[i], 5)}
                </title>
              </circle>
            </g>
          ))
        )}
        <path
          d={"M" + x + " " + y + "V164"}
          stroke="var(--orange)"
          strokeDasharray="4 3"
        />
        <circle
          cx={x}
          cy={y}
          r={5}
          fill="var(--orange)"
          stroke="var(--surface)"
        />
        <text x="46" y="182" textAnchor="middle">
          {lo}
        </text>
        <text x="325" y="182" textAnchor="middle">
          {hi}
        </text>
        <text x="184" y="182" textAnchor="middle">
          {label}
        </text>
      </svg>
      <small>Vertical axis · {item.output} · orange shows your input</small>
    </>
  );
}
function Experiment({ id, topic }: { id: string; topic: number }) {
  const item = exercises[id][topic];
  const [name, start, min, max, step] = item.slider;
  const [x, set] = useState(start);
  const [result, equation, a, b] = item.calc(x);
  const names =
    labels[id]?.[topic] ??
    (id === "probability" ? ["Mass", "Cumulative"] : ["Point", "Gradient"]);
  const vectors =
    (id === "algebra" && [0, 1, 2, 3, 8, 9].includes(topic)) ||
    id === "calculus";
  const [scratch, library] = snippetPair(item, x);
  const drawRows =
    a && b && (["prepare", "scale", "split"].includes(id) || vectors);
  return (
    <Panel title={foundationTopics[id][topic]} reset={() => set(start)}>
      <p>{item.meaning}</p>
      <div className="pair items-center">
        <div>
          {drawRows ? (
            vectors ? (
              <VectorPlot item={item} a={a} b={b} names={names} />
            ) : (
              <Bars a={a} b={b} names={names} />
            )
          ) : (
            <FunctionPlot value={x} item={item} />
          )}
          <div className="mt-4">
            <Range
              name={name}
              min={min}
              max={max}
              step={step}
              v={x}
              set={set}
            />
          </div>
        </div>
        <div>
          <div className="overflow-x-auto">
            <div
              style={{ width: "max-content", minWidth: "100%" }}
              dangerouslySetInnerHTML={{
                __html: katex.renderToString(item.formula, {
                  displayMode: true,
                }),
              }}
            />
          </div>
          <p>{item.method}</p>
          <code style={{ overflowWrap: "anywhere" }}>{equation}</code>
          <Stats items={{ [item.output]: fmt(result, 6) }} />
        </div>
      </div>
      {a && b && !vectors && (
        <div className="scroll my-4">
          <table>
            <thead>
              <tr>
                <th>Position</th>
                {a.map((_, i) => (
                  <th key={i}>{i + 1}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {[a, b].map((row, j) => (
                <tr key={j}>
                  <th scope="row">{names[j]}</th>
                  {row.map((v, i) => (
                    <td key={i}>{v === null ? "—" : fmt(v, 4)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p>
        <strong>Remember</strong> · {item.caution}
      </p>
      <details>
        <summary>Python for this calculation</summary>
        <Code
          id={id + "-" + topic}
          scratch={scratch}
          library={library}
          description={
            "The variable x stores the current slider value. " + item.method
          }
        />
      </details>
    </Panel>
  );
}
export default function Foundations({ id }: { id: string }) {
  const [search, navigate] = useSearchParams();
  const index = Number(search.get("topic"));
  const options = foundationTopics[id];
  const topic = options[index] ? index : 0;
  function go(n: number) {
    const params = new URLSearchParams(search);
    params.set("topic", String(n));
    navigate(params, { preventScrollReset: true });
  }
  return (
    <div>
      <div className="row">
        <div className="flex-1">
          <Select
            name={"Worked experiment " + (topic + 1) + " of " + options.length}
            v={options[topic]}
            set={(s) => go(options.indexOf(s))}
            options={options}
          />
        </div>
        <div className="row self-end">
          <button disabled={!topic} onClick={() => go(topic - 1)}>
            Previous
          </button>
          <button
            disabled={topic === options.length - 1}
            onClick={() => go(topic + 1)}
          >
            Next
          </button>
        </div>
      </div>
      {id === "gradient" && <Descent key={topic} topic={topic} />}
      <Experiment key={id + topic} id={id} topic={topic} />
    </div>
  );
}
