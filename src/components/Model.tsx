import { WeightChange, Evidence, Elbow, TreeSteps } from "./Calculations";
import { TraceCode } from "./TraceCode";
import { useState, useMemo } from "react";
import {
  ids,
  params,
  modelNames,
  fit,
  neighbors,
  path,
  silhouette,
  type Params,
  type Snapshot,
  type Node,
} from "../algorithms/models";
import {
  generate,
  mean,
  seq,
  split,
  fmt,
  pct,
  sets,
  regressSets,
  dist,
  metrics,
  regressionMetrics,
  sigmoid,
  type Point,
} from "../algorithms/data";
import { Controls, usePlayback, Panel, Stats, Select, Range } from "./common";
import { Scatter, color, Curve } from "./charts";
import { Evaluation, CrossValidation } from "./Evaluation";
export function Options({
  id,
  o,
  set,
}: {
  id: string;
  o: Params;
  set: (p: Params) => void;
}) {
  const range = (
    key: keyof Params,
    name: string,
    min: number,
    max: number,
    step = 1,
  ) => (
    <Range
      name={name}
      v={Number(o[key])}
      set={(v) => set({ ...o, [key]: v })}
      min={min}
      max={max}
      step={step}
    />
  );
  return (
    <>
      {(ids[0].includes(id) || id === "logistic") && (
        <>
          {range("rate", "Learning rate", 0.01, 0.85, 0.01)}
          {range("iterations", "Iterations", 5, 160, 5)}
        </>
      )}
      {["polynomial", "ridge", "lasso"].includes(id) &&
        range("degree", "Polynomial degree", 1, 9)}
      {["ridge", "lasso"].includes(id) &&
        range("lambda", "Penalty λ", 0, 1, 0.01)}
      {["tree", "forest"].includes(id) && range("depth", "Maximum depth", 1, 6)}
      {id === "forest" && range("trees", "Trees", 1, 19, 2)}
      {id === "svm" && (
        <>
          {range("C", "Cost C", 0.1, 6, 0.1)}
          <Select
            name="Kernel"
            v={o.kernel}
            options={["Linear", "RBF"]}
            set={(kernel) => set({ ...o, kernel })}
          />
        </>
      )}
      {["knn", "kmeans", "hierarchical"].includes(id) &&
        range(
          "k",
          id === "knn" ? "Neighbors" : "Clusters",
          1,
          id === "knn" ? 15 : 8,
        )}
      {id === "hierarchical" && (
        <Select
          name="Linkage"
          options={["Single", "Average", "Complete"]}
          v={o.link}
          set={(link) => set({ ...o, link })}
        />
      )}
      {id === "dbscan" && (
        <>
          {range("eps", "Radius ε", 0.05, 0.9, 0.01)}
          {range("min", "Minimum samples", 2, 14)}
        </>
      )}
      {id === "pca" && range("component", "Component", 1, 2)}
    </>
  );
}
export function Surface({
  fn,
  data = [],
  trail = [],
}: {
  fn: (x: number, z: number) => number;
  data?: Point[];
  trail?: number[][];
}) {
  const [a, set] = useState(0.65),
    [scale, zoom] = useState(1);
  let project = (x: number, z: number, y = fn(x, z)) => [
    180 + 90 * scale * (Math.cos(a) * x - Math.sin(a) * z),
    145 + scale * (45 * (Math.sin(a) * x + Math.cos(a) * z) - 68 * y),
  ];
  return (
    <>
      <svg viewBox="0 0 360 290" className="graph">
        {[0, 1].map((k) =>
          seq(21, (i) => (
            <polyline
              key={i}
              points={seq(31, (j) =>
                project(
                  ...((k
                    ? [i / 10 - 1, j / 15 - 1]
                    : [j / 15 - 1, i / 10 - 1]) as [number, number]),
                ).join(","),
              ).join(" ")}
              stroke="var(--accent)"
              opacity=".48"
              fill="none"
            />
          )),
        )}
        {data.map((p, i) => {
          let [x, y] = project(p.x, p.z, p.y);
          return (
            <g key={i}>
              <line
                x1={x}
                x2={x}
                y1={y}
                y2={project(p.x, p.z)[1]}
                stroke="var(--red)"
              />
              <circle cx={x} cy={y} r={3} fill="var(--blue)" />
            </g>
          );
        })}
        {trail.length > 0 && (
          <>
            <polyline
              points={trail.map(([x, z]) => project(x, z).join(",")).join(" ")}
              fill="none"
              stroke="var(--orange)"
              strokeWidth={3}
            />
            <circle
              cx={project(trail.at(-1)![0], trail.at(-1)![1])[0]}
              cy={project(trail.at(-1)![0], trail.at(-1)![1])[1]}
              r="5"
              fill="var(--red)"
            />
          </>
        )}
        {[
          [1, 0],
          [0, 1],
        ].map(([x, z], i) => (
          <text key={i} x={project(x, z)[0]} y={project(x, z)[1]}>
            {i ? "z" : "x"}
          </text>
        ))}
      </svg>
      <small>
        Vertical axis · {data.length ? "prediction y and residuals" : "loss"}
      </small>
      <Range name="Rotation" min={0} max={6.28} step={0.05} v={a} set={set} />
      <Range name="Zoom" min={0.5} max={2} step={0.1} v={scale} set={zoom} />
    </>
  );
}
function Tree({ tree, q }: { tree: Node; q: Point }) {
  let active = path(tree, q);
  function draw(t: Node, x: number, y: number, w: number): React.ReactNode {
    return (
      <g>
        {t.axis &&
          [t.left!, t.right!].map((c, i) => (
            <g key={i}>
              <line
                x1={x}
                y1={y}
                x2={x + (i - 0.5) * w}
                y2={y + 23}
                stroke="var(--grid)"
              />
              {draw(c, x + (i - 0.5) * w, y + 23, w / 2)}
            </g>
          ))}
        <circle
          cx={x}
          cy={y}
          r={active.includes(t) ? 5 : 3}
          fill={active.includes(t) ? "var(--accent)" : color(+(t.p >= 0.5))}
        >
          <title>
            {t.axis ? t.axis + " < " + fmt(t.cut!) : "P(1) = " + fmt(t.p)} ·
            Gini {fmt(t.g)} · n={t.n}
          </title>
        </circle>
      </g>
    );
  }
  return <svg viewBox="0 0 320 158">{draw(tree, 160, 10, 155)}</svg>;
}
function Dendrogram({ frames, n }: { frames: Snapshot[]; n: number }) {
  let groups = seq(n, (i) => [i]);
  frames.forEach(({ merge }) => {
    if (merge) {
      let [a, b] = merge;
      groups[a] = groups[a].concat(groups[b]);
      groups[b] = [];
    }
  });
  let order = groups.flat(),
    pos = seq(n, (i) => [5 + (310 * order.indexOf(i)) / n, 126]);
  return (
    <svg viewBox="0 0 320 130">
      {frames.map(({ merge }, i) => {
        if (!merge) return null;
        let [a, b, d] = merge,
          [x, y] = pos[a],
          [u, v] = pos[b],
          h = 126 - (120 * d) / (frames.at(-1)!.merge![2] || 1);
        pos[a] = [(x + u) / 2, h];
        return (
          <path
            key={i}
            d={"M" + x + " " + y + "V" + h + "H" + u + "V" + v}
            stroke="var(--accent)"
            fill="none"
          >
            <title>{fmt(d)}</title>
          </path>
        );
      })}
    </svg>
  );
}
export function ModelPlot({
  id,
  data,
  f,
  q,
  limit = 1.35,
  eps,
  change,
  drag,
  threshold = 0.5,
}: {
  id: string;
  data: Point[];
  f: Snapshot;
  q?: Point;
  limit?: number;
  eps: number;
  change?: (p: Point, i: number) => void;
  drag?: boolean;
  threshold?: number;
}) {
  const cls = ids[1].includes(id),
    reg = ids[0].includes(id),
    dir = f.direction;
  let highlight =
    id === "svm"
      ? f.ids
      : q && id === "knn"
        ? neighbors(data, q)
            .slice(0, f.active)
            .map((n) => n.i)
        : [];
  if (id === "multiple")
    return (
      <Surface data={data} fn={(x, z) => f.predict({ x, z, y: 0, c: 0 })} />
    );
  return (
    <Scatter
      data={data}
      limit={limit}
      axes={reg ? ["x", "y"] : undefined}
      labels={reg || dir ? data.map(() => 0) : cls ? undefined : f.ids}
      predict={cls ? f.predict : undefined}
      margin={f.margin}
      coarse={["knn", "svm", "forest"].includes(id)}
      threshold={threshold}
      onPoint={change}
      drag={drag}
      highlight={highlight}
      render={({ x, y, r }) => (
        <>
          {reg && (
            <>
              {data.map((p, i) => (
                <g key={i}>
                  <line
                    x1={x(p.x)}
                    x2={x(p.x)}
                    y1={y(p.y)}
                    y2={y(f.predict(p))}
                    stroke="var(--red)"
                    opacity=".55"
                  />
                  {i === 0 && (
                    <rect
                      x={x(p.x)}
                      y={y(Math.max(p.y, f.predict(p)))}
                      width={r * Math.abs(p.y - f.predict(p))}
                      height={r * Math.abs(p.y - f.predict(p))}
                      fill="var(--red)"
                      opacity=".18"
                    />
                  )}
                </g>
              ))}
              <polyline
                points={seq(101, (i) => {
                  let t = (i / 50 - 1) * limit;
                  return [x(t), y(f.predict({ x: t, y: 0, c: 0, z: 0 }))].join(
                    ",",
                  );
                }).join(" ")}
                fill="none"
                stroke="var(--accent)"
                strokeWidth="2.8"
              />
            </>
          )}
          {f.centers &&
            data.map((p, i) => {
              let a = f.centers![f.ids![i]];
              return (
                <line
                  key={i}
                  x1={x(p.x)}
                  y1={y(p.y)}
                  x2={x(a.x)}
                  y2={y(a.y)}
                  stroke={color(f.ids![i])}
                  opacity=".5"
                />
              );
            })}
          {f.centers?.map((p, i) => (
            <path
              key={i}
              style={{
                transform: "translate(" + x(p.x) + "px," + y(p.y) + "px)",
                transition: "transform .24s ease-out",
              }}
              d="M-9 0h18m-9 -9v18"
              stroke="var(--text)"
              strokeWidth="4"
            />
          ))}
          {dir && (
            <>
              <path
                d={
                  "M" +
                  x(dir[0] - dir[2] * 2 * limit) +
                  " " +
                  y(dir[1] - dir[3] * 2 * limit) +
                  "L" +
                  x(dir[0] + dir[2] * 2 * limit) +
                  " " +
                  y(dir[1] + dir[3] * 2 * limit)
                }
                stroke="var(--accent)"
                strokeWidth="2"
              />
              {data.map((p, i) => {
                let tx = x(
                    p.x + (dir[0] + f.predict(p) * dir[2] - p.x) * dir[4],
                  ),
                  ty = y(p.y + (dir[1] + f.predict(p) * dir[3] - p.y) * dir[4]);
                return (
                  <g key={i}>
                    <line
                      x1={x(p.x)}
                      y1={y(p.y)}
                      x2={tx}
                      y2={ty}
                      stroke="var(--grid)"
                    />
                    <circle cx={tx} cy={ty} r="3" fill="var(--accent)" />
                  </g>
                );
              })}
            </>
          )}
          {f.core &&
            data.map((p, i) => (
              <circle
                key={i}
                cx={x(p.x)}
                cy={y(p.y)}
                r={f.active === i ? r * eps : f.core![i] ? 7 : 0}
                stroke={f.active === i ? "var(--accent)" : color(f.ids![i])}
                fill="none"
              />
            ))}
          {q && cls && (
            <>
              {id === "knn" &&
                highlight?.map((i) => (
                  <line
                    key={i}
                    x1={x(q.x)}
                    y1={y(q.y)}
                    x2={x(data[i].x)}
                    y2={y(data[i].y)}
                    stroke="var(--accent)"
                  />
                ))}
              <rect
                x={x(q.x) - 6}
                y={y(q.y) - 6}
                width="12"
                height="12"
                fill="var(--text)"
              />
            </>
          )}
        </>
      )}
    />
  );
}
export function Model({
  id,
  initial,
  withCode,
  evalOpen = false,
  locked = false,
}: {
  id: string;
  initial?: Point[];
  withCode?: boolean;
  evalOpen?: boolean;
  locked?: boolean;
}) {
  let reg = ids[0].includes(id),
    cls = ids[1].includes(id);
  let kinds = reg
    ? regressSets
    : cls
      ? sets
      : ["Groups", "Two moons", "Circles", "Trend"];
  const defaultKind =
    (
      {
        linear: "Trend",
        multiple: "Two features",
        pca: "Trend",
        logistic: "Blobs",
        bayes: "Blobs",
        svm: "Blobs",
      } as Record<string, string>
    )[id] ?? (reg ? "Curve" : kinds[0]);
  let [kind, setKind] = useState(defaultKind);
  let [edited, edit] = useState<Point[] | undefined>(initial),
    [noise, setNoise] = useState(0.09),
    [o, set] = useState(params),
    [q, query] = useState({ x: 0.08, y: 0.12, z: 0, c: 0 }),
    [mode, tool] = useState(cls ? "Query" : "Move"),
    [threshold, cut] = useState(0.5);
  let all = useMemo(
    () => edited ?? generate(kind, 64, noise),
    [kind, edited, noise],
  );
  let [data, test] = useMemo(
    () => (reg || cls ? split(all) : [all, all]),
    [all, reg, cls],
  );
  let frames = useMemo(() => fit(id, data, o, test), [id, data, o, test]);
  const unpenalized = useMemo(
    () =>
      ["ridge", "lasso"].includes(id) ? fit(id, data, { ...o, lambda: 0 }) : [],
    [id, data, o],
  );
  let p = usePlayback(
      frames.length - 1,
      frames,
      evalOpen ? frames.length - 1 : 0,
      undefined,
      !evalOpen,
    ),
    f = frames[p.i],
    scores = reg || cls ? test.map(f.predict) : [];
  let limit = Math.max(
    1.35,
    ...all.flatMap((a) => [Math.abs(a.x) * 1.08, Math.abs(a.y) * 1.2]),
  );
  let m = metrics(
    test.map((a) => a.c),
    scores,
    threshold,
  );
  let modes = locked
    ? cls
      ? ["Query"]
      : []
    : [...(cls ? ["Query"] : []), "Move", "Add", "Delete"];
  function change(pt: Point, i: number) {
    if (mode === "Query") query(pt);
    if (locked) return;
    pt.x = Math.min(3, Math.max(-3, pt.x));
    pt.y = Math.min(3, Math.max(-3, pt.y));
    if (mode === "Move" && i >= 0)
      edit(all.map((a, j) => (i === j ? { ...a, x: pt.x, y: pt.y } : a)));
    if (mode === "Add" && all.length < 180) edit([{ ...pt, c: q.c }, ...all]);
    if (mode === "Delete" && i >= 0 && all.length > 5)
      edit(all.filter((_, j) => i !== j));
  }
  return (
    <Panel
      title={modelNames[id]}
      reset={() => {
        edit(initial);
        setKind(defaultKind);
        set(params);
        setNoise(0.09);
        tool(cls ? "Query" : "Move");
        query({ x: 0.08, y: 0.12, z: 0, c: 0 });
        cut(0.5);
        p.seek(evalOpen ? p.last : 0);
      }}
    >
      <div className="fields">
        {!initial && (
          <>
            <Select
              name="Synthetic data"
              options={kinds}
              v={kind}
              set={(s) => {
                edit(undefined);
                setKind(s);
              }}
            />
            <Range
              name="Noise"
              v={noise}
              set={(v) => {
                edit(undefined);
                setNoise(v);
              }}
              min={0}
              max={0.4}
              step={0.01}
            />
          </>
        )}
        <Options id={id} o={o} set={set} />
        {cls && (
          <Range
            name="Threshold"
            v={threshold}
            min={0}
            max={1}
            step={0.01}
            set={cut}
          />
        )}
      </div>
      {id !== "multiple" && modes.length > 0 && (
        <div className="row">
          {modes.map((s) => (
            <button
              className={mode === s ? "chosen" : ""}
              key={s}
              onClick={() => tool(s)}
            >
              {s}
            </button>
          ))}
          {mode === "Add" && cls && (
            <button onClick={() => query({ ...q, c: 1 - q.c })}>
              Class {q.c}
            </button>
          )}
          <small>
            {mode === "Move"
              ? "Drag a sample"
              : mode === "Query"
                ? "Click to place the square"
                : "Click the plot"}{" "}
            · {data.length} visible
          </small>
        </div>
      )}
      <div className="pair mt-3">
        <div>
          <ModelPlot
            {...{
              id,
              data,
              f,
              q,
              limit,
              eps: o.eps,
              change: locked && !cls ? undefined : change,
              threshold,
            }}
            drag={mode === "Move"}
          />
          <small>
            {cls
              ? "Blue 0 · Orange 1 · Dashed boundary"
              : reg
                ? "Purple fit · Red residuals"
                : id === "pca"
                  ? "Blue originals · Purple projections"
                  : "Cluster colors · Gray unassigned or noise"}
          </small>
          <Controls p={p} />
          <div className="row mt-3">
            <button disabled={p.i === p.last} onClick={() => p.seek(p.last)}>
              Final result
            </button>
            {p.last === 0 && <small>No further updates.</small>}
          </div>
        </div>
        <div>
          <h3>Calculation</h3>
          <p>{f.detail}</p>
          {f.weights && <WeightChange frame={f} next={frames[p.i + 1]} />}
          {reg && (
            <p>
              Sample 0 residual = {fmt(data[0].y)} − {fmt(f.predict(data[0]))} ={" "}
              {fmt(data[0].y - f.predict(data[0]))}
            </p>
          )}
          {f.loss !== undefined && (
            <Stats
              items={
                f.val !== undefined
                  ? { "Train loss": f.loss, "Test loss": f.val }
                  : dirStats(f)
              }
            />
          )}
          {cls && (
            <Stats
              items={{
                "Query score": f.predict(q),
                "Predicted class": +(f.predict(q) >= threshold),
                "Test accuracy": pct(m.accuracy),
                "TN / FP / FN / TP": m.cells.join(" / "),
              }}
            />
          )}
          {f.loss !== undefined && !f.direction && (
            <>
              <Curve
                values={frames.slice(0, p.i + 1).map((v) => v.loss!)}
                other={
                  f.val !== undefined
                    ? frames.slice(0, p.i + 1).map((v) => v.val!)
                    : undefined
                }
              />
              <small>
                {f.val !== undefined
                  ? "Train (purple) and test (orange) loss"
                  : "Inertia"}{" "}
                vs update
              </small>
            </>
          )}
          {["ridge", "lasso"].includes(id) && (
            <details>
              <summary>Compare with λ = 0</summary>
              <p>
                At update {p.i}, removing the penalty gives these coefficients,
                starting with the intercept.
              </p>
              <code>
                {unpenalized[p.i]?.weights?.map((v) => fmt(v)).join(", ") ??
                  "The unpenalized fit diverged earlier."}
              </code>
            </details>
          )}
          {id === "logistic" && (
            <>
              <Curve
                top={1}
                x0={-5}
                dx={0.125}
                values={seq(81, (i) => sigmoid(i / 8 - 5))}
              />
              <small>Sigmoid · logit −5 to 5 → probability 0 to 1</small>
            </>
          )}
          {id === "knn" && (
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Neighbor</th>
                    <th>Distance</th>
                    <th>Vote</th>
                  </tr>
                </thead>
                <tbody>
                  {neighbors(data, q)
                    .slice(0, p.i + 1)
                    .map((a) => (
                      <tr key={a.i}>
                        <td>{a.i}</td>
                        <td>{fmt(a.d)}</td>
                        <td>{a.c}</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          )}
          {f.trees && (
            <>
              <div className={id === "forest" ? "trio" : ""}>
                {f.trees.map((t, i) => (
                  <div key={i}>
                    <Tree tree={t} q={q} />
                    <small>Vote {+(path(t, q).at(-1)!.p >= 0.5)}</small>
                  </div>
                ))}
              </div>
              <p>
                Latest path ·{" "}
                {path(f.trees.at(-1)!, q)
                  .map((t) =>
                    t.axis
                      ? t.axis +
                        " < " +
                        fmt(t.cut!) +
                        "? " +
                        (q[t.axis] < t.cut! ? "Yes" : "No")
                      : "P(1) = " + fmt(t.p),
                  )
                  .join(" → ")}
              </p>
            </>
          )}
          {f.stats && <Evidence f={f} q={q} />}
          {f.stats?.map(([a, b, c, d, e], i) => (
            <p key={i}>
              Class {i} · prior {fmt(a)} · means ({fmt(b)}, {fmt(d)}) ·
              variances ({fmt(c)}, {fmt(e)})
            </p>
          ))}
          {f.merge && (
            <Dendrogram n={data.length} frames={frames.slice(0, p.i + 1)} />
          )}
          {f.core && (
            <p>
              Ring = core · solid color without ring = border after expansion.
              The large circle shows the active radius.
            </p>
          )}
          {!reg && !cls && f.ids && (
            <Stats items={{ Silhouette: silhouette(data, f.ids) }} />
          )}
          {f.centers?.map((a, i) => (
            <p key={i}>
              C{i} ({fmt(a.x)}, {fmt(a.y)}) → mean of{" "}
              {f.ids!.filter((j) => j === i).length} points ({fmt(f.next![i].x)}
              , {fmt(f.next![i].y)})
            </p>
          ))}
          {f.direction && (
            <>
              <h3>Transformed scores</h3>
              <svg className="graph" viewBox="0 0 300 64">
                <line x1="12" x2="288" y1="26" y2="26" stroke="var(--muted)" />
                {data.map((p, i) => (
                  <circle
                    key={i}
                    cx={150 + (95 * f.predict(p)) / limit}
                    cy="26"
                    r="4"
                    fill="var(--accent)"
                    opacity=".6"
                  >
                    <title>
                      Point {i} · {fmt(f.predict(p))}
                    </title>
                  </circle>
                ))}
                {[-1, 0, 1].map((k) => (
                  <text key={k} x={150 + k * 95} y="52" textAnchor="middle">
                    {fmt(k * limit, 2)}
                  </text>
                ))}
              </svg>
              <p>
                Subtract ({fmt(f.direction[0])}, {fmt(f.direction[1])}), then
                dot with ({fmt(f.direction[2])}, {fmt(f.direction[3])}). Point 0
                → {fmt(f.predict(data[0]))}
              </p>
            </>
          )}
        </div>
      </div>
      {id === "tree" && f.trees && (
        <TreeSteps tree={f.trees[0]} q={q} data={data} />
      )}
      {f.centers && <Elbow data={data} />}
      {f.centers && (
        <details open>
          <summary>Distances to each centroid</summary>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Point</th>
                  {f.centers.map((_, i) => (
                    <th key={i}>C{i}</th>
                  ))}
                  <th>Nearest</th>
                </tr>
              </thead>
              <tbody>
                {data.map((a, i) => (
                  <tr key={i}>
                    <td>
                      {fmt(a.x)}, {fmt(a.y)}
                    </td>
                    {f.centers!.map((b, j) => (
                      <td key={j} className={f.ids![i] === j ? "chosen" : ""}>
                        {fmt(dist(a, b))}
                      </td>
                    ))}
                    <td>{f.ids![i]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}
      {(reg || cls) && (
        <details open={evalOpen}>
          <summary>Evaluate {test.length} held-out samples · metrics</summary>
          <Evaluation
            data={test}
            scores={scores}
            reg={reg}
            threshold={threshold}
            cut={cut}
          />
          {reg && <CrossValidation data={data} model={id} params={o} />}
        </details>
      )}
      {withCode && <TraceCode id={id} op={f.op} />}
    </Panel>
  );
}
function dirStats(f: Snapshot): Record<string, number | string> {
  return f.direction
    ? { "Variance share": pct(f.variance!), "Mean squared distance": f.loss! }
    : { Inertia: f.loss! };
}
export function score(
  id: string,
  test: Point[],
  f: Snapshot,
): Record<string, number | string> {
  let pred = ids[2].includes(id) ? [] : test.map(f.predict);
  if (ids[0].includes(id))
    return regressionMetrics(
      test.map((p) => p.y),
      pred,
    );
  if (ids[1].includes(id)) {
    let m = metrics(
      test.map((p) => p.c),
      pred,
    );
    return { Accuracy: pct(m.accuracy), F1: pct(m.f1) };
  }
  return {
    Silhouette: silhouette(test, f.ids!),
    Coverage: pct(mean(f.ids!.map((i) => +(i >= 0)))),
  };
}
