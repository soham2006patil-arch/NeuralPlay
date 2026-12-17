import {
  defaultColumns,
  parseCsv,
  mapPoints,
  correlation,
  distribution,
  scaleData,
  toCsv,
  minRows,
  maxRows,
  maxBytes,
  type Source,
  type Csv,
  type Columns,
} from "../algorithms/csv";
import { useState, useMemo, useRef } from "react";
import { FileUp } from "lucide-react";
import { ids, modelNames, fit, params, type Node } from "../algorithms/models";
import {
  generate,
  mean,
  sum,
  variance,
  split,
  sets,
  regressSets,
  fmt,
  pct,
  type Point,
} from "../algorithms/data";
import { Range, Select, Stats, download } from "../components/common";
import { Model, ModelPlot, Options, score } from "../components/Model";
import { Scatter } from "../components/charts";
import { lessons } from "../content/lessons";
const tasks = ["Regression", "Classification", "Clustering"];
function nodeCount(t: Node): number {
  return t.axis ? 1 + nodeCount(t.left!) + nodeCount(t.right!) : 1;
}
function Compare({
  id,
  data,
  task,
}: {
  id: string;
  data: Point[];
  task: number;
}) {
  let [o, set] = useState(params);
  let { train, test, f, time } = useMemo(() => {
    let [train, test] = task === 2 ? [data, data] : split(data),
      start = performance.now(),
      f = fit(id, train, o).at(-1)!;
    return { train, test, f, time: performance.now() - start };
  }, [data, o, id, task]);
  const size = f.weights
    ? f.weights.length + " coefficients"
    : f.trees
      ? sum(f.trees.map(nodeCount)) + " nodes"
      : id === "svm"
        ? f.ids!.length + " support vectors"
        : id === "bayes"
          ? "2 priors + 8 moments"
          : id === "knn"
            ? train.length + " stored points"
            : f.centers
              ? f.centers.length + " centers"
              : f.core
                ? f.core.filter(Boolean).length + " core points"
                : train.length - Math.min(o.k, train.length) + " merges";
  return (
    <div className="box">
      <h3>{modelNames[id]}</h3>
      <div className="pair mt-3">
        <Options id={id} o={o} set={set} />
      </div>
      <ModelPlot
        id={id}
        data={train}
        f={f}
        eps={o.eps}
        limit={Math.max(
          1.4,
          ...data.flatMap((p) => [Math.abs(p.x), Math.abs(p.y) * 1.2]),
        )}
      />
      <Stats
        items={{
          ...score(id, test, f),
          "Fit + trace (ms)": fmt(time, 2),
          "Training rows": train.length,
          "Model size": size,
        }}
      />
      <details>
        <summary>Predictions</summary>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Row</th>
                <th>{task === 2 ? "Coordinates" : "Actual"}</th>
                <th>
                  {task === 2
                    ? "Cluster"
                    : task === 0
                      ? "Prediction"
                      : "Positive score"}
                </th>
                {task === 1 && <th>Class</th>}
              </tr>
            </thead>
            <tbody>
              {test.map((a, i) => (
                <tr key={i}>
                  <td>#{i}</td>
                  <td>
                    {task === 0
                      ? fmt(a.y)
                      : task === 1
                        ? a.c
                        : fmt(a.x) + ", " + fmt(a.y)}
                  </td>
                  <td>{task === 2 ? f.ids![i] : fmt(f.predict(a))}</td>
                  {task === 1 && <td>{+(f.predict(a) >= 0.5)}</td>}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      <p>{lessons[id][4]}</p>
      <small>{lessons[id][5]}</small>
    </div>
  );
}

type Variable = keyof Point;
function role(task: number, key: Variable) {
  if (key === "c") return "Class c";
  if (task === 0 && key === "y") return "Target y";
  return "Feature " + key;
}
function ClassChart({ data }: { data: Point[] }) {
  const positives = sum(data.map((a) => a.c));
  const counts = [data.length - positives, positives];
  const train = split(data)[0];
  return (
    <div className="my-4">
      <strong>Class distribution</strong>
      <div
        className="flex rounded-md overflow-hidden h-4 mt-2 mb-2"
        role="img"
        aria-label={
          "Class 0 · " + counts[0] + " rows, class 1 · " + counts[1] + " rows"
        }
      >
        {counts.map((n, i) => (
          <div
            key={i}
            style={{
              width: (n / data.length) * 100 + "%",
              background: i ? "var(--orange)" : "var(--blue)",
            }}
          />
        ))}
      </div>
      <div className="row justify-between">
        {counts.map((n, i) => (
          <span key={i} className="text-sm">
            <span style={{ color: i ? "var(--orange)" : "var(--blue)" }}>
              ●{" "}
            </span>
            Class {i} · {n} ({pct(n / data.length)})
          </span>
        ))}
      </div>
      {train.every((p) => p.c === train[0].c) && (
        <p role="status">
          The training split contains a single class. Add samples of the other
          class to train a meaningful boundary.
        </p>
      )}
    </div>
  );
}
function Histogram({ values, label }: { values: number[]; label: string }) {
  const { low, high, q1, median, q3, bins } = distribution(values);
  const position = (n: number) =>
    high === low ? 168 : 28 + (280 * (n - low)) / (high - low);
  const peak = Math.max(...bins),
    width = 280 / bins.length;
  return (
    <div>
      <Stats
        items={{
          Column: label,
          Mean: mean(values),
          Median: median,
          "Population SD": Math.sqrt(variance(values)),
        }}
      />
      <svg
        className="graph"
        role="img"
        aria-label={label + " histogram and box plot"}
        viewBox="0 0 332 147"
      >
        <path d="M28 13V86H308" stroke="var(--grid)" fill="none" />
        <text textAnchor="end" x="24" y="17">
          {peak}
        </text>
        <text textAnchor="end" x="24" y="86">
          0
        </text>
        {bins.map((n, i) => {
          const height = (n / peak) * 73;
          const from = low + ((high - low) * i) / bins.length,
            to = low + ((high - low) * (i + 1)) / bins.length;
          return (
            <rect
              key={i}
              x={high === low ? 155 : 29 + i * width}
              y={86 - height}
              width={high === low ? 26 : width - 2}
              height={height}
              rx="2"
              fill="var(--blue)"
            >
              <title>
                {fmt(from)} to {fmt(to)} · {n} rows
              </title>
            </rect>
          );
        })}
        <line
          x1={position(low)}
          x2={position(high)}
          y1={108}
          y2={108}
          stroke="var(--grid)"
        />
        {[low, high].map((v, i) => (
          <line
            key={i}
            x1={position(v)}
            x2={position(v)}
            y1={102}
            y2={114}
            stroke="var(--muted)"
          />
        ))}
        <rect
          x={position(q1)}
          width={position(q3) - position(q1)}
          height={18}
          y={99}
          fill="var(--tint)"
          stroke="var(--accent)"
        />
        <line
          x1={position(median)}
          x2={position(median)}
          y1={98}
          y2={118}
          stroke="var(--accent)"
          strokeWidth="2"
        />
        {Array.from(new Set([low, high])).map((v) => (
          <text key={v} x={position(v)} y={135} textAnchor="middle">
            {fmt(v, 2)}
          </text>
        ))}
      </svg>
      <small>
        Q1 {fmt(q1)} · Median {fmt(median)} · Q3 {fmt(q3)}
      </small>
    </div>
  );
}
function Distribution({
  data,
  task,
  withZ,
}: {
  data: Point[];
  task: number;
  withZ: boolean;
}) {
  const columns: Variable[] = withZ
    ? ["x", "z", "y"]
    : task === 1
      ? ["x", "y", "c"]
      : ["x", "y"];
  const values = (key: Variable) => data.map((a) => a[key]);
  return (
    <details>
      <summary>Inspect distributions and correlations</summary>
      <p>
        Histograms count rows per value interval. Whiskers span the full range,
        boxes show the middle 50% and the line marks the median.
      </p>
      <div className="pair">
        {columns
          .filter((k) => k !== "c")
          .map((k) => (
            <Histogram key={k} values={values(k)} label={role(task, k)} />
          ))}
      </div>
      <h3 className="mt-6">Pearson correlation</h3>
      <small>
        Calculated over all displayed rows. Constant columns give an undefined
        result (—).
      </small>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th></th>
              {columns.map((k) => (
                <th key={k}>{role(task, k)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {columns.map((i) => (
              <tr key={i}>
                <th scope="row">{role(task, i)}</th>
                {columns.map((j) => {
                  const r = correlation(values(i), values(j));
                  return (
                    <td
                      key={j}
                      style={{
                        background: Number.isFinite(r)
                          ? "color-mix(in srgb,var(--" +
                            (r < 0 ? "orange" : "blue") +
                            ") " +
                            Math.abs(r) * 14 +
                            "%,transparent)"
                          : undefined,
                      }}
                    >
                      {fmt(r)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
function CsvPicker({
  task,
  onLoad,
}: {
  task: number;
  onLoad: (s: Source) => void;
}) {
  const [csv, set] = useState<Csv & { name: string }>(),
    [error, report] = useState(""),
    [cols, map] = useState<Columns>({ x: "", y: "" });
  const sequence = useRef(0);
  async function read(f?: File) {
    const token = ++sequence.current;
    set(undefined);
    report("");
    if (!f) return;
    if (!f.name.toLowerCase().endsWith(".csv") || f.size > maxBytes)
      return report("Choose a CSV file of 300 KB or less.");
    try {
      const parsed = parseCsv(await f.text());
      if (token !== sequence.current) return;
      if (task === 1 && parsed.headers.length < 3)
        throw Error(
          "Classification needs two features and a binary target. Use Regression or Clustering for two-column data.",
        );
      set({ ...parsed, name: f.name });
      map(defaultColumns(parsed.headers, task));
    } catch (error) {
      if (token === sequence.current) report((error as Error).message);
    }
  }
  function apply() {
    if (!csv) return;
    try {
      const points = mapPoints(csv, cols, task);
      scaleData(points, task);
      report("");
      onLoad({ name: csv.name, columns: cols, points });
    } catch (error) {
      report((error as Error).message);
    }
  }
  const keys: Variable[] =
    task === 0 ? ["x", "y", "z"] : task === 1 ? ["x", "y", "c"] : ["x", "y"];
  return (
    <>
      <h3>Local CSV import</h3>
      <p>
        Choose 6–180 rows with a header and numeric inputs.{" "}
        {task === 1 ? "Use a 0/1 class column. " : ""}Files stay in this tab.
      </p>
      <label
        className="flex cursor-pointer items-center gap-4 p-5 rounded-xl border border-dashed border-(--grid) bg-(--sub) hover:border-(--accent) focus-within:outline-2 focus-within:outline-(--accent)"
        onDragOver={(event) => event.preventDefault()}
        onDrop={(event) => {
          event.preventDefault();
          read(event.dataTransfer.files[0]);
        }}
      >
        <FileUp className="purple shrink-0" size={26} />
        <span className="flex flex-col gap-1 wrap-anywhere">
          <strong>{csv?.name ?? "Choose a CSV or drop it here"}</strong>
          <small>
            {csv ? "Choose a different file" : "One file · up to 300 KB"}
          </small>
        </span>
        <input
          type="file"
          aria-label="Choose CSV"
          accept=".csv"
          className="sr-only"
          onChange={(e) => {
            read(e.target.files?.[0]);
            e.currentTarget.value = "";
          }}
        />
      </label>
      {csv && (
        <div className="space-y-3 mt-4">
          <small>
            Preview · {csv.rows.length} rows. Apply to replace the active
            dataset.
          </small>
          {keys.map((key) => {
            const current = cols[key] ?? "",
              idx = csv.headers.indexOf(current),
              missing = csv.rows.filter((r) => !r[idx]?.trim()).length;
            return (
              <label className="field" key={key}>
                {role(task, key)}
                {key === "z" ? " · optional" : key === "c" ? " · 0/1" : ""}
                {idx >= 0 ? " · " + missing + " missing" : ""}
                <select
                  aria-label={role(task, key)}
                  value={current}
                  onChange={(e) => {
                    map({ ...cols, [key]: e.target.value || undefined });
                    report("");
                  }}
                >
                  {key === "z" && (
                    <option value="">None · single feature</option>
                  )}
                  {csv.headers.map((k) => (
                    <option key={k}>{k}</option>
                  ))}
                </select>
              </label>
            );
          })}
          <button onClick={apply}>Use selected columns</button>
        </div>
      )}
      {error && (
        <p role="alert" style={{ color: "var(--red)" }}>
          {error}
        </p>
      )}
    </>
  );
}
function Workspace({
  task,
  mode,
  reset,
}: {
  task: number;
  mode: string;
  reset: () => void;
}) {
  const compare = mode === "compare",
    evaluation = mode === "evaluation",
    playground = mode === "playground";
  const kinds =
    task === 0
      ? regressSets
      : task === 1
        ? sets
        : ["Groups", "Two moons", "Circles", "Spirals"];
  const [kind, change] = useState(
      evaluation && task === 1 ? "Imbalanced" : kinds[0],
    ),
    [n, count] = useState(90),
    [noise, jitter] = useState(0.1),
    [sep, separate] = useState(1);
  const [source, load] = useState<Source>(),
    [edits, edit] = useState<Point[]>(),
    [editError, report] = useState(""),
    [tool, choose] = useState("Move");
  const [id, select] = useState(ids[task][0]),
    [chosen, pick] = useState(
      ids[task].filter((k) => !["pca", "multiple"].includes(k)).slice(0, 3),
    );
  const raw = useMemo(
    () => edits ?? source?.points ?? generate(kind, n, noise, sep),
    [edits, source, n, kind, noise, sep],
  );
  const { data, divisors } = useMemo(
    () => scaleData(raw, task, !!source),
    [raw, task, source],
  );
  const withZ = task === 0 && (!source || !!source.columns.z);
  const available = ids[task].filter((k) => k !== "multiple" || withZ);
  function regenerate() {
    edit(undefined);
    report("");
    choose("Move");
  }
  function onLoad(next: Source) {
    regenerate();
    load(next);
    if (id === "multiple" && !next.columns.z) select("linear");
  }
  function modify(p: Point, i: number) {
    report("");
    const bound = (x: number) => (source ? x : Math.max(-3, Math.min(3, x)));
    const update = {
      ...p,
      x: bound(p.x) * divisors.x,
      y: bound(p.y) * divisors.y,
    };
    if (
      Math.max(Math.abs(update.x), Math.abs(update.y)) > 1e9 &&
      tool !== "Delete"
    )
      return report("Choose a point within ±1 billion in source units.");
    let next: Point[] | undefined;
    if (tool === "Move" && i >= 0)
      next = raw.map((a, j) =>
        i === j ? { ...a, x: update.x, y: update.y } : a,
      );
    if (tool === "Delete" && i >= 0) {
      if (raw.length <= minRows)
        return report("Keep at least six points for this experiment.");
      next = raw.filter((_, j) => i !== j);
    }
    if (tool.startsWith("Add")) {
      if (raw.length >= maxRows)
        return report("This experiment supports up to 180 points.");
      next = [{ ...update, c: +tool.endsWith("1") }, ...raw];
    }
    if (next)
      try {
        if (source) scaleData(next, task);
        edit(next);
      } catch (error) {
        report((error as Error).message);
      }
  }
  function columnLabel(key: Variable) {
    const label = source?.columns[key];
    return role(task, key) + (label && label !== key ? " (" + label + ")" : "");
  }
  return (
    <>
      <div className="box">
        <div className="bar">
          <h3>
            {source ? "Local CSV · scaled data" : "Synthetic dataset"}
            {edits ? " · edited" : ""}
          </h3>
          <button onClick={reset}>Reset dataset</button>
          <button
            onClick={() => download("neuralplay.csv", toCsv(raw, task, withZ))}
          >
            Download CSV
          </button>
        </div>
        {source ? (
          <div style={{ overflowWrap: "anywhere" }} role="status">
            <strong>{source.name}</strong> · {columnLabel("x")} ·{" "}
            {columnLabel("y")}
            {withZ ? " · " + columnLabel("z") : ""}
            {task === 1 ? " · " + columnLabel("c") : ""}
            <p>
              The chart, model and statistics use scaled values. Each continuous
              column is divided by its largest absolute{" "}
              {task === 2 ? "value" : "training value"} or 1 for zero-only
              columns.{" "}
              {task !== 2 ? "The first 80% of rows train the model. " : ""}
              Editing a row recomputes scales. Downloads use original units.
            </p>
            <div className="row">
              <small>
                {(["x", "y", ...(withZ ? ["z"] : [])] as const)
                  .map(
                    (k) =>
                      k +
                      " ÷ " +
                      Number(
                        divisors[k as keyof typeof divisors].toPrecision(5),
                      ),
                  )
                  .join(" · ")}
              </small>
              <button
                onClick={() => {
                  load(undefined);
                  regenerate();
                }}
              >
                Generate synthetic data
              </button>
            </div>
          </div>
        ) : (
          <div
            className="fields"
            style={{
              gridTemplateColumns:
                "repeat(auto-fit,minmax(min(235px,45%),1fr))",
            }}
          >
            <Select
              name="Distribution"
              v={kind}
              options={kinds}
              set={(v) => {
                regenerate();
                change(v);
              }}
            />
            <Range
              name="Samples"
              v={n}
              set={(v) => {
                regenerate();
                count(v);
              }}
              min={20}
              max={180}
              step={5}
            />
            <Range
              name="Noise"
              v={noise}
              set={(v) => {
                regenerate();
                jitter(v);
              }}
              min={0}
              max={0.35}
              step={0.01}
            />
            {task === 1 && (
              <Range
                name="Separation / spread"
                v={sep}
                set={(v) => {
                  regenerate();
                  separate(v);
                }}
                min={0.5}
                max={1.5}
                step={0.05}
              />
            )}
          </div>
        )}
        {playground && (
          <>
            <div className="pair">
              <div>
                <Scatter
                  data={data}
                  axes={["x", "y"]}
                  labels={task === 1 ? undefined : data.map(() => 0)}
                  limit={Math.max(
                    1.4,
                    ...data.flatMap((p) => [
                      Math.abs(p.x) * 1.1,
                      Math.abs(p.y) * 1.22,
                    ]),
                  )}
                  drag={tool === "Move"}
                  onPoint={modify}
                />
                <div className="row">
                  {[
                    "Move",
                    "Delete",
                    ...(task === 1 ? ["Add 0", "Add 1"] : ["Add"]),
                  ].map((t) => (
                    <button
                      key={t}
                      aria-pressed={tool === t}
                      className={tool === t ? "chosen" : ""}
                      onClick={() => {
                        choose(t);
                        report("");
                      }}
                    >
                      {t}
                    </button>
                  ))}
                </div>
                <p className="text-sm">
                  {tool === "Move"
                    ? "Drag a point to change its coordinates."
                    : tool === "Delete"
                      ? "Click a point to remove it."
                      : "Click to add a point."}{" "}
                  Horizontal x and vertical y{" "}
                  {task === 0
                    ? "show feature and target"
                    : "are input features"}
                  .
                  {withZ
                    ? " Multiple regression uses z as well. Added points get z = 0."
                    : ""}
                </p>
                {editError && (
                  <p role="alert" style={{ color: "var(--red)" }}>
                    {editError}
                  </p>
                )}
              </div>
              <div>
                <Stats
                  items={{
                    Rows: data.length,
                    Features: task === 0 && !withZ ? 1 : 2,
                    Target: task === 1 ? "Class c" : task === 0 ? "y" : "None",
                  }}
                />
                {task === 1 && <ClassChart data={data} />}
                <CsvPicker task={task} onLoad={onLoad} />
              </div>
            </div>
            <Distribution data={data} task={task} withZ={withZ} />
          </>
        )}
      </div>
      {compare ? (
        <>
          <p>
            {task === 2
              ? "All models see the same rows. Silhouette rewards compact, separated groups and can penalize curved clusters. Noise is excluded. Compare coverage too."
              : "The first 80% of the seeded shuffle trains each model. The final 20% measures generalization. Timings include snapshot construction and exclude playback."}
          </p>
          <div className="row">
            {ids[task]
              .filter((k) => !["pca", "multiple"].includes(k))
              .map((k) => (
                <button
                  key={k}
                  className={chosen.includes(k) ? "chosen" : ""}
                  onClick={() =>
                    pick(
                      chosen.includes(k)
                        ? chosen.filter((x) => x !== k)
                        : chosen.concat(k),
                    )
                  }
                >
                  {modelNames[k]}
                </button>
              ))}
          </div>
          {!chosen.length && <p>Choose models above.</p>}
          <div className="pair">
            {chosen.map((k) => (
              <Compare key={k} id={k} data={data} task={task} />
            ))}
          </div>
        </>
      ) : (
        <>
          {!withZ && task === 0 && (
            <p>
              Single-feature regression is active. Choose a distinct feature z
              and apply the columns to enable multiple linear regression.
            </p>
          )}
          <Select
            name="Model"
            v={modelNames[id]}
            options={available.map((k) => modelNames[k])}
            set={(s) => select(available.find((k) => modelNames[k] === s)!)}
          />
          <Model
            key={id + JSON.stringify(data)}
            id={id}
            initial={data}
            evalOpen={evaluation}
            locked={playground}
          />
        </>
      )}
    </>
  );
}
export default function Lab({ mode }: { mode: string }) {
  let [task, set] = useState(1),
    [version, restart] = useState(0);
  return (
    <main className="wrap page">
      <h1>
        {
          {
            compare: "Compare models",
            playground: "ML Playground",
            evaluation: "Model evaluation",
          }[mode]
        }
      </h1>
      <p>
        {mode === "evaluation"
          ? "Train or step through the model, then inspect the test predictions below. A majority-only rule can look accurate on imbalanced data."
          : "Generate a reproducible experiment. All calculations run locally in this tab."}
      </p>
      <div className="tabs">
        {tasks.slice(0, mode === "evaluation" ? 2 : 3).map((s, i) => (
          <button
            key={s}
            className={task === i ? "chosen" : ""}
            onClick={() => set(i)}
          >
            {s}
          </button>
        ))}
      </div>
      <Workspace
        key={task + "-" + version}
        task={task}
        mode={mode}
        reset={() => restart((v) => v + 1)}
      />
    </main>
  );
}
