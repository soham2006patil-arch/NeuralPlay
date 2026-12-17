import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { Minus, Plus, Play } from "lucide-react";
import {
  fmt,
  generate,
  pct,
  sets,
  split,
  type Point,
} from "../algorithms/data";
import {
  defaults,
  forward,
  backward,
  logLoss,
  trainNet,
  type Epoch,
  type Net,
  type BatchTrace,
} from "../algorithms/network";
import { Scatter } from "../components/charts";
import {
  Range,
  Select,
  Panel,
  Stats,
  usePlayback,
  Controls,
} from "../components/common";
import { TraceCode } from "../components/TraceCode";
import "./network.css";

const initial = { ...defaults, kind: sets[0], noise: 0.08 };
type Settings = typeof initial;
const label = (l: number, n: number) =>
  l === 0 ? "Input" : l === n ? "Output" : "H" + l;

function Topology({
  w,
  values,
  select,
  unit,
  stage,
  reverse = false,
  playing = false,
}: {
  w: Net;
  values: number[][];
  select?: (l: number, j: number) => void;
  unit?: number[];
  stage?: number;
  reverse?: boolean;
  playing?: boolean;
}) {
  const width = 440,
    h = Math.max(206, Math.max(...values.map((a) => a.length)) * 32 + 32);
  const x = (l: number) => 32 + (l * (width - 64)) / w.length;
  const y = (l: number, i: number) =>
    h / 2 +
    10 +
    (i - (values[l].length - 1) / 2) *
      Math.min(50, (h - 32) / values[l].length);
  return (
    <svg
      className="np-topology"
      viewBox={"0 0 " + width + " " + h}
      aria-label="Network weights and activations"
    >
      {w.map((layer, l) =>
        layer.map((v, j) =>
          v.slice(0, -1).map((weight, i) => {
            const active = stage === l,
              inspect = unit?.[0] === l && unit[1] === j;
            return (
              <line
                key={i}
                className={
                  active && playing ? (reverse ? "flow reverse" : "flow") : ""
                }
                x1={x(l)}
                y1={y(l, i)}
                x2={x(l + 1)}
                y2={y(l + 1, j)}
                stroke={
                  active
                    ? "var(--orange)"
                    : weight < 0
                      ? "var(--blue)"
                      : "var(--accent)"
                }
                strokeWidth={Math.min(4, 0.8 + Math.abs(weight) * 1.6)}
                opacity={
                  inspect || active
                    ? 0.85
                    : Math.min(0.5, 0.12 + 0.25 * Math.abs(weight))
                }
              >
                <title>Weight {fmt(weight, 6)}</title>
              </line>
            );
          }),
        ),
      )}
      {values.map((a, l) => (
        <g key={l}>
          <text x={x(l)} y="15">
            {label(l, w.length)}
          </text>
          {a.map((v, i) => {
            const selected = unit?.[0] === l - 1 && unit[1] === i;
            const clickable = l > 0 && select;
            return (
              <g
                key={i}
                transform={"translate(" + x(l) + "," + y(l, i) + ")"}
                role={clickable ? "button" : undefined}
                tabIndex={clickable ? 0 : undefined}
                onClick={() => clickable && select(l - 1, i)}
                onKeyDown={(e) => {
                  if (clickable && (e.key === "Enter" || e.key === " ")) {
                    e.preventDefault();
                    select(l - 1, i);
                  }
                }}
                aria-label={
                  label(l, w.length) +
                  " unit " +
                  (i + 1) +
                  " activation " +
                  fmt(v)
                }
                className={clickable ? "clickable" : ""}
              >
                <rect
                  x="-24"
                  width="48"
                  height="25"
                  y="-12.5"
                  rx="12.5"
                  fill="var(--surface)"
                  strokeWidth={selected ? 3 : 1.6}
                  stroke={
                    selected || stage === l - 1
                      ? "var(--orange)"
                      : l === 0
                        ? "var(--blue)"
                        : l === w.length
                          ? "var(--green)"
                          : "var(--accent)"
                  }
                />
                <text y="4">{fmt(v, 2)}</text>
                <title>
                  {label(l, w.length)} · {fmt(v, 6)}
                </title>
              </g>
            );
          })}
        </g>
      ))}
    </svg>
  );
}

function TrainingChart({ history }: { history: Epoch[] }) {
  const top = Math.max(0.01, ...history.flatMap((f) => [f.loss, f.val]));
  const x = (i: number) => 42 + (i * 330) / (history.length - 1 || 1),
    y = (v: number) => 118 - (v * 100) / top;
  return (
    <svg
      className="np-history"
      viewBox="0 0 392 151"
      aria-label="Training and validation binary cross entropy by epoch"
    >
      {[0, 0.5, 1].map((t) => (
        <g key={t}>
          <path
            d={"M42 " + y(top * t) + "H372"}
            stroke="var(--border)"
            strokeDasharray="3 2"
          />
          <text x="36" y={y(top * t) + 4} textAnchor="end">
            {fmt(top * t, 2)}
          </text>
        </g>
      ))}
      {(["loss", "val"] as const).map((k) => (
        <g key={k} stroke={k === "loss" ? "var(--accent)" : "var(--orange)"}>
          <polyline
            fill="none"
            strokeWidth="2"
            points={history
              .map((frame, i) => [x(i), y(frame[k])].join(","))
              .join(" ")}
          />
          {history.map((frame, i) => (
            <circle
              cx={x(i)}
              cy={y(frame[k])}
              r={i === history.length - 1 ? 3 : 0.7}
              fill="var(--surface)"
              key={i}
            >
              <title>
                Epoch {i} · {fmt(frame[k], 5)}
              </title>
            </circle>
          ))}
        </g>
      ))}
      <text x="42" y="139">
        0
      </text>
      <text x="194" y="139">
        Epoch
      </text>
      {history.length > 1 && (
        <text x="372" y="139" textAnchor="end">
          {history.length - 1}
        </text>
      )}
    </svg>
  );
}

function BatchReplay({
  data,
  trace: t,
  after,
  config,
}: {
  trace: BatchTrace;
  data: Point[];
  after: Net;
  config: Settings;
}) {
  const { before, sample, mask } = t;
  const n = before.length;
  const p = usePlayback(2 * n + 2, t),
    s = p.i;
  const pass = forward(before, sample, config.activation, 0, undefined, mask);
  const { g, delta } = backward(before, pass, sample.c, config.activation);
  const backwardStep = s >= n + 2 && s <= 2 * n + 1;
  const last = s === p.last;
  const stage = backwardStep
    ? 2 * n + 1 - s
    : s <= n && s > 0
      ? s - 1
      : undefined;
  const [selection, pick] = useState([0, 0]);
  const layer = stage ?? selection[0],
    j = stage !== undefined && stage !== selection[0] ? 0 : selection[1];
  const updated = forward(after, sample, config.activation, 0, undefined, mask);
  const show = last ? updated : pass;
  return (
    <div className="np-segment">
      <h3>Inside update {t.step}</h3>
      <p>
        The last mini-batch contained {t.size} samples. Follow its first sample
        and inspect how the entire batch changed the parameters. The same
        dropout mask is used for the sample before and after this update.
      </p>
      <div className="pair">
        <div>
          <Topology
            w={last ? after : before}
            values={show.a}
            stage={stage}
            reverse={backwardStep}
            playing={p.playing}
            unit={[layer, j]}
            select={(l, k) => {
              pick([l, k]);
              if (stage !== undefined && stage !== l)
                p.seek(backwardStep ? 2 * n + 1 - l : l + 1);
            }}
          />
          <Controls p={p} />
          <TraceCode
            id="network"
            data={data}
            op={last ? "update" : backwardStep ? "backward" : "forward"}
          />
        </div>
        <div>
          <h3 className="purple">
            {s === 0
              ? "Read the input"
              : s <= n
                ? "Forward → " + label(s, n)
                : s === n + 1
                  ? "Calculate loss"
                  : backwardStep
                    ? "Backpropagate → " + label(layer + 1, n)
                    : "Update the weights"}
          </h3>
          {s === 0 && (
            <p>
              Use x₁ = {fmt(sample.x)} and x₂ = {fmt(sample.y)}. The true label
              is {sample.c}. Step through the network to see the activation of
              each neuron.
            </p>
          )}
          {s > 0 && s <= n && (
            <p>
              Unit {j + 1} sums its weighted inputs and bias. The resulting{" "}
              {fmt(pass.z[layer][j], 5)} goes through{" "}
              {layer === n - 1 ? "sigmoid" : config.activation}. Its dropout
              multiplier is {fmt(mask[layer][j])} and the transmitted value is{" "}
              {fmt(pass.a[layer + 1][j], 5)}.
            </p>
          )}
          {s === n + 1 && (
            <p>
              The score is {fmt(pass.prob, 5)}. The correct class has
              probability {fmt(sample.c ? pass.prob : 1 - pass.prob, 5)}. Taking
              its negative natural logarithm gives{" "}
              {fmt(logLoss(pass.logit, sample.c), 5)}.
            </p>
          )}
          {backwardStep && (
            <p>
              {layer === n - 1
                ? "For sigmoid with binary cross entropy the logit derivative equals probability minus label."
                : "Multiply downstream derivatives by outgoing weights, sum, then apply the local activation derivative and dropout multiplier."}{" "}
              Unit {j + 1} has derivative {fmt(delta[layer][j], 6)} with respect
              to its pre-activation. Multiply by each incoming signal to compute
              its weight gradient.
            </p>
          )}
          {last && (
            <p>
              {config.optimizer === "Adam"
                ? "Adam rescales the batch gradient with bias-corrected moment estimates."
                : "SGD subtracts the learning rate times the batch gradient."}{" "}
              L2 adds {config.l2} times each non-bias weight to the mean
              gradient. Select a neuron to compare its old and new weights.
            </p>
          )}
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>
                    {label(layer + 1, n)} · {j + 1}
                  </th>
                  <th>Before</th>
                  <th>Sample ∂L</th>
                  <th>Batch ∇</th>
                  <th>After</th>
                </tr>
              </thead>
              <tbody>
                {before[layer][j].map((v, i) => (
                  <tr key={i}>
                    <td>
                      {i === before[layer][j].length - 1
                        ? "Bias"
                        : "w" + (i + 1)}
                    </td>
                    <td>{fmt(v, 5)}</td>
                    <td>{fmt(g[layer][j][i], 5)}</td>
                    <td>{fmt(t.gradient[layer][j][i], 5)}</td>
                    <td>{fmt(after[layer][j][i], 5)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}

function Inspector({
  frames,
  config,
  data,
}: {
  frames: Epoch[];
  config: Settings;
  data: Point[];
}) {
  const p = usePlayback(frames.length - 1, frames);
  const start = useRef(true);
  useEffect(() => {
    if (start.current && frames.length > 1) {
      start.current = false;
      p.toggle();
    }
  }, [frames, p]);
  const f = frames[p.i],
    history = frames.slice(0, p.i + 1);
  const [sample, setSample] = useState(0),
    [unit, pick] = useState([0, 0]),
    [l, j] = unit;
  const [train, valid] = split(data, config.train),
    pt = data[sample],
    pass = forward(f.w, pt, config.activation);
  const [showTrace, inspect] = useState(false);
  const classify = useCallback(
    (point: Point) => forward(f.w, point, config.activation).prob,
    [f.w, config.activation],
  );
  const limit = Math.max(
    1.25,
    ...data.flatMap((v) => [Math.abs(v.x) * 1.08, Math.abs(v.y) * 1.23]),
  );
  const w = f.w[l][j];
  return (
    <>
      {frames.length > 1 && (
        <>
          <Controls p={p} unit="Epoch" />
          <div className="row">
            <button onClick={() => p.seek(p.last)}>Final epoch</button>
            <small>
              Training complete · replay the saved checkpoints or pause to
              inspect an update.
            </small>
          </div>
        </>
      )}
      <Stats
        items={{
          Epoch: p.i,
          Parameters: f.w.flat(2).length,
          "Train loss": fmt(f.loss, 5),
          "Validation loss": fmt(f.val, 5),
          "Validation accuracy": pct(f.accuracy),
          "Train / validation": train.length + " / " + valid.length,
        }}
      />
      <div className="pair">
        <div>
          <h3>Decision boundary</h3>
          <small>Blue 0 · Orange 1 · Dashed line at 50%</small>
          <Scatter
            data={data}
            predict={classify}
            limit={limit}
            highlight={[sample]}
            coarse={p.playing}
            onPoint={(_, i) => {
              if (i >= 0) setSample(i);
            }}
          />
          <Range
            name="Inspect sample"
            v={sample}
            set={setSample}
            min={0}
            max={data.length - 1}
          />
          <Stats
            items={{
              Sample: sample < train.length ? "Training" : "Validation",
              "Actual class": pt.c,
              "P(class 1)": pct(pass.prob),
              "Predicted class": +(pass.prob >= 0.5),
            }}
          />
        </div>
        <div>
          <h3>Network architecture</h3>
          <small>
            Blue − · Purple + · Wider connections have larger magnitude
          </small>
          <Topology
            w={f.w}
            values={pass.a}
            select={(a, b) => pick([a, b])}
            unit={unit}
          />
          <small>
            Select a neuron to inspect its input weights. Dropout is disabled
            during evaluation.
          </small>
          <Stats
            items={{
              Unit: label(l + 1, f.w.length) + " · " + (j + 1),
              Bias: w.at(-1)!,
              "Weighted sum + bias": pass.z[l][j],
              Activation: pass.a[l + 1][j],
            }}
          />
          <details>
            <summary>Weights and inputs</summary>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Index</th>
                    <th>Signal</th>
                    <th>Weight</th>
                    <th>Product</th>
                  </tr>
                </thead>
                <tbody>
                  {pass.a[l].map((a, i) => (
                    <tr key={i}>
                      <td>{i + 1}</td>
                      <td>{fmt(a, 5)}</td>
                      <td>{fmt(w[i], 5)}</td>
                      <td>{fmt(a * w[i], 5)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </div>
      </div>
      <div className="pair np-segment">
        <div>
          <h3>Binary cross entropy</h3>
          <small>
            <span className="purple">● Train</span> ·{" "}
            <span style={{ color: "var(--orange)" }}>● Validation</span>
          </small>
          <TrainingChart history={history} />
        </div>
        <div>
          <h3>Read the learning curves</h3>
          <p>
            Both curves measure average prediction loss without the
            regularization penalty. A falling training loss paired with a rising
            validation loss suggests overfitting. Compare smaller networks or
            try dropout.
          </p>
          <button
            disabled={!f.trace}
            onClick={() => {
              p.seek(p.i);
              inspect(!showTrace);
            }}
          >
            {showTrace ? "Close update trace" : "Trace forward and backward"}
          </button>
          {!f.trace && (
            <p>
              <small>
                Train at least one epoch to inspect its final mini-batch.
              </small>
            </p>
          )}
        </div>
      </div>
      {showTrace && f.trace && !p.playing && (
        <BatchReplay
          data={data}
          key={p.i}
          trace={f.trace}
          after={f.w}
          config={config}
        />
      )}
    </>
  );
}

function Experiment({
  config,
  provided,
}: {
  config: Settings;
  provided?: Point[];
}) {
  const data = useMemo(
    () => provided ?? generate(config.kind, 120, config.noise),
    [config, provided],
  );
  const [frames, setFrames] = useState(() =>
    trainNet(data, { ...config, epochs: 0 }),
  );
  const worker = useRef<Worker | null>(null);
  const [busy, setBusy] = useState(false),
    [error, fail] = useState("");
  useEffect(() => () => worker.current?.terminate(), []);
  function cancel() {
    worker.current?.terminate();
    worker.current = null;
    setBusy(false);
  }
  function train() {
    fail("");
    setBusy(true);
    try {
      const job = new Worker(
        new URL("../engine/train.worker.ts", import.meta.url),
        { type: "module" },
      );
      worker.current = job;
      job.onmessage = (e) => {
        if (job !== worker.current) return;
        cancel();
        if (e.data.error) {
          fail(e.data.error);
          return;
        }
        setFrames(e.data.frames);
        if (e.data.frames.length <= config.epochs)
          fail(
            "Training stopped at the last finite epoch. Try a lower learning rate.",
          );
      };
      job.onerror = () => {
        if (worker.current === job) {
          cancel();
          fail(
            "The training worker could not finish. Reload and try a smaller network.",
          );
        }
      };
      job.postMessage({ data, config });
    } catch {
      cancel();
      fail("This browser could not start the training worker.");
    }
  }
  return (
    <>
      {frames.length === 1 && (
        <div className="row">
          {busy ? (
            <button onClick={cancel}>Cancel training</button>
          ) : (
            <button className="primary" onClick={train}>
              <Play />
              Train network
            </button>
          )}
          <small>
            {busy
              ? "Fitting in a background worker…"
              : "Changing any setting reinitializes the model."}
          </small>
        </div>
      )}
      {error && <p role="alert">{error}</p>}
      <Inspector
        key={frames.length}
        frames={frames}
        config={config}
        data={data}
      />
    </>
  );
}

const presets = [
  {
    name: "Linear separation",
    config: { kind: "Linear", layers: [] },
    prompt:
      "Beginner · Predict which side of a line a point belongs to. Confirm the sigmoid output yields a straight boundary. Compare its validation accuracy with a hidden layer added.",
  },
  {
    name: "XOR",
    config: { kind: "XOR", layers: [4] },
    prompt:
      "Beginner · Distinguish matching from opposing signs. Train with four nonlinear units, then remove the layer and compare validation loss. A single line cannot separate both diagonals.",
  },
  {
    name: "Nested rings",
    config: { kind: "Circles", layers: [6, 4], noise: 0.12 },
    prompt:
      "Intermediate · Predict membership in the outer ring. Look for a closed contour. Near the overlapping radial bands a confident prediction can still be wrong.",
  },
  {
    name: "Spiral arms",
    config: {
      kind: "Spirals",
      layers: [10, 10, 6],
      epochs: 240,
      activation: "ReLU",
    },
    prompt:
      "Intermediate · Predict spiral membership. Compare the ReLU contour with Tanh at the same width. Check the innermost points for ambiguous inputs.",
  },
  {
    name: "Noisy moons",
    config: {
      kind: "Two moons",
      noise: 0.2,
      dropout: 0.2,
      l2: 0.001,
      layers: [10, 6],
    },
    prompt:
      "Advanced · Compare validation loss with and without dropout and L2. A wider training–validation gap can signal overfitting. One seed is weak evidence of generalization.",
  },
];
export default function Network({
  embedded = false,
  data,
}: {
  embedded?: boolean;
  data?: Point[];
}) {
  const [exercise, choose] = useState(-1);
  const [config, set] = useState(initial),
    [version, reset] = useState(0);
  function change(part: Partial<Settings>) {
    set({ ...config, ...part });
  }
  function size(index: number, delta: number) {
    change({
      layers: config.layers.map((n, i) => (i === index ? n + delta : n)),
    });
  }
  const lab = (
    <Panel
      title="Binary classifier"
      reset={() => {
        choose(-1);
        set(initial);
        reset((v) => v + 1);
      }}
    >
      {!data && (
        <details>
          <summary>Guided experiments</summary>
          <div className="tabs">
            {presets.map(({ name, config }, i) => (
              <button
                key={name}
                className={i === exercise ? "chosen" : ""}
                onClick={() => {
                  choose(i);
                  set({ ...initial, ...config });
                  reset((v) => v + 1);
                }}
              >
                {name}
              </button>
            ))}
          </div>
          <p>
            {presets[exercise]?.prompt ??
              "Choose a problem to load its starting configuration."}
          </p>
        </details>
      )}
      <div className="fields">
        {data ? (
          <strong>Example dataset</strong>
        ) : (
          <Select
            name="Synthetic data"
            v={config.kind}
            set={(kind) => change({ kind })}
            options={sets}
          />
        )}
        <Select
          name="Hidden activation"
          v={config.activation}
          set={(activation) => change({ activation })}
          options={["Tanh", "ReLU", "Sigmoid"]}
        />
        <Range
          name="Learning rate"
          v={config.rate}
          min={0.001}
          max={0.1}
          step={0.001}
          set={(rate) => change({ rate })}
        />
      </div>
      <div className="row np-layer">
        <strong>Hidden layers</strong>
        {config.layers.map((n, i) => (
          <span key={i}>
            <small>H{i + 1}</small>
            <button
              title={"Remove neuron from H" + (i + 1)}
              disabled={n === 1}
              onClick={() => size(i, -1)}
            >
              <Minus />
            </button>
            <code>{n}</code>
            <button
              title={"Add neuron to H" + (i + 1)}
              disabled={n === 12}
              onClick={() => size(i, 1)}
            >
              <Plus />
            </button>
          </span>
        ))}
        <button
          disabled={config.layers.length === 4}
          onClick={() => change({ layers: config.layers.concat(4) })}
        >
          Add layer
        </button>
        <button
          disabled={config.layers.length === 0}
          onClick={() => change({ layers: config.layers.slice(0, -1) })}
        >
          Remove layer
        </button>
      </div>
      <details>
        <summary>
          Training settings · {config.optimizer} · {config.epochs} epochs
        </summary>
        <div className="fields">
          <Select
            name="Optimizer"
            v={config.optimizer}
            set={(optimizer) => change({ optimizer })}
            options={["Adam", "SGD"]}
          />
          <Select
            name="Batch size"
            v={String(config.batch)}
            set={(v) => change({ batch: +v })}
            options={["1", "4", "8", "16", "32", "64", "120"]}
          />
          <Range
            name="Epochs"
            min={5}
            max={300}
            step={5}
            v={config.epochs}
            set={(epochs) => change({ epochs })}
          />
          {!data && (
            <Range
              name="Noise"
              min={0}
              max={0.35}
              step={0.01}
              v={config.noise}
              set={(noise) => change({ noise })}
            />
          )}
          <Range
            name="Training fraction"
            min={0.5}
            max={0.9}
            step={0.05}
            v={config.train}
            set={(train) => change({ train })}
          />
          <Range
            name="L2 coefficient"
            min={0}
            max={0.1}
            step={0.001}
            v={config.l2}
            set={(l2) => change({ l2 })}
          />
          <Range
            name="Dropout"
            min={0}
            max={0.6}
            step={0.05}
            v={config.dropout}
            set={(dropout) => change({ dropout })}
          />
        </div>
        <small>
          {data?.length ?? 120} seeded observations · up to four hidden layers
          of twelve units · zero hidden layers gives logistic regression.
          Batches larger than the training set use the full training set.
        </small>
      </details>
      <Experiment
        key={JSON.stringify(config) + version + JSON.stringify(data)}
        config={config}
        provided={data}
      />
    </Panel>
  );
  return embedded ? (
    lab
  ) : (
    <main className="wrap page">
      <h1>Neural Network Lab</h1>
      <p>
        Build a network, fit it on synthetic data and inspect the calculations
        behind each update.{" "}
        <Link className="purple" to="/learn/network">
          Open the lesson →
        </Link>
      </p>
      {lab}
    </main>
  );
}
