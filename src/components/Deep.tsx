import { useMemo, useState } from "react";
import { motion } from "motion/react";
import { Controls, Range, Panel, Stats, Select, usePlayback } from "./common";
import { seq, fmt, pct } from "../algorithms/data";
import {
  actions,
  directions,
  gridDefaults,
  gridPresets as exercises,
  gridTrace,
  greedyTrial,
  walls,
} from "../algorithms/grid";
import {
  type Activation,
  filters,
  outputs,
  convolve,
  recur,
  sequence,
} from "../algorithms/deep";
import { TraceCode } from "./TraceCode";
import "./deep.css";

const names: Activation[] = ["ReLU", "Sigmoid", "Tanh", "Softmax"];
function Activations() {
  const [name, select] = useState<Activation>("Sigmoid");
  const [x, setX] = useState(1),
    [b, setB] = useState(0.5),
    [c, setC] = useState(-1);
  const values = [x, b, c],
    a = outputs(name, values);
  const f = (v: number) => outputs(name, [v, b, c])[0];
  const derivative =
    name === "ReLU"
      ? x === 0
        ? NaN
        : +(x > 0)
      : name === "Tanh"
        ? 1 - a[0] ** 2
        : a[0] * (1 - a[0]);
  const soft = name === "Softmax",
    top = name === "ReLU" ? 5 : 1,
    low = name === "Tanh" ? -1 : 0;
  const sx = (v: number) => 190 + 30 * v,
    sy = (v: number) => 170 - (140 * (v - low)) / (top - low);
  return (
    <Panel
      title="Activation functions"
      reset={() => {
        select("Sigmoid");
        setX(1);
        setB(0.5);
        setC(-1);
      }}
    >
      <div className="tabs">
        {names.map((n) => (
          <button
            key={n}
            className={n === name ? "chosen" : ""}
            onClick={() => select(n)}
          >
            {n}
          </button>
        ))}
      </div>
      <div className="pair">
        <div>
          <svg
            className="graph"
            viewBox="0 0 360 204"
            aria-label="Activation as a function of input"
          >
            {seq(5, (i) => (
              <g key={i}>
                <path
                  d={"M40 " + sy(low + ((top - low) * i) / 4) + "H340"}
                  stroke="var(--border)"
                />
                <text
                  x="32"
                  textAnchor="end"
                  y={sy(low + ((top - low) * i) / 4) + 4}
                >
                  {fmt(low + ((top - low) * i) / 4, 2)}
                </text>
              </g>
            ))}
            <path d={"M40 " + sy(0) + "H340M190 30V170"} stroke="var(--grid)" />
            {[-5, -2.5, 0, 2.5, 5].map((v) => (
              <text x={sx(v)} y="187" textAnchor="middle" key={v}>
                {v}
              </text>
            ))}
            <polyline
              points={seq(201, (i) =>
                [sx(i / 20 - 5), sy(f(i / 20 - 5))].join(","),
              ).join(" ")}
              fill="none"
              stroke="var(--accent)"
              strokeWidth={2.5}
            />
            <path
              d={"M" + sx(x) + " 170V" + sy(a[0]) + "H40"}
              fill="none"
              stroke="var(--orange)"
              strokeDasharray="3 3"
            />
            {Number.isFinite(derivative) && (
              <line
                x1={sx(x - 1)}
                x2={sx(x + 1)}
                y1={sy(a[0] - derivative)}
                y2={sy(a[0] + derivative)}
                stroke="var(--blue)"
                strokeWidth={2}
              />
            )}
            <circle cx={sx(x)} cy={sy(a[0])} r="5" fill="var(--orange)" />
            <text x="40" y="16">
              {soft ? "First probability" : "Output"}
            </text>
            <text x="310" y="201">
              {soft ? "Logit 1" : "Input"}
            </text>
          </svg>
          <small>Indigo function · Blue tangent · Amber input</small>
        </div>
        <div>
          <Range
            name={soft ? "Logit 1" : "Input x"}
            v={x}
            set={setX}
            min={-5}
            max={5}
            step={0.1}
          />
          {soft && (
            <>
              <Range
                name="Logit 2"
                v={b}
                set={setB}
                min={-5}
                max={5}
                step={0.1}
              />
              <Range
                name="Logit 3"
                v={c}
                set={setC}
                min={-5}
                max={5}
                step={0.1}
              />
            </>
          )}
          <Stats
            items={
              soft
                ? {
                    "P₁": pct(a[0]),
                    "P₂": pct(a[1]),
                    "P₃": pct(a[2]),
                    "∂P₁ / ∂x₁": derivative,
                  }
                : { Output: a[0], Slope: derivative }
            }
          />
          <p>
            {
              {
                Sigmoid:
                  "A logistic unit maps x to 1 / (1 + exp(−x)). Its derivative is the output times one minus the output. Large magnitudes flatten the slope, weakening the gradient.",
                ReLU: "Keep x if it is positive and otherwise output zero. The derivative jumps from 0 to 1 and is undefined at zero, where the trainer chooses 0.",
                Tanh: "Tanh maps a signed input into (−1, 1). Its derivative equals 1 minus the squared output. Signals near zero retain a slope close to one.",
                Softmax:
                  "Exponentiate each score and divide by the sum of exponentials. Increasing the first score raises its share while lowering the others. The graph holds the other two scores fixed.",
              }[name]
            }
          </p>
        </div>
      </div>
    </Panel>
  );
}

function Matrix({
  v,
  n,
  active = [],
  selected = -1,
  set,
  label,
}: {
  v: (number | null)[];
  n: number;
  active?: number[];
  selected?: number;
  set?: (i: number) => void;
  label: string;
}) {
  return (
    <div
      className="np-matrix"
      role="group"
      aria-label={label}
      style={{ gridTemplateColumns: "repeat(" + n + ",1fr)" }}
    >
      {v.map((value, i) => {
        const text = value === null ? "·" : fmt(value, 2);
        const cls =
          (active.includes(i) ? "focal " : "") +
          (i === selected ? "selected " : "") +
          (!value ? "" : value < 0 ? "negative" : "positive");
        const desc =
          "Row " +
          (Math.floor(i / n) + 1) +
          ", column " +
          ((i % n) + 1) +
          " · " +
          text;
        return set ? (
          <button
            key={i}
            aria-label={desc}
            title="Toggle pixel"
            className={cls}
            onClick={() => set(i)}
          >
            {text}
          </button>
        ) : (
          <span key={i} title={desc} className={cls}>
            {text}
          </span>
        );
      })}
    </div>
  );
}

function pattern(name: string) {
  return seq(36, (i) =>
    Number(
      name === "Horizontal line"
        ? Math.floor(i / 6) === 2
        : name === "Cross"
          ? Math.floor(i / 6) === 2 || i % 6 === 2
          : name === "Vertical line"
            ? i % 6 === 2
            : false,
    ),
  );
}

function CNN() {
  const [input, set] = useState(() => pattern("Vertical line")),
    [filter, select] = useState("Vertical edge");
  const kernel = filters[filter];
  const result = useMemo(() => convolve(input, kernel), [input, kernel]);
  const p = usePlayback(20, result),
    s = p.i;
  const cell = result.cells[Math.min(s, 15)],
    pool = result.pooled[Math.max(0, s - 17)];
  return (
    <Panel
      title="Convolution · concept demo"
      reset={() => {
        set(pattern("Vertical line"));
        select("Vertical edge");
      }}
    >
      <div className="row">
        {["Vertical line", "Horizontal line", "Cross", "Clear"].map((a) => (
          <button key={a} onClick={() => set(pattern(a))}>
            {a}
          </button>
        ))}
        <Select
          name="Filter"
          v={filter}
          set={select}
          options={Object.keys(filters)}
        />
      </div>
      <p>
        Toggle any pixel. This fixed filter slides one cell at a time without
        padding. As in common CNN layers, the kernel keeps its orientation. The
        operation is cross-correlation.
      </p>
      <div className="np-convolution">
        <div>
          <strong>Pixels · 6 × 6</strong>
          <Matrix
            label="Editable pixel matrix"
            n={6}
            set={(i) => set(input.map((a, j) => (i === j ? 1 - a : a)))}
            v={input}
            active={s < 16 ? cell.indices : []}
          />
        </div>
        <div>
          <strong>Kernel · 3 × 3</strong>
          <Matrix label="Kernel" n={3} v={kernel} />
          {filter === "Mean blur" && <small>Each weight is 1/9.</small>}
        </div>
        <div>
          <strong>Feature map</strong>
          <Matrix
            label="Raw convolution"
            n={4}
            v={result.cells.map((c, i) => (i <= s ? c.value : null))}
            selected={s < 16 ? s : -1}
          />
        </div>
        <div>
          <strong>ReLU</strong>
          <Matrix
            label="ReLU map"
            n={4}
            v={result.activated.map((v) => (s >= 16 ? v : null))}
            active={s > 16 ? pool.indices : []}
          />
        </div>
        <div>
          <strong>Max pool</strong>
          <Matrix
            label="Pooled features"
            n={2}
            v={result.pooled.map((c, i) => (s >= 17 + i ? c.value : null))}
            selected={s - 17}
          />
        </div>
      </div>
      <Controls p={p} />
      <div className="np-calc">
        {s < 16 ? (
          <>
            <strong>
              Feature row {Math.floor(s / 4) + 1}, column {(s % 4) + 1}
            </strong>
            <p>
              Multiply each of the nine highlighted pixels by the matching
              kernel weight and add all products.
            </p>
            <code>
              {cell.indices
                .map(
                  (a, i) =>
                    input[a] +
                    " × (" +
                    (filter === "Mean blur" ? "1/9" : kernel[i]) +
                    ")",
                )
                .join(" + ")}{" "}
              = {fmt(cell.value, 5)}
            </code>
          </>
        ) : s === 16 ? (
          <>
            <strong>Apply ReLU</strong>
            <p>
              Replace every negative response by zero. This keeps positive
              matches and suppresses edges of the opposite polarity.
            </p>
          </>
        ) : (
          <>
            <strong>Pool window {s - 16} of 4</strong>
            <p>
              Reduce each non-overlapping 2 × 2 patch to its strongest
              activation.
            </p>
            <code>
              max({pool.indices.map((a) => fmt(result.activated[a])).join(", ")}
              ) = {fmt(pool.value)}
            </code>
          </>
        )}
      </div>
      <TraceCode
        id="cnn"
        op={s < 16 ? "convolve" : s === 16 ? "relu" : "pool"}
      />
    </Panel>
  );
}

function RNN() {
  const [data, set] = useState(sequence),
    [wx, setX] = useState(0.8),
    [wh, setH] = useState(0.7),
    [b, setB] = useState(0);
  const values = useMemo(() => recur(data, wx, wh, b), [data, wx, wh, b]);
  const p = usePlayback(data.length, values);
  const active = values[p.i - 1];
  return (
    <Panel
      title="Recurrent state · concept demo"
      reset={() => {
        set(sequence);
        setX(0.8);
        setH(0.7);
        setB(0);
        p.seek(0);
      }}
    >
      <p>
        Each cell reuses the same input weight, recurrent weight and bias. This
        fixed network demonstrates a forward pass. Set the recurrent weight to
        zero to erase earlier context.
      </p>
      <div className="fields">
        <Range
          name="Input weight"
          min={-2}
          max={2}
          step={0.1}
          v={wx}
          set={setX}
        />
        <Range
          name="Recurrent weight"
          min={-2}
          max={2}
          step={0.1}
          v={wh}
          set={setH}
        />
        <Range name="Bias" min={-1} max={1} step={0.1} v={b} set={setB} />
      </div>
      <div className="np-rnn">
        {values.map((v, i) => (
          <div
            key={i}
            className={i === p.i - 1 ? "current" : i < p.i ? "seen" : ""}
          >
            <strong>x{i + 1}</strong>
            <select
              aria-label={"Input " + (i + 1)}
              value={v.x}
              onChange={(e) =>
                set(data.map((x, j) => (i === j ? Number(e.target.value) : x)))
              }
            >
              {[-1, -0.5, 0, 0.5, 1].map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
            <span>↓</span>
            <div>
              <strong>h{i + 1}</strong>
              <code>{i < p.i ? fmt(v.h) : "·"}</code>
            </div>
          </div>
        ))}
      </div>
      <Controls p={p} />
      <div className="np-calc">
        {active ? (
          <>
            <strong>State at time {p.i}</strong>
            <p>
              Blend the current input with the previous state, add the bias and
              apply tanh.
            </p>
            <code>
              tanh({wx} × {active.x} + {wh} × {fmt(active.prev, 5)} + {b}) =
              tanh({fmt(active.linear, 5)}) = {fmt(active.h, 5)}
            </code>
          </>
        ) : (
          <>
            <strong>Start with h₀ = 0</strong>
            <p>
              Each state h stores a single number between −1 and 1. Choose Play
              to propagate the inputs in order.
            </p>
          </>
        )}
      </div>
      <TraceCode id="rnn" op="forward" />
    </Panel>
  );
}

function RewardPlot({ rewards }: { rewards: number[] }) {
  const lo = Math.min(-1, ...rewards),
    hi = Math.max(1, ...rewards);
  const x = (i: number) => 36 + (i * 268) / (rewards.length - 1 || 1),
    y = (v: number) => 117 - ((v - lo) * 99) / (hi - lo);
  return (
    <svg
      className="graph"
      viewBox="0 0 320 150"
      aria-label="Reward per completed episode"
    >
      {[lo, 0, hi].map((v) => (
        <g key={v}>
          <path d={"M36 " + y(v) + "H304"} stroke="var(--border)" />
          <text x="32" y={y(v) + 4} textAnchor="end">
            {fmt(v, 1)}
          </text>
        </g>
      ))}
      <polyline
        points={rewards.map((v, i) => [x(i), y(v)].join(",")).join(" ")}
        fill="none"
        stroke="var(--accent)"
        strokeWidth={2}
      />
      {rewards.map((v, i) => (
        <circle
          key={i}
          cx={x(i)}
          cy={y(v)}
          r="2.5"
          fill={v >= 0 ? "var(--green)" : "var(--red)"}
        >
          <title>
            Episode {i + 1} · {fmt(v, 1)}
          </title>
        </circle>
      ))}
      <text x="36" y="138">
        1
      </text>
      <text x="140" y="138">
        Episode
      </text>
      {rewards.length > 1 && (
        <text x="304" y="138" textAnchor="end">
          {rewards.length}
        </text>
      )}
    </svg>
  );
}

function Grid() {
  const [exercise, choose] = useState(-1);
  const [settings, set] = useState(gridDefaults);
  const { alpha, gamma, epsilon, episodes } = settings;
  const trace = useMemo(() => gridTrace(settings), [settings]);
  const { frames, starts, rewards } = trace;
  const p = usePlayback(frames.length - 1, trace, 0, 240);
  const f = frames[p.i],
    end = f.done || f.move === 80,
    complete = f.episode - 1 + Number(end);
  const history = frames.slice(starts[f.episode - 1], p.i + 1);
  const [inspect, pick] = useState<number>();
  const row = inspect ?? f.from;
  const trial = greedyTrial(f.q);
  const episodeEnd = (i: number) => (starts[i] ?? frames.length) - 1;
  return (
    <Panel
      title="Q-learning · grid world"
      reset={() => {
        set({ ...gridDefaults });
        pick(undefined);
        choose(-1);
      }}
    >
      <details>
        <summary>Guided experiments</summary>
        <div className="tabs">
          {exercises.map(({ title, config }, i) => (
            <button
              className={i === exercise ? "chosen" : ""}
              key={title}
              onClick={() => {
                choose(i);
                pick(undefined);
                set({ ...gridDefaults, ...config });
              }}
            >
              {title}
            </button>
          ))}
        </div>
        <p>
          {exercises[exercise]?.prompt ??
            "Choose an exercise to replay the same environment under different learning rules."}
        </p>
      </details>
      <div className="fields">
        <Range
          name="Learning rate α"
          min={0.05}
          max={1}
          step={0.05}
          v={alpha}
          set={(alpha) => set({ ...settings, alpha })}
        />
        <Range
          name="Discount γ"
          min={0}
          max={1}
          step={0.05}
          v={gamma}
          set={(gamma) => set({ ...settings, gamma })}
        />
        <Range
          name="Exploration ε"
          min={0}
          max={1}
          step={0.05}
          v={epsilon}
          set={(epsilon) => set({ ...settings, epsilon })}
        />
      </div>
      <p>
        Start at 0 and reach 24. A move costs 0.1. Hitting a wall or edge costs
        1 and leaves the agent in place. Reaching the goal earns 10 and ends the
        episode. Each episode has an 80-move limit.
      </p>
      <div className="pair">
        <div>
          <div className="np-grid">
            {f.q.map((values, i) => {
              const best = Math.max(...values),
                choices = values
                  .map((v, j) => (v === best ? actions[j] : ""))
                  .join("");
              const wall = walls.includes(i);
              return (
                <button
                  key={i}
                  disabled={wall}
                  className={
                    wall
                      ? "wall"
                      : i === 24
                        ? "goal"
                        : i === row
                          ? "chosen"
                          : ""
                  }
                  title={wall ? "Wall" : "Inspect state " + i}
                  onClick={() => pick(i === inspect ? undefined : i)}
                >
                  <small>{i}</small>
                  <strong>
                    {wall
                      ? "×"
                      : i === 24
                        ? "★"
                        : choices.length === 4
                          ? "·"
                          : choices}
                  </strong>
                </button>
              );
            })}
            <motion.span
              aria-label={"Agent at " + f.to}
              transition={{
                duration: p.playing ? Math.min(0.2, 0.19 / p.speed) : 0,
              }}
              animate={{
                left: (f.to % 5) * 20 + "%",
                top: Math.floor(f.to / 5) * 20 + "%",
              }}
            >
              ●
            </motion.span>
          </div>
          <small>
            ● Agent · × Wall · ★ Goal · Arrows show the best learned actions.
            Dots mark a four-way tie.
          </small>
        </div>
        <div>
          <h3>
            Episode {f.episode} of {episodes}
          </h3>
          <Stats
            items={{
              Move: f.move,
              State: f.to,
              Reward: fmt(f.reward),
              "Episode total": fmt(f.total),
            }}
          />
          {p.i === 0 ? (
            <p>
              The table begins at zero. The agent chooses a random action with
              probability {pct(epsilon)}. Otherwise it takes a highest-valued
              action, breaking ties at random.
            </p>
          ) : (
            <>
              <p>
                {f.explore
                  ? "Explore · random action"
                  : "Exploit · highest current Q"}{" "}
                · {directions[f.action]} {actions[f.action]} from {f.from} to{" "}
                {f.to}.{" "}
                {f.done
                  ? "Goal reached. Future value is zero."
                  : end
                    ? "Step limit reached. This is a time cutoff, so the update still uses the next state value."
                    : f.from === f.to
                      ? "The move was blocked."
                      : ""}
              </p>
              <div className="np-calc">
                <strong>
                  Q({f.from}, {actions[f.action]})
                </strong>
                <p>
                  Old value + α × (reward + γ × best next value − old value)
                </p>
                <code>
                  {fmt(f.old, 4)} + {alpha} × ({f.reward} + {gamma} ×{" "}
                  {fmt(f.bestNext, 4)} − {fmt(f.old, 4)}) ≈ {fmt(f.updated, 4)}
                </code>
              </div>
            </>
          )}
        </div>
      </div>
      <Controls p={p} />
      <div className="row">
        <button
          disabled={f.episode === 1}
          onClick={() => p.seek(starts[f.episode - 2])}
        >
          Previous episode
        </button>
        <button
          disabled={p.i === p.last}
          onClick={() => p.seek(episodeEnd(f.episode + Number(end)))}
        >
          Finish episode
        </button>
        <button disabled={p.i === p.last} onClick={() => p.seek(p.last)}>
          Finish training
        </button>
      </div>
      <details>
        <summary>Test the current greedy policy</summary>
        <p>
          Start from 0 without updating values or exploring. Break ties in the
          order up, right, down, left. A repeated state means the route is stuck
          in a cycle.
        </p>
        <code>{trial.path.join(" → ")}</code>
        <Stats
          items={{
            Outcome: trial.done ? "Goal reached" : "Loop detected",
            Moves: trial.path.length - 1,
            "Reward before stopping": fmt(trial.total),
          }}
        />
        <small>
          A successful eight-move run is optimal in this fixed grid. The same
          policy can fail if the obstacles move.
        </small>
      </details>
      <TraceCode id="q" op="update" grid={settings} />
      <div className="pair mt-5">
        <div>
          <div className="bar">
            <h3>Q-table</h3>
            {inspect !== undefined && (
              <button onClick={() => pick(undefined)}>Follow agent</button>
            )}
          </div>
          <small>
            Select a cell in the world to inspect its values. The amber cell
            marks the action updated on this move.
          </small>
          <Stats
            items={Object.fromEntries(
              f.q[row].map((v, i) => [row + " " + actions[i], fmt(v, 4)]),
            )}
          />
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>State</th>
                  {directions.map((d) => (
                    <th key={d}>{d}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {f.q.map(
                  (values, i) =>
                    !walls.includes(i) && (
                      <tr key={i} className={i === row ? "chosen" : ""}>
                        <td>{i}</td>
                        {values.map((v, j) => (
                          <td
                            key={j}
                            className={
                              i === f.from && j === f.action ? "np-update" : ""
                            }
                          >
                            {fmt(v, 3)}
                          </td>
                        ))}
                      </tr>
                    ),
                )}
              </tbody>
            </table>
          </div>
        </div>
        <div>
          <h3>Episode rewards</h3>
          {complete ? (
            <RewardPlot rewards={rewards.slice(0, complete)} />
          ) : (
            <p>The first point appears after one completed episode.</p>
          )}
          <h3>Movement history</h3>
          <small>Current episode · most recent first</small>
          {history.length ? (
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Move</th>
                    <th>Path</th>
                    <th>Choice</th>
                    <th>Reward</th>
                  </tr>
                </thead>
                <tbody>
                  {history.reverse().map((h) => (
                    <tr key={h.move}>
                      <td>{h.move}</td>
                      <td>
                        {h.from} {actions[h.action]} {h.to}
                      </td>
                      <td>{h.explore ? "Explore" : "Exploit"}</td>
                      <td>{h.reward}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p>Press Play or Next step to begin.</p>
          )}
        </div>
      </div>
    </Panel>
  );
}

const practice: Record<string, string[]> = {
  activation: [
    "Set the sigmoid input to zero. The probability is 0.5 and its slope is 0.25.",
    "At sigmoid input 5 the slope is under 0.01. Compare how much a 0.1 input change moves the output near 0 and 5.",
    "ReLU returns zero for −2. Move through zero to see why its derivative is undefined at the corner.",
    "Compare Tanh at −1 and 1. The values have opposite signs and equal slopes.",
    "Use Softmax with all scores zero. Each probability is one third. Adding 2 to every score leaves the shares unchanged.",
  ],
  cnn: [
    "Reset and evaluate the top-left window. Its right column contains three bright pixels, so the raw response is 3.",
    "Step twice. The line reaches the negative side of the kernel and the output becomes −3.",
    "Select Horizontal edge on the vertical line. Identical pixel rows cancel and every response is zero.",
    "Switch the drawing to Horizontal line. The first row of the matching feature map contains four values of 3.",
    "Select Mean blur on a vertical line. Each window containing the line sums three ninths. Inspect the pooled output to see which positions lose location detail.",
  ],
  rnn: [
    "Reset and step once. The first state is tanh(0.8), about 0.664.",
    "Step again. The input is zero but the recurrent term preserves a positive state of roughly 0.434.",
    "Set recurrent weight to zero. The second state drops to zero and depends only on the current input and bias.",
    "With recurrence off, set the bias to 1. The second state becomes tanh(1), about 0.762.",
    "Reset and flip the first input from 1 to −1. Compare the final states. Information from the first input passes through four recurrent multiplications and repeated nonlinear squashing.",
  ],
};
export default function Deep({ id }: { id: string }) {
  return (
    <>
      <Demo id={id} />
      {practice[id] && (
        <details className="box">
          <summary>Five worked exercises</summary>
          <ol className="list-decimal pl-6">
            {practice[id].map((v) => (
              <li className="mt-3" key={v}>
                {v}
              </li>
            ))}
          </ol>
        </details>
      )}
    </>
  );
}
function Demo({ id }: { id: string }) {
  if (id === "activation") return <Activations />;
  if (id === "cnn") return <CNN />;
  if (id === "rnn") return <RNN />;
  return <Grid />;
}
