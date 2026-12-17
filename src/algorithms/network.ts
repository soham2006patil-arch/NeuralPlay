import { type Point, mean, seq, random, sigmoid, split } from "./data";

export const defaults = {
  layers: [6, 4],
  rate: 0.035,
  batch: 16,
  epochs: 150,
  optimizer: "Adam",
  activation: "Tanh",
  l2: 0,
  train: 0.8,
  dropout: 0,
};
export type Config = typeof defaults;
/** [layer][unit][input], with the bias in the last input slot. */
export type Net = number[][][];
export type BatchTrace = {
  before: Net;
  sample: Point;
  mask: number[][];
  gradient: Net;
  size: number;
  step: number;
};
export type Epoch = {
  w: Net;
  loss: number;
  val: number;
  accuracy: number;
  trace?: BatchTrace;
};

function activate(t: number, fn: string) {
  return fn === "Tanh"
    ? Math.tanh(t)
    : fn === "ReLU"
      ? Math.max(0, t)
      : sigmoid(t);
}
function slope(x: number, fn: string) {
  return fn === "Tanh" ? 1 - x * x : fn === "ReLU" ? +(x > 0) : x * (1 - x);
}

export function forward(
  w: Net,
  p: Point,
  fn: string,
  drop = 0,
  rng = random(),
  mask?: number[][],
) {
  const a = [[p.x, p.y]],
    m: number[][] = [],
    z: number[][] = [];
  w.forEach((layer, l) => {
    const last = l === w.length - 1;
    m.push(
      mask?.[l] ??
        layer.map(() =>
          last || !drop ? 1 : rng() < drop ? 0 : 1 / (1 - drop),
        ),
    );
    z.push(
      layer.map((v) => {
        let t = v.at(-1)!;
        for (let i = 0; i < a[l].length; i++) t += v[i] * a[l][i];
        return t;
      }),
    );
    a.push(z[l].map((t, j) => m[l][j] * activate(t, last ? "Sigmoid" : fn)));
  });
  return { a, m, z, prob: a.at(-1)![0], logit: z.at(-1)![0] };
}
type Pass = ReturnType<typeof forward>;
// Stable even when the displayed probability rounds to exactly zero or one.
export const logLoss = (logit: number, target: number) =>
  Math.max(logit, 0) - target * logit + Math.log1p(Math.exp(-Math.abs(logit)));

function zero(w: Net) {
  return w.map((layer) => layer.map((v) => v.map(() => 0)));
}
export function backward(
  w: Net,
  pass: Pass,
  target: number,
  fn: string,
  g: Net = zero(w),
) {
  const { a, m, prob } = pass,
    delta: number[][] = [];
  let d = [prob - target];
  for (let l = w.length - 1; l >= 0; l--) {
    const prev = a[l].map(() => 0);
    delta[l] = d;
    w[l].forEach((v, j) => {
      a[l].forEach((x, i) => {
        g[l][j][i] += d[j] * x;
        prev[i] += v[i] * d[j];
      });
      g[l][j][a[l].length] += d[j];
    });
    if (l)
      d = prev.map((r, i) => {
        const mask = m[l - 1][i],
          x = mask ? a[l][i] / mask : 0;
        return r * mask * slope(x, fn);
      });
  }
  return { g, delta };
}

function validate(data: Point[], cfg: Config) {
  const {
    layers,
    activation,
    rate,
    batch,
    epochs,
    optimizer,
    l2,
    dropout,
    train,
  } = cfg;
  if (
    data.length < 2 ||
    data.length > 500 ||
    data.some(
      (p) => ![0, 1].includes(p.c) || ![p.x, p.y].every(Number.isFinite),
    )
  )
    throw Error("Provide 2–500 finite, binary labeled points.");
  if (
    layers.length > 4 ||
    layers.some((n) => !Number.isInteger(n) || n < 1 || n > 12) ||
    !Number.isInteger(epochs) ||
    epochs < 0 ||
    epochs > 300 ||
    !Number.isInteger(batch) ||
    batch < 1 ||
    batch > 500 ||
    !(
      rate > 0 &&
      rate <= 1 &&
      train > 0 &&
      train < 1 &&
      l2 >= 0 &&
      l2 <= 1 &&
      dropout >= 0 &&
      dropout <= 0.7
    ) ||
    !["Adam", "SGD"].includes(optimizer) ||
    !["Tanh", "ReLU", "Sigmoid"].includes(activation)
  )
    throw Error("Choose valid layer sizes, rates, activation and optimizer.");
}

export function trainNet(data: Point[], cfg: Config, capture = false): Epoch[] {
  validate(data, cfg);
  const { layers, activation, rate, batch, epochs, optimizer, l2, dropout } =
    cfg;
  const rng = random(87),
    [train, test] = split(data, cfg.train);
  const sizes = [2, ...layers, 1];
  const w = sizes
    .slice(1)
    .map((n, l) =>
      seq(n, () =>
        seq(sizes[l] + 1, (i) =>
          i === sizes[l] ? 0 : (rng() * 2 - 1) * Math.sqrt(6 / (sizes[l] + n)),
        ),
      ),
    );
  const first = zero(w),
    second = zero(w);
  let t = 0;
  const frame = (trace?: BatchTrace): Epoch => {
    const logits = test.map((p) => forward(w, p, activation).logit);
    return {
      w: structuredClone(w),
      loss: mean(
        train.map((p) => logLoss(forward(w, p, activation).logit, p.c)),
      ),
      val: mean(logits.map((v, i) => logLoss(v, test[i].c))),
      accuracy: mean(logits.map((v, i) => +(+(v >= 0) === test[i].c))),
      trace,
    };
  };
  const frames = [frame()];
  for (let e = 1; e <= epochs; e++) {
    for (let i = train.length - 1; i > 0; i--) {
      let j = Math.floor(rng() * (i + 1));
      [train[i], train[j]] = [train[j], train[i]];
    }
    let trace: BatchTrace | undefined;
    for (let b = 0; b < train.length; b += batch) {
      const g = zero(w),
        samples = train.slice(b, b + batch);
      for (const p of samples) {
        const pass = forward(w, p, activation, dropout, rng);
        backward(w, pass, p.c, activation, g);
        // Keep only the last update per epoch. Its mask lets replay reproduce the first sample exactly.
        if (capture && b + batch >= train.length && p === samples[0]) {
          trace = {
            before: structuredClone(w),
            sample: p,
            mask: pass.m,
            gradient: g,
            size: samples.length,
            step: t + 1,
          };
        }
      }
      t++;
      w.forEach((layer, l) =>
        layer.forEach((v, j) =>
          v.forEach((x, i) => {
            let grad = (g[l][j][i] =
              g[l][j][i] / samples.length + (i === v.length - 1 ? 0 : l2 * x));
            if (optimizer === "Adam") {
              const a = (first[l][j][i] = 0.9 * first[l][j][i] + 0.1 * grad);
              const b = (second[l][j][i] =
                0.999 * second[l][j][i] + 0.001 * grad * grad);
              grad =
                a / (1 - 0.9 ** t) / (Math.sqrt(b / (1 - 0.999 ** t)) + 1e-8);
            }
            v[i] -= rate * grad;
          }),
        ),
      );
    }
    const result = frame(trace);
    if (
      !Number.isFinite(result.loss + result.val) ||
      w.flat(2).some((x) => !Number.isFinite(x))
    )
      break;
    frames.push(result);
  }
  return frames;
}
