export type Point = { x: number; y: number; c: number; z: number };
export const seq = <T>(n: number, fn: (i: number) => T) =>
  Array.from({ length: n }, (_, i) => fn(i));
export function random(seed = 31) {
  return () =>
    (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
}
export const sum = (a: number[]) => a.reduce((s, v) => s + v, 0);
export const mean = (a: number[]) => sum(a) / a.length;
export const variance = (a: number[]) => {
  let m = mean(a);
  return mean(a.map((x) => (x - m) ** 2));
};
export const fmt = (v: number, n = 3) =>
  Number.isFinite(v) ? String(+v.toFixed(n)) : "—";
export const pct = (v: number) =>
  Number.isFinite(v) ? fmt(v * 100, 1) + "%" : "—";
export const dist = (
  a: { x: number; y: number },
  b: { x: number; y: number },
) => Math.hypot(a.x - b.x, a.y - b.y);
export const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
export const sets = [
  "Two moons",
  "Circles",
  "XOR",
  "Linear",
  "Blobs",
  "Spirals",
  "Imbalanced",
];
export const regressSets = ["Trend", "Curve", "Wave", "Two features"];
export function generate(
  kind: string,
  n = 120,
  noise = 0.08,
  sep = 1,
  seed = 31,
): Point[] {
  const rng = random(seed),
    gauss = () => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(6.283 * rng());
  const points = seq(n, (i) => {
    let c = kind === "Imbalanced" ? +(i % 10 === 0) : i % 2,
      s = 2 * c - 1,
      t = (((Math.floor(i / 2) + 0.5) * 2) / n) * Math.PI,
      z = rng() * 2 - 1,
      x = rng() * 2 - 1,
      y = rng() * 2 - 1;
    switch (kind) {
      case "Two moons":
        x = (Math.cos(t) * -s + 0.5 * s * sep) * 0.62;
        y = (Math.sin(t) - 0.26 * sep) * -0.94 * s;
        break;
      case "Circles": {
        let r = 0.56 + 0.26 * sep * s;
        x = r * Math.cos(t * 2);
        y = r * Math.sin(t * 2);
        break;
      }
      case "Blobs":
      case "Imbalanced":
        x = 0.44 * sep * s + gauss() * 0.23;
        y = 0.32 * sep * s + gauss() * 0.25;
        break;
      case "Linear":
        y = -x * 0.63 + s * (0.14 * sep + rng() * 0.42);
        break;
      case "XOR":
        c = +(x * y > 0);
        x += Math.sign(x) * 0.1 * (sep - 1);
        y += Math.sign(y) * 0.1 * (sep - 1);
        break;
      case "Spirals":
        x = ((s * t) / 3.4) * Math.cos(t * 1.6 * sep);
        y = ((s * t) / 3.4) * Math.sin(t * 1.6 * sep);
        break;
      case "Groups":
        c = i % 3;
        x = [-0.56, 0.5, 0.05][c] * sep + 0.15 * gauss();
        y = [-0.38, -0.23, 0.57][c] * sep + 0.15 * gauss();
        break;
      case "Trend":
        y = 0.74 * x + 0.15;
        break;
      case "Curve":
        y = 1.5 * x * x - 0.65 + 0.28 * x;
        break;
      case "Wave":
        y = 0.65 * Math.sin(4 * x);
        break;
      case "Two features":
        y = 0.6 * x - 0.45 * z + 0.1;
        break;
    }
    return {
      x: x + (regressSets.includes(kind) ? 0 : noise * gauss()),
      y: y + noise * gauss(),
      z,
      c,
    };
  });
  for (let i = n - 1; i > 0; i--) {
    let j = Math.floor(rng() * (i + 1));
    [points[i], points[j]] = [points[j], points[i]];
  }
  return points;
}
export function split(data: Point[], frac = 0.8) {
  let k = Math.max(
    1,
    Math.min(data.length - 1, Math.floor(data.length * frac)),
  );
  return [data.slice(0, k), data.slice(k)];
}
export function regressionMetrics(actual: number[], pred: number[]) {
  const errors = actual.map((y, i) => y - pred[i]),
    mse = mean(errors.map((e) => e * e));
  return {
    MAE: mean(errors.map(Math.abs)),
    MSE: mse,
    RMSE: Math.sqrt(mse),
    "R²": variance(actual) ? 1 - mse / variance(actual) : NaN,
  };
}
export function metrics(actual: number[], scores: number[], threshold = 0.5) {
  let cells = [0, 0, 0, 0],
    ids = actual.map((a, i) => a * 2 + Number(scores[i] >= threshold));
  ids.forEach((i) => cells[i]++);
  let [tn, fp, fn, tp] = cells;
  return {
    cells,
    ids,
    accuracy: (tn + tp) / actual.length,
    precision: tp / (tp + fp),
    recall: tp / (tp + fn),
    f1: (2 * tp) / (2 * tp + fp + fn),
    fpr: fp / (fp + tn),
  };
}
