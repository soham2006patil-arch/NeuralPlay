import { mean, random } from "./data";
export const optimizers = [
  "Gradient descent",
  "SGD",
  "Mini-batch",
  "Momentum",
  "Adam",
];
export function objective(wells: boolean, x: number, z = 0) {
  return (wells ? (x * x - 0.36) ** 2 + 0.06 * x + 0.05 : x * x) + 0.5 * z * z;
}
export function slope(wells: boolean, x: number) {
  return wells ? 4 * x * (x * x - 0.36) + 0.06 : 2 * x;
}

export function optimize(
  wells: boolean,
  method: string,
  start: number,
  zStart: number,
  rate: number,
) {
  let x = start,
    z = zStart;
  const m = [0, 0],
    v = [0, 0],
    rng = random(17),
    frames = [];
  for (let i = 0; i < 40; i++) {
    const k = method === "SGD" ? 1 : method === "Mini-batch" ? 3 : 0;
    const sample = Array.from(
      { length: k },
      () => [-0.3, -0.1, 0.1, 0.3][Math.floor(rng() * 4)],
    );
    const g = [slope(wells, x) + (k ? mean(sample) : 0), z];
    const direction = g.map((d, j) => {
      if (method === "Momentum") return (m[j] = 0.9 * m[j] + d);
      if (method === "Adam") {
        m[j] = 0.9 * m[j] + 0.1 * d;
        v[j] = 0.999 * v[j] + 0.001 * d * d;
        return (
          m[j] /
          (1 - 0.9 ** (i + 1)) /
          (Math.sqrt(v[j] / (1 - 0.999 ** (i + 1))) + 1e-8)
        );
      }
      return d;
    });
    const nx = x - rate * direction[0],
      nz = z - rate * direction[1];
    const outside = Math.max(Math.abs(nx), Math.abs(nz)) > 1.25;
    frames.push({
      x,
      z,
      sample,
      g,
      direction,
      nx,
      nz,
      loss: objective(wells, x, z),
      nextLoss: objective(wells, nx, nz),
      outside,
    });
    if (outside) break;
    x = nx;
    z = nz;
  }
  return frames;
}
