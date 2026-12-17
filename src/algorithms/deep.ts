import { seq, sigmoid, sum } from "./data";

export type Activation = "ReLU" | "Sigmoid" | "Tanh" | "Softmax";
export function outputs(name: Activation, values: number[]) {
  if (name === "Softmax") {
    const max = Math.max(...values);
    const shifted = values.map((x) => Math.exp(x - max));
    const total = sum(shifted);
    return shifted.map((v) => v / total);
  }
  return values.map((v) =>
    name === "Tanh"
      ? Math.tanh(v)
      : name === "ReLU"
        ? Math.max(0, v)
        : sigmoid(v),
  );
}

export const filters: Record<string, number[]> = {
  "Vertical edge": [-1, 0, 1, -1, 0, 1, -1, 0, 1],
  "Horizontal edge": [-1, -1, -1, 0, 0, 0, 1, 1, 1],
  "Bright center": [0, -1, 0, -1, 4, -1, 0, -1, 0],
  "Mean blur": seq(9, () => 1 / 9),
};
export function convolve(input: number[], kernel: number[]) {
  // Standard neural network convention uses cross-correlation with no kernel reversal.
  const cells = seq(16, (i) => {
    const indices = seq(
      9,
      (j) => (Math.floor(i / 4) + Math.floor(j / 3)) * 6 + (i % 4) + (j % 3),
    );
    const products = indices.map((a, j) => input[a] * kernel[j]);
    return { indices, products, value: sum(products) };
  });
  const activated = cells.map((c) => Math.max(0, c.value));
  const pooled = seq(4, (i) => {
    const indices = [0, 1, 4, 5].map(
      (j) => Math.floor(i / 2) * 8 + (i % 2) * 2 + j,
    );
    return { indices, value: Math.max(...indices.map((a) => activated[a])) };
  });
  return { cells, activated, pooled };
}

export const sequence = [1, 0, -1, 0.5, 1];
export function recur(inputs: number[], wx: number, wh: number, b: number) {
  let h = 0;
  return inputs.map((x) => {
    const prev = h,
      linear = wx * x + wh * prev + b;
    h = Math.tanh(linear);
    return { x, prev, linear, h };
  });
}
