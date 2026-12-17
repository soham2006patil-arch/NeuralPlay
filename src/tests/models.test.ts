import { describe, it, expect } from "vitest";
import {
  generate,
  metrics,
  regressionMetrics,
  split,
  type Point,
} from "../algorithms/data";
import {
  fit,
  ids,
  params,
  neighbors,
  silhouette,
  path,
} from "../algorithms/models";
import { trainNet, defaults } from "../algorithms/network";
import { lessons } from "../content/lessons";
import { title, curriculum } from "../content";
import { exampleData } from "../content/examples";
import demo from "../content/demo.json";
import katex from "katex";
const p = (x: number, y: number, c = 0, z = 0): Point => ({ x, y, c, z });
const line = [p(-1, -1), p(0, 1), p(1, 3)];
const points = [p(-2, 0), p(-1, 0), p(1, 0, 1), p(2, 0, 1)];
describe("regression", () => {
  it("derives intercept and slope updates from the MSE gradient", () => {
    let frames = fit("linear", [p(1, 3), p(2, 5)], {
      ...params,
      rate: 0.1,
      iterations: 1,
    });
    expect(frames[0].loss).toBe(17);
    expect(frames[1].weights).toEqual([0.8, 1.3]);
    expect(frames[1].loss).toBeCloseTo(1.685);
  });
  it("recovers 2x+1", () => {
    let f = fit("linear", line).at(-1)!;
    expect(f.weights![0]).toBeCloseTo(1, 5);
    expect(f.weights![1]).toBeCloseTo(2, 5);
    expect(f.predict(p(0.5, 0))).toBeCloseTo(2, 5);
  });
  it("estimates partial slopes independently", () => {
    const d = [p(-1, 2, 0, -1), p(-1, -4, 0, 1), p(1, 6, 0, -1), p(1, 0, 0, 1)];
    let w = fit("multiple", d).at(-1)!.weights!;
    [1, 2, -3].forEach((v, i) => expect(w[i]).toBeCloseTo(v, 5));
  });
  it("recovers a quadratic and penalizes coefficients except intercept", () => {
    let w = fit("polynomial", [p(-1, 1), p(0, 0), p(1, 1)], {
      ...params,
      iterations: 200,
      degree: 2,
    }).at(-1)!.weights!;
    expect(w[2]).toBeCloseTo(1, 4);
    const o = { ...params, degree: 1, lambda: 1 };
    const ridge = fit("ridge", line, o).at(-1)!.weights!;
    expect(ridge[0]).toBeCloseTo(1);
    expect(ridge[1]).toBeCloseTo(0.8);
    expect(fit("lasso", line, { ...o, lambda: 3 }).at(-1)!.weights![1]).toBe(0);
  });
  it("does not crash with singular columns or divergent updates", () => {
    const constant = Array(5).fill(p(0, 4));
    expect(fit("multiple", constant).at(-1)!.predict(p(0, 1))).toBeCloseTo(4);
    expect(fit("linear", [p(99, 1), p(100, 2)]).at(-1)!.detail).toContain(
      "Diverged",
    );
  });
});
describe("classification", () => {
  it("evaluates the initial sigmoid and cross-entropy and fits a positive slope", () => {
    const a = fit("logistic", points);
    expect(a[0].predict(points[0])).toBe(0.5);
    expect(a[0].loss).toBeCloseTo(Math.log(2));
    expect(a[1].weights![1]).toBeCloseTo(0.15);
    expect(a.at(-1)!.predict(points[2])).toBeGreaterThan(0.5);
  });
  it("sorts 3-4-5 distances and counts KNN votes", () => {
    const d = [p(3, 4, 1), p(1, 0), p(0, 2, 1)],
      q = p(0, 0);
    expect(neighbors(d, q).map((a) => a.d)).toEqual([1, 2, 5]);
    expect(fit("knn", d).map((f) => f.predict(q))).toEqual([0, 0.5, 2 / 3]);
  });
  it("makes a pure Gini split and preserves earlier nodes", () => {
    const [start, end] = fit("tree", points),
      root = end.trees![0];
    expect(start.trees![0].axis).toBeUndefined();
    expect(root).toMatchObject({ axis: "x", cut: 0, g: 0.5, gain: 0.5 });
    expect(path(root, points[1]).map((n) => n.p)).toEqual([0.5, 0]);
  });
  it("replays bootstrap votes deterministically", () => {
    const t = fit("forest", points);
    expect(t.at(-1)!.trees!.length).toBe(params.trees);
    expect(t.map((x) => x.detail)).toEqual(
      fit("forest", points).map((x) => x.detail),
    );
  });
  it("fits both a linear margin and a nonlinear XOR boundary", () => {
    for (const f of [fit("svm", points).at(-1)!])
      expect(points.map((a) => +(f.predict(a) >= 0.5))).toEqual([0, 0, 1, 1]);
    const xor = [p(1, 1, 1), p(-1, 1), p(1, -1), p(-1, -1, 1)];
    const f = fit("svm", xor, { ...params, kernel: "RBF" }).at(-1)!;
    expect(xor.map((a) => Math.sign(f.margin!(a)))).toEqual([1, -1, -1, 1]);
  });
  it("updates Bayes evidence, handles equal likelihoods and one-class fitting", () => {
    let f = fit("bayes", points);
    expect(f[2].predict(p(0, 0))).toBeCloseTo(0.5);
    expect(f[1].predict(p(1, 0))).toBeGreaterThan(0.9);
    expect(fit("bayes", line).at(-1)!.predict(p(0, 0))).toBe(0);
  });
});
describe("unsupervised learning", () => {
  it("matches means, inertia and monotone descent", () => {
    const a = fit("kmeans", points, { ...params, k: 2 });
    expect(
      a
        .at(-1)!
        .centers!.map((v) => v.x)
        .sort((v, w) => v - w),
    ).toEqual([-1.5, 1.5]);
    expect(a.at(-1)!.loss).toBe(1);
    a.slice(1).forEach((f, i) =>
      expect(f.loss!).toBeLessThanOrEqual(a[i].loss!),
    );
  });
  it("uses mean, complete or single linkage with correct heights", () => {
    for (const [i, link] of ["Single", "Average", "Complete"].entries()) {
      const t = fit("hierarchical", [p(0, 0), p(2, 0), p(7, 0)], {
        ...params,
        k: 1,
        link,
      });
      expect(t.map((f) => f.merge![2])).toEqual([2, i + 5]);
    }
  });
  it("counts self, expands border, and marks noise", () => {
    const f = fit("dbscan", [p(0, 0), p(0.1, 0), p(0.2, 0), p(2, 0)], {
      ...params,
      eps: 0.11,
      min: 3,
    }).at(-1)!;
    expect(f.ids).toEqual([0, 0, 0, -1]);
    expect(f.core).toEqual([false, true, false, false]);
  });
  it("finds a diagonal principal direction with no reconstruction loss", () => {
    const f = fit("pca", [p(1, 1), p(3, 3)]).at(-1)!;
    expect(f.predict(p(3, 3))).toBeCloseTo(Math.SQRT2);
    expect(f.loss).toBeCloseTo(0);
    expect(f.variance).toBeCloseTo(1);
    expect(fit("pca", [p(0, 0), p(0, 0)])[0].variance).toBeNaN();
  });
  it("excludes noise, withholds undefined silhouette", () => {
    expect(silhouette(points, [0, 0, 1, 1])).toBeCloseTo(
      (1 - 1 / 3.5 + 1 - 1 / 2.5) / 2,
    );
    expect(silhouette(points, [-1, -1, 1, 1])).toBeNaN();
    expect(silhouette(points, [0, 1, 2, 3])).toBeNaN();
  });
});
it("computes metrics by hand including undefined cases", () => {
  expect(metrics([0, 0, 1, 1], [0, 0.5, 0.25, 0.8])).toMatchObject({
    cells: [1, 1, 1, 1],
    f1: 0.5,
    accuracy: 0.5,
    precision: 0.5,
    recall: 0.5,
  });
  expect(metrics([1], [0.2]).precision).toBeNaN();
  expect(regressionMetrics([2, 4], [1, 4])).toMatchObject({
    MAE: 0.5,
    MSE: 0.5,
    RMSE: Math.sqrt(0.5),
    "R²": 0.5,
  });
  expect(regressionMetrics([1, 1], [1, 1])["R²"]).toBeNaN();
});
it("rejects missing, non-finite or invalid inputs", () => {
  for (const data of [[], [p(NaN, 0)], [p(0, Infinity)]])
    expect(() => fit("linear", data)).toThrow();
  for (const o of [
    { rate: -1 },
    { k: 0 },
    { trees: 0 },
    { iterations: Infinity },
    { min: 0 },
    { degree: 2.5 },
  ])
    expect(() => fit("forest", points, { ...params, ...o })).toThrow();
});
it("reproduces all homepage snapshots from the actual training routine", () => {
  let result = trainNet(generate("Two moons", 110, 0.072), {
    ...defaults,
    epochs: 100,
  });
  expect(
    JSON.parse(
      JSON.stringify(result, (_, v) =>
        typeof v === "number" ? +v.toFixed(8) : v,
      ),
    ),
  ).toEqual(demo);
});
it("covers every registered lesson and renders every equation", () => {
  expect(curriculum.flat().sort()).toEqual(Object.keys(lessons).sort());
  Object.entries(lessons).forEach(([key, t]) => {
    expect(title[key]).toBeTruthy();
    expect(katex.renderToString(t[2])).toContain("katex");
  });
});
it.each(ids.flat())("has five solvable datasets for %s", (id) => {
  for (let i = 0; i < 5; i++) {
    let d = exampleData(id, i),
      [train, test] = split(d);
    let f = fit(id, ids[2].includes(id) ? d : train).at(-1)!;
    expect(test.map(f.predict).every(Number.isFinite)).toBe(true);
  }
});
