import {
  type Point,
  seq,
  mean,
  sum,
  random,
  sigmoid,
  variance,
  dist,
  fmt,
} from "./data";
export const groups = [
  [
    "Linear regression",
    "Multiple linear regression",
    "Polynomial regression",
    "Ridge regression",
    "Lasso regression",
  ],
  [
    "Logistic regression",
    "K-nearest neighbors",
    "Decision tree",
    "Random forest",
    "Support vector machine",
    "Naive Bayes",
  ],
  [
    "K-means",
    "Hierarchical clustering",
    "DBSCAN",
    "Principal component analysis",
  ],
];
export const ids = [
  ["linear", "multiple", "polynomial", "ridge", "lasso"],
  ["logistic", "knn", "tree", "forest", "svm", "bayes"],
  ["kmeans", "hierarchical", "dbscan", "pca"],
];
export const modelNames = Object.fromEntries(
  ids.flat().map((k, i) => [k, groups.flat()[i]]),
);
export const params = {
  rate: 0.2,
  iterations: 60,
  degree: 4,
  lambda: 0.1,
  k: 3,
  depth: 3,
  trees: 7,
  C: 2,
  kernel: "Linear",
  eps: 0.25,
  min: 4,
  link: "Average",
  component: 1,
};
export type Params = typeof params;
export type Node = {
  p: number;
  n: number;
  g: number;
  axis?: "x" | "y";
  cut?: number;
  left?: Node;
  right?: Node;
  gain?: number;
};
type Frame = {
  predict: (p: Point) => number;
  detail: string;
  op: string;
  weights?: number[];
  terms?: string[];
  loss?: number;
  val?: number;
  trees?: Node[];
  ids?: number[];
  centers?: Point[];
  next?: Point[];
  active?: number;
  core?: boolean[];
  merge?: number[];
  direction?: number[];
  margin?: (p: Point) => number;
  variance?: number;
  stats?: number[][];
};
export function neighbors(data: Point[], p: Point) {
  return data
    .map((a, i) => ({ i, d: dist(a, p), c: a.c }))
    .sort((a, b) => a.d - b.d);
}
export function path(tree: Node, p: Point): Node[] {
  return tree.axis
    ? [tree, ...path(p[tree.axis] < tree.cut! ? tree.left! : tree.right!, p)]
    : [tree];
}
function leaf(data: Point[]): Node {
  const p = mean(data.map((p) => p.c));
  return { p, n: data.length, g: 2 * p * (1 - p) };
}
function grow(
  data: Point[],
  depth: number,
  rng?: () => number,
  onSplit?: () => void,
  root = leaf(data),
) {
  if (!depth || !root.g) return root;
  let best = Infinity;
  const axes: ("x" | "y")[] = rng ? [rng() > 0.5 ? "x" : "y"] : ["x", "y"];
  for (const axis of axes) {
    const sorted = data.slice().sort((a, b) => a[axis] - b[axis]);
    let a = 0;
    for (let i = 1; i < data.length; i++) {
      a += sorted[i - 1].c;
      if (sorted[i][axis] === sorted[i - 1][axis]) continue;
      const b = data.length - i,
        u = a / i,
        v = (data.length * root.p - a) / b;
      let g = (2 * (i * u * (1 - u) + b * v * (1 - v))) / data.length;
      if (g < best) {
        best = g;
        root.axis = axis;
        root.cut = (sorted[i - 1][axis] + sorted[i][axis]) / 2;
      }
    }
  }
  if (root.axis) {
    let left = data.filter((p) => p[root.axis!] < root.cut!),
      right = data.filter((p) => p[root.axis!] >= root.cut!);
    if (!left.length || !right.length) {
      delete root.axis;
      return root;
    }
    root.left = leaf(left);
    root.right = leaf(right);
    root.gain = root.g - best;
    onSplit?.();
    grow(left, depth - 1, rng, onSplit, root.left);
    grow(right, depth - 1, rng, onSplit, root.right);
  }
  return root;
}
export function fit(
  id: string,
  data: Point[],
  o = params,
  test = data,
): Frame[] {
  if (
    !data.length ||
    data.length > 500 ||
    !test.length ||
    [...data, ...test].some(
      (p) =>
        ![p.x, p.y, p.c, p.z].every(Number.isFinite) ||
        (ids[1].includes(id) && ![0, 1].includes(p.c)),
    ) ||
    ![o.trees, o.k, o.degree, o.depth, o.min, o.component].every(
      (x) => Number.isInteger(x) && x >= 1,
    ) ||
    ![1, 2].includes(o.component) ||
    !Number.isInteger(o.iterations) ||
    !o.rate ||
    !o.C ||
    !o.eps ||
    Object.values(o).some(
      (x) => typeof x === "number" && (!Number.isFinite(x) || x < 0),
    ) ||
    o.k < 1 ||
    o.iterations > 500 ||
    o.degree > 12 ||
    o.depth > 10 ||
    o.trees > 100
  )
    throw Error("Check samples and parameter ranges.");
  let frames: Frame[] = [],
    rng = random(),
    n = data.length;
  const labels = data.map((p) => p.c),
    y = data.map((p) => p.y);
  if (ids[0].includes(id) || id === "logistic") {
    const log = id === "logistic",
      pen = ["ridge", "lasso"].includes(id) ? o.lambda : 0;
    const features = (p: Point) =>
      log
        ? [1, p.x, p.y]
        : id === "multiple"
          ? [1, p.x, p.z]
          : seq(id === "linear" ? 2 : o.degree + 1, (i) => p.x ** i);
    // The design matrix is fixed throughout training. Cache it across every gradient step.
    const design = data.map(features);
    let w = design[0].map(() => 0);
    for (let step = 0; step <= o.iterations; step++) {
      const weights = w;
      const dot = (x: number[]) => {
        let v = 0;
        for (let i = 0; i < x.length; i++) v += weights[i] * x[i];
        return v;
      };
      const predict = (p: Point) => {
        let s = dot(features(p));
        return log ? sigmoid(s) : s;
      };
      const pointLoss = (score: number, p: Point) =>
        log
          ? Math.max(0, score) -
            score * p.c +
            Math.log1p(Math.exp(-Math.abs(score)))
          : (score - p.y) ** 2;
      const g = w.map(() => 0);
      let loss = 0;
      for (let j = 0; j < n; j++) {
        const row = design[j],
          score = dot(row),
          error = log ? sigmoid(score) - labels[j] : 2 * (score - y[j]);
        for (let i = 0; i < g.length; i++) g[i] += error * row[i];
        loss += pointLoss(score, data[j]);
      }
      loss /= n;
      for (let i = 0; i < g.length; i++) g[i] /= n;
      if (!Number.isFinite(loss) || loss > 1e15) {
        if (!frames.length) throw Error("Scale inputs first.");
        frames.at(-1)!.detail += " · Diverged. Reduce the rate.";
        break;
      }
      const val =
        test === data
          ? loss
          : mean(test.map((p) => pointLoss(dot(features(p)), p)));
      frames.push({
        predict,
        weights,
        terms:
          id === "multiple" ? ["", "x", "z"] : log ? ["", "x", "y"] : undefined,
        loss,
        val,
        op: "update",
        detail:
          "Data gradient [" +
          g.map((v) => fmt(v)).join(", ") +
          "] · rate " +
          o.rate,
      });
      w = w.map((x, i) => {
        let v = x - o.rate * (g[i] + (i && id === "ridge" ? 2 * pen * x : 0));
        return i && id === "lasso"
          ? Math.sign(v) * Math.max(0, Math.abs(v) - o.rate * pen)
          : v;
      });
    }
  } else if (id === "knn") {
    for (let k = 1; k <= Math.min(o.k, n); k++)
      frames.push({
        active: k,
        op: "vote",
        detail: "Votes from the nearest " + k,
        predict: (p) =>
          mean(
            neighbors(data, p)
              .slice(0, k)
              .map((v) => v.c),
          ),
      });
  } else if (id === "tree" || id === "forest") {
    const forest = id === "forest",
      trees: Node[] = [];
    function save(ts: Node[], sample?: number[]) {
      frames.push({
        trees: ts,
        op: "split",
        predict: (p) =>
          mean(
            ts.map((t) => {
              let q = path(t, p).at(-1)!.p;
              return forest ? +(q >= 0.5) : q;
            }),
          ),
        detail: forest
          ? "Bootstrap indices · " + sample!.slice(0, 12).join(", ") + " …"
          : "Root Gini " + fmt(ts[0].g) + " · gain " + fmt(ts[0].gain ?? 0),
      });
    }
    if (forest)
      for (let i = 0; i < o.trees; i++) {
        let sample = seq(n, () => Math.floor(rng() * n));
        trees.push(
          grow(
            sample.map((i) => data[i]),
            o.depth,
            rng,
          ),
        );
        save([...trees], sample);
      }
    else {
      let root = leaf(data);
      save([structuredClone(root)]);
      grow(data, o.depth, undefined, () => save([structuredClone(root)]), root);
    }
  } else if (id === "bayes") {
    const stats = [0, 1].map((c) => {
      let a = data.filter((p) => p.c === c);
      return [
        a.length / n,
        ...(["x", "y"] as const).flatMap((k) => {
          let v = a.map((p) => p[k]);
          return a.length ? [mean(v), variance(v) + 1e-6] : [0, 1];
        }),
      ];
    });
    for (let m = 0; m <= 2; m++) {
      const predict = (p: Point) => {
        const [a, b] = stats.map(
          ([prior, ...s]) =>
            Math.log(prior) -
            0.5 *
              sum(
                [p.x, p.y]
                  .slice(0, m)
                  .map(
                    (x, i) =>
                      Math.log(2 * Math.PI * s[2 * i + 1]) +
                      (x - s[2 * i]) ** 2 / s[2 * i + 1],
                  ),
              ),
        );
        return sigmoid(b - a);
      };
      frames.push({
        predict,
        stats,
        active: m,
        op: "evidence",
        detail:
          "Prior P(1) = " +
          fmt(stats[1][0]) +
          " · " +
          ["prior only", "include x", "include x and y"][m],
      });
    }
  } else if (id === "svm") {
    // Box-constrained dual coordinate ascent with a regularized constant feature.
    let kernel = (a: Point, b: Point) =>
      1 +
      (o.kernel === "Linear"
        ? a.x * b.x + a.y * b.y
        : Math.exp(-2 * dist(a, b) ** 2));
    let gram = data.map((a) => data.map((b) => kernel(a, b))),
      alpha = labels.map(() => 0),
      s = labels.map((c) => 2 * c - 1);
    for (let t = 0; t < 30; t++) {
      alpha.forEach((v, i) => {
        alpha[i] = Math.max(
          0,
          Math.min(
            o.C,
            v +
              (1 - s[i] * sum(alpha.map((x, j) => x * s[j] * gram[i][j]))) /
                gram[i][i],
          ),
        );
      });
      let w = alpha.map((x, i) => x * s[i]),
        idx = seq(n, (i) => i).filter((i) => Math.abs(w[i]) > 1e-6);
      const margin = (p: Point) =>
        sum(idx.map((i) => w[i] * kernel(p, data[i])));
      frames.push({
        op: "update",
        margin,
        predict: (p) => sigmoid(margin(p)),
        detail:
          idx.length +
          " support vectors · score = sigmoid(margin), uncalibrated",
        ids: idx,
      });
    }
  } else if (id === "kmeans") {
    let pool = data.slice(),
      centers = seq(
        Math.min(n, o.k),
        () => pool.splice(Math.floor(rng() * pool.length), 1)[0],
      );
    for (let t = 0; t < 60; t++) {
      let current = centers;
      const predict = (p: Point) => neighbors(current, p)[0].i;
      let ids = data.map(predict);
      centers = current.map((a, i) => {
        let pts = data.filter((_, j) => ids[j] === i);
        return pts.length
          ? { ...a, x: mean(pts.map((p) => p.x)), y: mean(pts.map((p) => p.y)) }
          : a;
      });
      let delta = Math.max(...current.map((a, i) => dist(a, centers[i])));
      frames.push({
        predict,
        op: "assign",
        centers: current,
        next: centers,
        ids,
        loss: sum(data.map((p, i) => dist(p, current[ids[i]]) ** 2)),
        detail:
          "Max center shift " +
          fmt(delta, 5) +
          (delta < 1e-8 ? " · converged" : ""),
      });
      if (delta < 1e-8) break;
    }
  } else if (id === "hierarchical") {
    let clusters = data.map((_, i) => [i]),
      matrix = data.map((a) => data.map((b) => dist(a, b)));
    while (clusters.length > Math.min(o.k, n)) {
      let a = 0,
        b = 1,
        d = Infinity;
      clusters.forEach((c, i) =>
        clusters.slice(i + 1).forEach((e, j) => {
          let h = matrix[c[0]][e[0]];
          if (h < d) {
            a = i;
            b = i + j + 1;
            d = h;
          }
        }),
      );
      let u = clusters[a],
        v = clusters[b];
      for (const [k] of clusters) {
        let x = matrix[u[0]][k],
          y = matrix[v[0]][k];
        matrix[u[0]][k] = matrix[k][u[0]] =
          o.link === "Single"
            ? Math.min(x, y)
            : o.link === "Complete"
              ? Math.max(x, y)
              : (x * u.length + y * v.length) / (u.length + v.length);
      }
      clusters[a] = u.concat(v);
      clusters.splice(b, 1);
      let ids = labels.map(() => 0);
      clusters.forEach((c, i) => c.forEach((j) => (ids[j] = i)));
      frames.push({
        predict: (p) => ids[neighbors(data, p)[0].i],
        ids,
        merge: [u[0], v[0], d],
        op: "merge",
        detail: clusters.length + " clusters · linkage distance " + fmt(d),
      });
    }
    if (!frames.length)
      frames.push({
        predict: (p) => neighbors(data, p)[0].i,
        ids: seq(n, (i) => i),
        op: "merge",
        detail: "One group per point",
      });
  } else if (id === "dbscan") {
    let near = data.map((p) =>
        neighbors(data, p)
          .filter((q) => q.d <= o.eps)
          .map((q) => q.i),
      ),
      core = near.map((a) => a.length >= o.min),
      idx = labels.map(() => -2),
      c = 0;
    function save(i: number) {
      let ids = [...idx];
      frames.push({
        predict: (p) => ids[neighbors(data, p)[0].i],
        core,
        active: i,
        ids,
        op: "expand",
        detail:
          "Point " +
          i +
          " · " +
          near[i].length +
          " neighbors including itself · " +
          (core[i] ? "core" : idx[i] === -1 ? "noise" : "border"),
      });
    }
    data.forEach((_, i) => {
      if (idx[i] !== -2) return;
      if (!core[i]) {
        idx[i] = -1;
        save(i);
        return;
      }
      let q = new Set([i]);
      for (const j of q) {
        if (idx[j] >= 0) continue;
        idx[j] = c;
        save(j);
        if (core[j]) near[j].forEach((k) => q.add(k));
      }
      c++;
    });
  } else if (id === "pca") {
    let x = data.map((p) => p.x),
      a = mean(x),
      b = mean(y),
      angle =
        Math.atan2(
          2 * mean(data.map((p) => (p.x - a) * (p.y - b))),
          variance(x) - variance(y),
        ) /
          2 +
        ((o.component - 1) * Math.PI) / 2;
    let u = Math.cos(angle),
      v = Math.sin(angle),
      predict = (p: Point) => (p.x - a) * u + (p.y - b) * v,
      ev = variance(data.map(predict)),
      total = variance(x) + variance(y);
    frames = seq(21, (i) => ({
      predict,
      op: "project",
      direction: [a, b, u, v, i / 20],
      variance: ev / total,
      loss: Math.max(0, total - ev),
      detail:
        "PC" +
        o.component +
        " · variance share " +
        fmt(ev / total) +
        " · projection " +
        5 * i +
        "%",
    }));
  } else throw Error("Unknown model");
  return frames;
}
export type Snapshot = ReturnType<typeof fit>[number];
export function silhouette(data: Point[], ids: number[]) {
  let scores: number[] = [];
  const assigned = ids.filter((i) => i >= 0),
    groups = new Set(assigned).size;
  if (groups < 2 || groups === assigned.length) return NaN;
  data.forEach((p, i) => {
    if (ids[i] < 0) return;
    let by = new Map<number, number[]>();
    data.forEach((q, j) => {
      if (ids[j] >= 0 && j !== i) {
        if (!by.has(ids[j])) by.set(ids[j], []);
        by.get(ids[j])!.push(dist(p, q));
      }
    });
    let a = by.get(ids[i]);
    by.delete(ids[i]);
    if (!by.size) return;
    let b = Math.min(...Array.from(by.values()).map(mean));
    scores.push(a ? (b - mean(a)) / (Math.max(b, mean(a)) || 1) : 0);
  });
  return scores.length > 1 ? mean(scores) : NaN;
}
