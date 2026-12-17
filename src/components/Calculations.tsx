import { useMemo } from "react";
import { seq, fmt, type Point } from "../algorithms/data";
import {
  fit,
  params,
  path,
  silhouette,
  type Node,
  type Snapshot,
} from "../algorithms/models";
import { Controls, usePlayback } from "./common";
import { Curve } from "./charts";

export function WeightChange({
  frame,
  next,
}: {
  frame: Snapshot;
  next?: Snapshot;
}) {
  const weights = frame.weights!;
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            <th>Term</th>
            <th>Weight</th>
            <th>Change</th>
            <th>Next</th>
          </tr>
        </thead>
        <tbody>
          {weights.map((w, i) => (
            <tr key={i}>
              <td>
                {i === 0
                  ? "Bias"
                  : i === 1
                    ? "x"
                    : (frame.terms?.[i] ?? "x^" + i)}
              </td>
              <td>{fmt(w, 5)}</td>
              <td>{next?.weights ? fmt(next.weights[i] - w, 5) : "—"}</td>
              <td>{next?.weights ? fmt(next.weights[i], 5) : "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
export function Evidence({ f, q }: { f: Snapshot; q: Point }) {
  const gauss = (x: number, m: number, v: number) =>
    Math.exp(-((x - m) ** 2) / (2 * v)) / Math.sqrt(2 * Math.PI * v);
  return (
    <div>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Class</th>
              <th>Prior</th>
              <th>f(x)</th>
              <th>f(y)</th>
              <th>Joint</th>
            </tr>
          </thead>
          <tbody>
            {f.stats!.map(([prior, a, b, c, d], i) => {
              const fx = gauss(q.x, a, b),
                fy = gauss(q.y, c, d),
                count = f.active!;
              return (
                <tr key={i}>
                  <td>{i}</td>
                  <td>{fmt(prior)}</td>
                  <td>{count > 0 ? fmt(fx, 5) : "—"}</td>
                  <td>{count > 1 ? fmt(fy, 5) : "—"}</td>
                  <td>
                    {(
                      prior *
                      (count > 0 ? fx : 1) *
                      (count > 1 ? fy : 1)
                    ).toPrecision(3)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <small>
        Multiply the prior by each included density. Divide class 1’s joint
        value by their sum to get its posterior. The solver adds logarithms to
        avoid rounding tiny products to zero.
      </small>
    </div>
  );
}
export function Elbow({ data }: { data: Point[] }) {
  const rows = useMemo(
    () =>
      seq(Math.min(data.length, 8), (i) => {
        let f = fit("kmeans", data, { ...params, k: i + 1 }).at(-1)!;
        return [f.loss!, silhouette(data, f.ids!)];
      }),
    [data],
  );
  return (
    <details>
      <summary>Elbow method · compare k from 1 to {rows.length}</summary>
      <div className="pair">
        <div>
          <Curve x0={1} values={rows.map((a) => a[0])} />
          <small>
            Inertia by k · one seeded run for each k. Look for a bend where
            additional centers buy little improvement.
          </small>
        </div>
        <table>
          <thead>
            <tr>
              <th>k</th>
              <th>Inertia</th>
              <th>Silhouette</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([loss, s], i) => (
              <tr key={i}>
                <td>{i + 1}</td>
                <td>{fmt(loss)}</td>
                <td>{fmt(s)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
export function TreeSteps({
  tree,
  q,
  data,
}: {
  tree: Node;
  q: Point;
  data: Point[];
}) {
  const route = useMemo(() => path(tree, q), [tree, q]),
    p = usePlayback(route.length - 1, route);
  const current = route[p.i];
  const rows = data.filter((a) => path(tree, a)[p.i] === current);
  const choices = useMemo(() => getCandidates(rows), [rows]);
  return (
    <details>
      <summary>Trace query decisions and candidate thresholds</summary>
      <p>
        Follow the square at ({fmt(q.x)}, {fmt(q.y)}). The current node contains{" "}
        {current.n} samples. Gini = 2 × {fmt(current.p)} × {fmt(1 - current.p)}{" "}
        = {fmt(current.g)}.
      </p>
      {current.axis ? (
        <p>
          Test {current.axis} &lt; {fmt(current.cut!)}. The query has{" "}
          {current.axis} = {fmt(q[current.axis])} so follow the{" "}
          {q[current.axis] < current.cut! ? "left" : "right"} branch. The gain
          is {fmt(current.gain!)}.
        </p>
      ) : (
        <p>The current leaf gives P(1) = {fmt(current.p)}.</p>
      )}
      <div className="row">
        {route.map((t, i) => (
          <button
            key={i}
            className={i === p.i ? "primary" : ""}
            onClick={() => p.seek(i)}
          >
            {t.axis ? t.axis + " < " + fmt(t.cut!) : "Leaf"}
          </button>
        ))}
      </div>
      <Controls p={p} unit="Depth" />
      {current.axis && (
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Feature</th>
                <th>Cut</th>
                <th>Left n</th>
                <th>Right n</th>
                <th>Gini gain</th>
              </tr>
            </thead>
            <tbody>
              {choices.map(({ axis, cut, n, impurity }, i) => (
                <tr
                  key={i}
                  className={
                    axis === current.axis && cut === current.cut ? "chosen" : ""
                  }
                >
                  <td>{axis}</td>
                  <td>{fmt(cut, 5)}</td>
                  <td>{n}</td>
                  <td>{rows.length - n}</td>
                  <td>{fmt(current.g - impurity, 5)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </details>
  );
}
function getCandidates(rows: Point[]) {
  return (["x", "y"] as const)
    .flatMap((axis) => {
      const ordered = rows.slice().sort((a, b) => a[axis] - b[axis]);
      const total = rows.reduce((a, b) => a + b.c, 0);
      let left = 0;
      return ordered.slice(1).flatMap((p, i) => {
        const n = i + 1,
          r = rows.length - n;
        left += ordered[i].c;
        const a = left / n,
          b = (total - left) / r;
        return p[axis] === ordered[i][axis]
          ? []
          : [
              {
                axis,
                cut: (p[axis] + ordered[i][axis]) / 2,
                n,
                impurity:
                  (2 * (n * a * (1 - a) + r * b * (1 - b))) / rows.length,
              },
            ];
      });
    })
    .sort((a, b) => a.impurity - b.impurity);
}
