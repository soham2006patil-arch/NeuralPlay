import { fit, type Params } from "../algorithms/models";
import { useMemo, useState } from "react";
import {
  metrics,
  pct,
  seq,
  fmt,
  mean,
  regressionMetrics,
  type Point,
} from "../algorithms/data";
import { Range, Stats } from "./common";
import { Scatter } from "./charts";
export function Evaluation({
  data,
  scores,
  reg = false,
  threshold: t,
  cut: set,
}: {
  data: Point[];
  scores: number[];
  reg?: boolean;
  threshold: number;
  cut: (n: number) => void;
}) {
  let [cell, pick] = useState(-1);
  if (reg) {
    let errors = data.map((p, i) => ({
      ...p,
      x: scores[i],
      y: p.y - scores[i],
      c: 0,
    }));
    return (
      <>
        <Stats
          items={regressionMetrics(
            data.map((p) => p.y),
            scores,
          )}
        />
        <details open>
          <summary>Residuals vs predictions</summary>
          <Scatter
            data={errors}
            axes={["ŷ", "e"]}
            limit={
              Math.max(
                0.01,
                ...errors.flatMap((p) => [Math.abs(p.x), Math.abs(p.y)]),
              ) * 1.25
            }
            render={({ y }) => (
              <path stroke="var(--accent)" d={"M0 " + y(0) + "h360"} />
            )}
          />
          <p>
            Each vertical value is actual minus predicted. MAE averages absolute
            errors. MSE averages squared errors and RMSE takes its square root.
            R² compares squared error with predicting the test mean. It is
            undefined for constant targets.
          </p>
        </details>
      </>
    );
  }
  let actual = data.map((p) => p.c),
    m = metrics(actual, scores, t),
    [tn, fp, fn, tp] = m.cells;
  let curve = [Infinity, ...new Set(scores.slice().sort((a, b) => b - a))].map(
    (v) => metrics(actual, scores, v),
  );
  let auc = curve
    .slice(1)
    .reduce(
      (s, v, i) =>
        s + ((v.fpr - curve[i].fpr) * (v.recall + curve[i].recall)) / 2,
      0,
    );
  return (
    <>
      <Range
        name="Positive threshold"
        min={0}
        max={1}
        step={0.01}
        v={t}
        set={set}
      />
      <Stats
        items={{
          Accuracy: pct(m.accuracy),
          Precision: pct(m.precision),
          Recall: pct(m.recall),
          F1: pct(m.f1),
          AUC: auc,
        }}
      />
      <div className="pair">
        <div>
          <h3>Confusion matrix</h3>
          <p>
            Rows are actual classes. Columns are predictions. Select a count to
            outline those samples.
          </p>
          <div className="grid grid-cols-2 gap-2">
            {m.cells.map((n, i) => (
              <button
                key={i}
                style={{ color: i % 3 ? "var(--red)" : "var(--green)" }}
                className={cell === i ? "chosen" : ""}
                onClick={() => pick(i === cell ? -1 : i)}
              >
                {["True −", "False +", "False −", "True +"][i]} · {n}
              </button>
            ))}
          </div>
          <p>
            Accuracy = ({tp} + {tn}) / {data.length}
            <br />
            Precision = {tp} / ({tp} + {fp})<br />
            Recall = {tp} / ({tp} + {fn})<br />
            F1 = {2 * tp} / ({2 * tp} + {fp} + {fn})
          </p>
        </div>
        <Scatter
          data={data}
          highlight={m.ids.flatMap((x, i) => (cell === x ? [i] : []))}
          limit={Math.max(
            1.25,
            ...data.flatMap((p) => [Math.abs(p.x), Math.abs(p.y) * 1.2]),
          )}
        />
      </div>
      <div className="pair">
        {[
          "ROC · false positive rate → recall",
          "Precision–recall · recall → precision",
        ].map((s, i) => (
          <div key={s}>
            <strong>{s}</strong>
            {Number.isFinite(auc) ? (
              <svg className="graph" viewBox="0 0 235 142">
                <path d="M20 10V124H220" stroke="var(--grid)" fill="none" />
                <text x="6" y="13">
                  1
                </text>
                <text x="8" y="135">
                  0
                </text>
                <text x="215" y="138">
                  1
                </text>
                <polyline
                  stroke="var(--accent)"
                  strokeWidth="2"
                  fill="none"
                  points={curve
                    .map((v) =>
                      [
                        20 + 200 * (i ? v.recall : v.fpr),
                        124 -
                          114 *
                            (i
                              ? Number.isFinite(v.precision)
                                ? v.precision
                                : 1
                              : v.recall),
                      ].join(","),
                    )
                    .join(" ")}
                />
                {(!i || isFinite(m.precision)) && (
                  <circle
                    cx={20 + 200 * (i ? m.recall : m.fpr)}
                    cy={124 - 114 * (i ? m.precision : m.recall)}
                    r="4"
                    fill="var(--orange)"
                  />
                )}
              </svg>
            ) : (
              <p>Both classes are needed for the paired curves.</p>
            )}
          </div>
        ))}
      </div>
      <small>
        — indicates a zero denominator. The precision curve starts at 1 by
        convention. Blue samples are class 0 and orange samples class 1.
      </small>
    </>
  );
}
export function CrossValidation({
  data,
  model,
  params,
}: {
  data: Point[];
  model: string;
  params: Params;
}) {
  let [folds, set] = useState(5),
    k = Math.min(data.length, folds);
  let errors = useMemo(
    () =>
      seq(k, (j) => {
        const predict = fit(
            model,
            data.filter((_, i) => i % k !== j),
            params,
          ).at(-1)!.predict,
          test = data.filter((_, i) => i % k === j);
        return regressionMetrics(
          test.map((p) => p.y),
          test.map(predict),
        ).MSE;
      }),
    [k, data, model, params],
  );
  return (
    <>
      <h3>Cross-validation</h3>
      <p>
        Use training rows only. Each fold is predicted by a separate fit run to
        its final step. Mean fold MSE is {fmt(mean(errors), 5)}.
      </p>
      <Range
        name="Folds"
        v={k}
        set={set}
        min={2}
        max={Math.min(data.length, 10)}
      />
      <Stats
        items={Object.fromEntries(
          errors.map((v, i) => ["Fold " + (i + 1) + " MSE", fmt(v, 5)]),
        )}
      />
    </>
  );
}
