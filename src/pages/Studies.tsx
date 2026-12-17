import { useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ArrowLeft } from "lucide-react";
import { cases, title } from "../content";
import { lessons } from "../content/lessons";
import {
  caseData,
  caseContexts,
  exampleData,
  exampleInfo,
  levels,
} from "../content/examples";
import { ids, fit, silhouette } from "../algorithms/models";
import {
  split,
  fmt,
  pct,
  mean,
  metrics,
  regressionMetrics,
  type Point,
  variance,
} from "../algorithms/data";
import { Model } from "../components/Model";
import { Stats, Select } from "../components/common";
import Python from "../components/Python";
import Network from "./Network";
import { Cards } from "./Home";

export function Examples({ id }: { id: string }) {
  const [i, pick] = useState(0);
  let [name, x, z, y, goal, limit] = exampleInfo(id, i);
  let data = useMemo(() => exampleData(id, i), [id, i]);
  return (
    <>
      <Select
        name="Choose a practical problem"
        v={name}
        options={levels.map((_, j) => exampleInfo(id, j)[0])}
        set={(s) =>
          pick(levels.findIndex((_, j) => exampleInfo(id, j)[0] === s))
        }
      />
      <Walkthrough
        key={i}
        {...{ id, data, name, x, z, y, goal, limit }}
        context={levels[i] + " · Example " + (i + 1) + " of 5"}
      />
    </>
  );
}
function Result({ id, data }: { id: string; data: Point[] }) {
  const [train, test] = split(data);
  if (id === "network")
    return (
      <p>
        Use Final epoch to compare training and validation loss after fitting.{" "}
        {pct(mean(test.map((p) => p.c)))} of validation rows are positive. A
        constant negative prediction would get{" "}
        {pct(1 - mean(test.map((p) => p.c)))} accuracy. Check that the network
        improves on that rule.
      </p>
    );
  if (ids[0].includes(id)) {
    let f = fit(id, train).at(-1)!,
      actual = test.map((p) => p.y),
      measures = regressionMetrics(actual, test.map(f.predict)),
      naive = regressionMetrics(
        actual,
        test.map(() => mean(train.map((p) => p.y))),
      );
    return (
      <>
        <Stats items={measures} />
        <p>
          The model misses by {fmt(measures.MAE)} response units on average in
          absolute terms. Its RMSE is{" "}
          {measures.RMSE < naive.RMSE ? "lower than" : "at least as high as"}{" "}
          the constant training-mean baseline ({fmt(naive.RMSE)}).{" "}
          {id === "multiple" &&
            "The two slopes are " +
              fmt(f.weights![1]) +
              " and " +
              fmt(f.weights![2]) +
              "."}
        </p>
      </>
    );
  }
  if (ids[1].includes(id)) {
    let f = fit(id, train).at(-1)!,
      m = metrics(
        test.map((p) => p.c),
        test.map(f.predict),
      ),
      [tn, fp, fn, tp] = m.cells;
    return (
      <>
        <Stats
          items={{
            Accuracy: pct(m.accuracy),
            Precision: pct(m.precision),
            Recall: pct(m.recall),
            F1: pct(m.f1),
          }}
        />
        <p>
          At 0.5 the rule finds {tp} of {tp + fn} positives and raises {fp}{" "}
          false alarms among {tn + fp} negatives. Lowering the threshold can
          catch additional positives at the cost of reviewing more rows. An
          empty denominator appears as —.
        </p>
      </>
    );
  }
  let f = fit(id, data).at(-1)!;
  if (id === "pca")
    return (
      <p>
        The first axis retains {pct(f.variance!)} of the variance. Squared
        reconstruction distance averages {fmt(f.loss!)}. A small distance means
        relatively little geometric detail was lost in projection.
      </p>
    );
  let labels = f.ids!,
    nonNoise = labels.filter((x) => x >= 0);
  return (
    <>
      <Stats
        items={{
          Groups: new Set(nonNoise).size,
          Noise: data.length - nonNoise.length,
          Silhouette: silhouette(data, labels),
        }}
      />
      <p>
        Silhouette compares mean distance within a group with mean distance to
        the nearest other group. Values near 1 indicate separation, and values
        below 0 suggest possible misassignment. Noise is excluded. The score is
        undefined with fewer than two groups or only singletons.
      </p>
    </>
  );
}
type Problem = {
  data: Point[];
  id: string;
  name: string;
  x: string;
  z: string;
  y: string;
  goal: string;
  limit: string;
  context: string;
  study?: boolean;
};
function Walkthrough({
  data,
  id,
  name,
  x,
  z,
  y,
  goal,
  limit,
  context,
  study,
}: Problem) {
  let reg = ids[0].includes(id),
    cls = ids[1].includes(id) || id === "network",
    multi = id === "multiple",
    visible = cls || multi || !reg;
  let cols: [string, number[]][] = [[x, data.map((p) => p.x)]];
  if (visible) cols.push([z, data.map((p) => (multi ? p.z : p.y))]);
  if (reg || cls) cols.push([y, data.map((p) => (reg ? p.y : p.c))]);
  let [train, test] = split(data);
  let Heading: "h1" | "h2" = study ? "h1" : "h2";
  return (
    <article className="reading">
      <Heading>{name}</Heading>
      <p>{goal}</p>
      <p>{context}</p>
      <h3>Inspect the synthetic data</h3>
      <p>
        {data.length} fictional observations use dimensionless scores. Zero is a
        reference point and negative values are below that reference.{" "}
        {cls
          ? "The binary target uses 1 for " +
            y.toLowerCase() +
            " and 0 for the alternative."
          : reg
            ? "The final column is the response."
            : "There is no target label."}
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Variable</th>
              <th>Min</th>
              <th>Mean</th>
              <th>Max</th>
              <th>SD</th>
            </tr>
          </thead>
          <tbody>
            {cols.map(([s, v]) => (
              <tr key={s}>
                <td>{s}</td>
                <td>{fmt(Math.min(...v))}</td>
                <td>{fmt(mean(v))}</td>
                <td>{fmt(Math.max(...v))}</td>
                <td>{fmt(Math.sqrt(variance(v)))}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <details>
        <summary>View numerical rows</summary>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Row</th>
                {cols.map(([s]) => (
                  <th key={s}>{s}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.map((_, i) => (
                <tr key={i}>
                  <td>{i}</td>
                  {cols.map(([s, v]) => (
                    <td key={s}>{fmt(v[i], 5)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      <h3>Prepare and fit</h3>
      <p>
        All values are complete and generated in comparable units.{" "}
        {reg || cls
          ? "Use the first " +
            train.length +
            " rows for training and withhold the last " +
            test.length +
            " from fitting."
          : "Use all rows and omit any generator labels."}{" "}
        {x} maps to x{visible ? " and " + z + " to " + (multi ? "z" : "y") : ""}
        . {reg ? "The outcome maps to y." : ""}
      </p>
      <p>
        <Link to={"/learn/" + id} className="purple">
          {title[id]}
        </Link>{" "}
        · {lessons[id][0]} {lessons[id][1]}
      </p>
      {study && id === "svm" && (
        <p>Start with the linear kernel for a baseline, then switch to RBF.</p>
      )}
      {id === "network" ? (
        <Network embedded data={data} />
      ) : (
        <Model id={id} initial={data} />
      )}
      <h3>Reference result with the original settings</h3>
      <Result id={id} data={data} />
      <h3>Interpret with care</h3>
      <p>
        {limit} {lessons[id][4]} This exercise illustrates a method with
        simulated data. It cannot validate a decision about people or
        investments.
      </p>
      <Python id={id} data={data} />
    </article>
  );
}
export default function Studies() {
  let { index } = useParams(),
    i = Number(index);
  let data = useMemo(() => (cases[i] ? caseData(i) : []), [i]);
  if (!cases[i])
    return (
      <main className="wrap page">
        <h1>Case studies</h1>
        <p>
          Follow ten small experiments from a question to a measured result. All
          datasets are synthetic.
        </p>
        <Cards
          items={cases.map(([name, , , , , goal], j) => [
            name,
            "/case-studies/" + j,
            goal,
          ])}
        />
      </main>
    );
  const [name, id, x, z, y, goal, limit] = cases[i];
  return (
    <main className="wrap page study">
      <Link className="row purple mb-5" to="/case-studies">
        <ArrowLeft />
        Case studies
      </Link>
      <Walkthrough
        key={i}
        study
        {...{ id, name, x, z, y, goal, limit, data }}
        context={caseContexts[i]}
      />
      {i < 9 && (
        <Link className="btn mt-6" to={"/case-studies/" + (i + 1)}>
          Next · {cases[i + 1][0]}
        </Link>
      )}
    </main>
  );
}
