// Run this from the project root on a trusted local checkout. Never reads user CSV files.
import { createServer } from "vite";
import { spawnSync } from "node:child_process";

const server = await createServer({
  configFile: false,
  server: { middlewareMode: true, ws: false, hmr: false, watch: null },
  appType: "custom",
  optimizeDeps: { noDiscovery: true },
});
const programs = [];
try {
  const source = (file) => server.ssrLoadModule("/src/" + file + ".ts");
  const { title, cases } = await source("content/index");
  const { exampleData, caseData } = await source("content/examples");
  const { exercises, snippetPair } = await source(
    "content/FoundationExercises",
  );
  const { gridTrace, gridDefaults, gridPresets } =
    await source("algorithms/grid");
  const { qPython } = await source("content/pythonRL");
  const { defaultRows } = await source("content/pythonModels");
  const { trainNet, forward, defaults } = await source("algorithms/network");
  const { python } = await source("content/python");
  const { ids, fit, params, silhouette } = await source("algorithms/models");
  const { split, regressionMetrics, metrics } = await source("algorithms/data");

  function expectation(id, rows, settings = gridDefaults) {
    if (id === "q") {
      const { rewards } = gridTrace(settings);
      return {
        "First reward sum": rewards[0],
        "Last reward sum": rewards.at(-1),
      };
    }
    if (!rows && (ids.flat().includes(id) || id === "network"))
      rows = defaultRows(id);
    if (!rows) return;
    if (id === "network") {
      const last = trainNet(rows, defaults).at(-1);
      const [, test] = split(rows);
      return {
        "Test accuracy": last.accuracy,
        "First score": forward(last.w, test[0], defaults.activation).prob,
      };
    }
    if (ids[2].includes(id)) {
      const frame = fit(id, rows).at(-1);
      if (id === "pca")
        return {
          "Variance share": frame.variance,
          "Mean squared distance": frame.loss,
        };
      const score = silhouette(rows, frame.ids);
      return Number.isFinite(score) ? { Silhouette: score } : undefined;
    }
    const [train, test] = split(rows);
    const frame = fit(id, train, params, test).at(-1);
    const pred = test.map(frame.predict);
    if (ids[0].includes(id))
      return {
        "First prediction": pred[0],
        "Test MSE": regressionMetrics(
          test.map((p) => p.y),
          pred,
        ).MSE,
      };
    return {
      "Test accuracy": metrics(
        test.map((p) => p.c),
        pred,
      ).accuracy,
      "First score": pred[0],
    };
  }

  function add(id, group, data) {
    for (const library of [false, true]) {
      programs.push({
        name: id + "/" + group + "/" + (library ? "library" : "scratch"),
        code: python(id, data, library),
        expected: library ? undefined : expectation(id, data),
      });
    }
  }
  for (const id of Object.keys(title)) add(id, "lesson");
  for (const id of [...ids.flat(), "network"]) {
    for (let i = 0; i < 5; i++) add(id, "example-" + i, exampleData(id, i));
  }
  gridPresets.forEach(({ config }, i) => {
    const settings = { ...gridDefaults, ...config };
    for (const library of [false, true])
      programs.push({
        name: "q/preset-" + i + "/" + (library ? "library" : "scratch"),
        code: qPython(library, settings),
        expected: library ? undefined : expectation("q", undefined, settings),
      });
  });
  cases.forEach(([, id], i) => add(id, "case-" + i, caseData(i)));

  for (const [id, list] of Object.entries(exercises)) {
    list.forEach((ex, i) => {
      const [, start, lo, hi, step] = ex.slider;
      const values = new Set([start, lo, hi]);
      for (let x = lo; x <= hi + step / 2; x += step) values.add(+x.toFixed(8));
      for (const x of values) {
        snippetPair(ex, x).forEach((code, j) =>
          programs.push({
            name: id + "/exercise-" + i + "-" + x + "-" + j,
            code,
          }),
        );
      }
    });
  }
} finally {
  await server.close();
}

const result = spawnSync(
  process.env.PYTHON ?? "python3",
  ["scripts/check_python.py"],
  {
    input: JSON.stringify(programs),
    stdio: ["pipe", "inherit", "inherit"],
    env: { ...process.env, MPLBACKEND: "Agg", LOKY_MAX_CPU_COUNT: "1" },
  },
);
if (result.error) throw result.error;
process.exitCode = result.status ?? 1;
