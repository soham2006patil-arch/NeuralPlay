import { it, expect } from "vitest";
import { generate } from "../algorithms/data";
import { fit, ids } from "../algorithms/models";
import { curriculum } from "../content";
import { python, pythonNotes } from "../content/python";
import { caseData } from "../content/examples";

it("supplies distinct, downloadable scratch and library scripts for each lesson", () => {
  for (const id of curriculum.flat()) {
    const scratch = python(id);
    const library = python(id, undefined, true);
    expect(scratch.slice(scratch.indexOf("\n"))).not.toBe(
      library.slice(library.indexOf("\n")),
    );
    expect(pythonNotes[id].length).toBeGreaterThan(40);
    for (const source of [scratch, library]) {
      expect(source).toContain("print(");
      expect(source).not.toMatch(/undefined|\$\{|`/);
    }
  }
});

it("links the semantic operations in classical model traces to source lines", () => {
  const points = generate("Blobs", 16);
  for (const id of ids.flat()) {
    const ops = new Set(fit(id, points).map((frame) => frame.op));
    const source = python(id);
    for (const op of ops) expect(source).toContain("[" + op + "]");
  }
});

it("embeds the supplied model rows with the correct target column and order", () => {
  const data = caseData(1);
  const { x, y, z } = data[0];
  const code = python("multiple", data);
  expect(code).toContain("[" + [x, z, y].join(", ") + "],");
  expect(code.split("rows = np.array([")[1].match(/\n    \[/g)?.length).toBe(
    data.length,
  );
});
