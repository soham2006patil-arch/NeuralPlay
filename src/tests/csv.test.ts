import { describe, it, expect } from "vitest";
import {
  parseCsv,
  mapPoints,
  scaleData,
  defaultColumns,
  toCsv,
  correlation,
  distribution,
  quantile,
} from "../algorithms/csv";
import { generate } from "../algorithms/data";

const example =
  "x,y,c,z\n1,2,0,4\n2,8,1,8\n3,5,0,2\n4,8,0,4\n5,4,1,8\n6,16,1,1";
describe("Local CSV import", () => {
  it("maps named columns and fits normalization on training rows only", () => {
    const csv = parseCsv(example);
    const raw = mapPoints(csv, defaultColumns(csv.headers, 0), 0);
    expect(raw[1]).toEqual({ x: 2, y: 8, z: 8, c: 0 });
    const { data, divisors } = scaleData(raw, 0);
    expect(divisors).toEqual({ x: 4, y: 8, z: 8 });
    expect(data.at(-1)).toEqual({ x: 1.5, y: 2, z: 0.125, c: 0 });
    expect(mapPoints(csv, defaultColumns(csv.headers, 1), 1)[1]).toEqual({
      x: 2,
      y: 8,
      z: 0,
      c: 1,
    });
    expect(
      scaleData(mapPoints(csv, defaultColumns(csv.headers, 2), 2), 2).divisors,
    ).toEqual({ x: 6, y: 16, z: 1 });
  });
  it("never reuses y as the optional z feature", () => {
    const csv = parseCsv("x,y\n" + Array(6).fill("1,9").join("\n"));
    expect(
      mapPoints(csv, defaultColumns(csv.headers, 0), 0).every((p) => p.z === 0),
    ).toBe(true);
    expect(() => mapPoints(csv, { x: "x", y: "y", z: "y" }, 0)).toThrow(
      "distinct",
    );
    expect(() => mapPoints(csv, { x: "x", y: "y" }, 1)).toThrow("third");
  });
  it("guards CSV size, shape, headings, missing numbers and target values", () => {
    for (const invalid of [
      "",
      "x,y\n1,2",
      example.replace("x,y", "x,x"),
      example.replace("x,y", "x,"),
      example.replace("1,2,0,4", "1,2,0"),
      example.repeat(50),
      "x".repeat(300001),
    ])
      expect(() => parseCsv(invalid)).toThrow();
    for (const cell of [
      "",
      " ",
      "NaN",
      "-Infinity",
      "+1e10",
      "0x10",
      "<img>",
    ]) {
      const csv = parseCsv(example.replace("1,2,0,4", "1," + cell + ",0,4"));
      expect(() => mapPoints(csv, { x: "x", y: "y" }, 2)).toThrow("numeric");
    }
    expect(() =>
      mapPoints(parseCsv(example), { x: "x", y: "y", c: "z" }, 1),
    ).toThrow("0 or 1");
  });
  it("handles zero, constant and unused fields, plus quoted headers", () => {
    const csv = parseCsv(
      '"Input, seconds",output,comment\n' +
        Array(6).fill("0,1e-3,ok").join("\n"),
    );
    const raw = mapPoints(csv, defaultColumns(csv.headers, 0), 0);
    expect(scaleData(raw, 0).data[1]).toEqual({ x: 0, y: 1, c: 0, z: 0 });
    raw[5].y = 100;
    expect(() => scaleData(raw, 0)).toThrow("training scale");
  });
  for (const [task, name] of ["Two features", "XOR", "Groups"].entries())
    it("round trips " + name + " in original units", () => {
      const raw = generate(name, 20);
      const csv = parseCsv(toCsv(raw, task, task === 0));
      expect(csv.headers).toEqual(
        [
          ["x", "y", "z"],
          ["x", "y", "c"],
          ["x", "y"],
        ][task],
      );
      expect(mapPoints(csv, defaultColumns(csv.headers, task), task)).toEqual(
        raw.map((p) => ({
          ...p,
          c: task === 1 ? p.c : 0,
          z: task === 0 ? p.z : 0,
        })),
      );
    });
});
describe("Distribution statistics", () => {
  it("interpolates the median and quartiles and counts every bin", () => {
    const v = distribution([9, 5, 1, 3]);
    expect(v.median).toBe(4);
    expect(v.q1).toBe(2.5);
    expect(v.q3).toBe(6);
    expect(v.bins.reduce((a, b) => a + b)).toBe(4);
    expect(distribution([3, 3]).bins).toEqual([2]);
    expect(quantile([], 0.5)).toBeNaN();
  });
  it("handles perfect anticorrelation and constant features", () => {
    expect(correlation([1, 2, 3], [7, 4, 1])).toBeCloseTo(-1);
    expect(correlation([0.1, 0.1, 0.1], [1, 2, 3])).toBeNaN();
  });
});
