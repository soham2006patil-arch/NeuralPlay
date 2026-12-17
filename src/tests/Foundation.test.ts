import { describe, expect, it } from "vitest";
import katex from "katex";
import { exercises, snippetPair } from "../content/FoundationExercises";
import { foundationTopics } from "../content/FoundationTopics";
import {
  optimize,
  optimizers,
  slope,
  objective,
} from "../algorithms/FoundationDescent";

describe("Mathematical foundations and preprocessing", () => {
  for (const [id, names] of Object.entries(foundationTopics)) {
    it(
      "renders valid math and finite output over every " + id + " input",
      () => {
        expect(exercises[id].length).toBe(names.length);
        for (const ex of exercises[id]) {
          const [, , min, max, step] = ex.slider;
          expect(katex.renderToString(ex.formula)).toContain("katex");
          for (let i = 0; i <= Math.round((max - min) / step); i++) {
            const x = +(min + i * step).toFixed(8);
            const [value, description, a, b] = ex.calc(x);
            expect(Number.isFinite(value)).toBe(true);
            expect(description).not.toMatch(/NaN|Infinity|undefined/);
            if (a) expect(b?.length).toBe(a.length);
            for (const code of snippetPair(ex, x))
              expect(code).toContain("print");
          }
        }
      },
    );
  }
  it("agrees with hand calculations", () => {
    expect(exercises.algebra[4].calc(3)[0]).toBe(7);
    expect(exercises.algebra[6].calc(2)[0]).toBe(14);
    expect(exercises.probability[3].calc(0.1)[0]).toBeCloseTo(0.5);
    expect(exercises.probability[9].calc(0)[0]).toBeCloseTo(0.6 ** 8);
    expect(exercises.statistics[3].calc(4)[0]).toBeCloseTo(Math.sqrt(2));
    expect(exercises.calculus[4].calc(2)[0]).toBe(20);
    expect(exercises.scale[1].calc(5)[0]).toBeCloseTo(0.5);
    expect(exercises.prepare[4].calc(10)[0]).toBe(4);
    expect(exercises.split[1].calc(8)[0]).toBeCloseTo(1.5);
  });
  it("matches finite differences and handles overshoot", () => {
    for (const wells of [true, false]) {
      for (const x of [-0.7, 0, 0.5]) {
        const h = 1e-6;
        expect(slope(wells, x)).toBeCloseTo(
          (objective(wells, x + h) - objective(wells, x - h)) / (2 * h),
          6,
        );
      }
    }
    const trace = optimize(false, "Gradient descent", 0.8, 0.6, 0.2);
    expect(trace[0].loss).toBeCloseTo(0.82);
    expect(trace[0].nx).toBeCloseTo(0.48);
    expect(trace[0].nz).toBeCloseTo(0.48);
    expect(trace[0].nextLoss).toBeCloseTo(0.3456);
    expect(trace.at(-1)!.loss).toBeLessThan(1e-6);
    expect(optimize(false, "Gradient descent", 0.8, 0, 0.6)[0].nx).toBeLessThan(
      0,
    );
    expect(
      optimize(false, "Gradient descent", 0.8, 0, 1.1).at(-1)!.outside,
    ).toBe(true);
  });
  it("replays deterministic stochastic and adaptive optimizers", () => {
    for (const method of optimizers)
      expect(optimize(true, method, 0.8, 0.6, 0.1)).toEqual(
        optimize(true, method, 0.8, 0.6, 0.1),
      );
    expect(optimize(false, "Adam", 0.8, 0.6, 0.1)[0].nx).toBeCloseTo(0.7);
  });
});
