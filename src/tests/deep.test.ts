import { describe, it, expect } from "vitest";
import { generate, sigmoid } from "../algorithms/data";
import {
  gridDefaults,
  gridTrace,
  greedyTrial,
  qUpdate,
  transition,
  walls,
} from "../algorithms/grid";
import {
  convolve,
  outputs,
  filters,
  recur,
  sequence,
} from "../algorithms/deep";
import {
  forward,
  backward,
  logLoss,
  trainNet,
  defaults,
} from "../algorithms/network";

const point = { x: 0.3, y: -0.8, z: 0, c: 1 };
const data = generate("Two moons", 120, 0.08);
describe("Dense network math", () => {
  it("preserves all dimensions including biases and one sigmoid output", () => {
    const [initial] = trainNet(data, {
      ...defaults,
      layers: [3, 2],
      epochs: 0,
    });
    expect(initial.w.map((layer) => layer.map((a) => a.length))).toEqual([
      [3, 3, 3],
      [4, 4],
      [3],
    ]);
    const pass = forward(initial.w, point, "Tanh");
    expect(pass.a.map((v) => v.length)).toEqual([2, 3, 2, 1]);
    expect(pass.prob).toBeGreaterThan(0);
    expect(pass.prob).toBeLessThan(1);
  });
  it("checks a hand-calculated activation and stable loss", () => {
    expect(forward([[[2, -1, 0.5]]], point, "Tanh").prob).toBeCloseTo(
      sigmoid(1.9),
      12,
    );
    expect(logLoss(-1000, 1)).toBe(1000);
    expect(logLoss(1000, 0)).toBe(1000);
    expect(logLoss(0, 0)).toBeCloseTo(Math.log(2), 12);
  });
  it.each(["Tanh", "Sigmoid", "ReLU"])(
    "matches central differences for %s, with and without dropout",
    (fn) => {
      const w = [
        [
          [0.3, 0.2, 0.4],
          [0.7, 0.3, -0.4],
        ],
        [[0.2, -0.6, -0.2]],
      ];
      for (const mask of [
        [[1, 1], [1]],
        [[1.25, 0], [1]],
      ]) {
        const evaluate = () => forward(w, point, fn, 0, undefined, mask);
        const { g } = backward(w, evaluate(), point.c, fn);
        const h = 1e-5;
        w.forEach((layer, l) =>
          layer.forEach((v, j) =>
            v.forEach((value, i) => {
              v[i] = value + h;
              const high = logLoss(evaluate().logit, point.c);
              v[i] = value - h;
              const low = logLoss(evaluate().logit, point.c);
              v[i] = value;
              expect(g[l][j][i]).toBeCloseTo((high - low) / (2 * h), 8);
            }),
          ),
        );
      }
    },
  );
  it("replays the actual last SGD update, including L2 and dropout", () => {
    const rate = 0.05;
    const frames = trainNet(
      data,
      {
        ...defaults,
        optimizer: "SGD",
        batch: 7,
        epochs: 3,
        l2: 0.02,
        dropout: 0.25,
        rate,
      },
      true,
    );
    const f = frames[3],
      t = f.trace!;
    expect(t.size).toBe(5);
    expect(t.step).toBe(42);
    expect(
      t.before.flat(2).map((v, i) => v - rate * t.gradient.flat(2)[i]),
    ).toEqual(f.w.flat(2));
    expect(t.mask.flat().every((v) => [0, 1 / 0.75, 1].includes(v))).toBe(true);
  });
  it("is deterministic and learns from the labels", () => {
    const c = { ...defaults, epochs: 30 };
    const f = trainNet(data, c);
    expect(f.at(-1)!.loss).toBeLessThan(f[0].loss * 0.5);
    expect(f.at(-1)!.accuracy).toBeGreaterThan(0.8);
    expect(f.at(-1)).toEqual(trainNet(data, c).at(-1));
  });
  it("rejects an empty training set, nonbinary targets and invalid hyperparameters", () => {
    expect(() => trainNet([], defaults)).toThrow();
    expect(() => trainNet([point, { ...point, c: 2 }], defaults)).toThrow();
    for (const patch of [
      { batch: 0 },
      { layers: [0] },
      { layers: [20] },
      { rate: NaN },
      { epochs: 5000 },
      { dropout: 1 },
    ]) {
      expect(() => trainNet(data, { ...defaults, ...patch })).toThrow();
    }
  });
});
describe("Concept demos", () => {
  it("maps a vertical stripe to the exact filter outputs and positive pooled values", () => {
    const v = Array.from({ length: 36 }, (_, i) => Number(i % 6 === 2));
    const { cells, activated, pooled } = convolve(v, filters["Vertical edge"]);
    expect(cells.map((c) => c.value)).toEqual(
      Array(4).fill([3, 0, -3, 0]).flat(),
    );
    expect(activated).toEqual(Array(4).fill([3, 0, 0, 0]).flat());
    expect(pooled.map((c) => c.value)).toEqual([3, 0, 3, 0]);
  });
  it("carries the previous state forward and suppresses it when wh is zero", () => {
    const states = recur(sequence, 0.8, 0.7, 0);
    expect(states[1].h).toBeCloseTo(Math.tanh(0.7 * Math.tanh(0.8)));
    expect(recur(sequence, 0.8, 0, 0)[1].h).toBe(0);
  });
  it("keeps softmax invariant under common shifts", () => {
    expect(outputs("Softmax", [9999, 10000, 9999])).toEqual(
      outputs("Softmax", [-1, 0, -1]),
    );
  });
});
describe("Q-learning", () => {
  it("avoids obstacles and row wraparound, and recognizes the terminal state", () => {
    expect(transition(1, 2)).toEqual({ state: 1, reward: -1, done: false });
    expect(transition(4, 1).state).toBe(4);
    expect(transition(5, 3).state).toBe(5);
    expect(transition(19, 2)).toEqual({ state: 24, reward: 10, done: true });
  });
  it("applies a hand-calculated Bellman update", () => {
    expect(qUpdate(2, -0.1, 4, 0.5, 0.9)).toBeCloseTo(2.75, 12);
    expect(qUpdate(0, 10, 0, 0.5, 0.9)).toBe(5);
  });
  it("keeps replay immutable, tracks returns, and learns a shortest route", () => {
    const { frames, starts, rewards } = gridTrace(gridDefaults);
    expect(frames[0].q.flat().every((v) => v === 0)).toBe(true);
    expect(frames.every((f) => !walls.includes(f.to))).toBe(true);
    expect(starts).toHaveLength(60);
    expect(rewards).toHaveLength(60);
    starts.forEach((s, i) => {
      const episode = frames.slice(s, starts[i + 1]);
      expect(episode.reduce((total, f) => total + f.reward, 0)).toBeCloseTo(
        rewards[i],
        10,
      );
      expect(episode.length).toBeLessThanOrEqual(80);
    });
    const { q } = frames.at(-1)!;
    let state = 0;
    for (let i = 0; i < 8; i++)
      state = transition(state, q[state].indexOf(Math.max(...q[state]))).state;
    expect(state).toBe(24);
    const trial = greedyTrial(q);
    expect(trial.done).toBe(true);
    expect(trial.total).toBeCloseTo(9.3, 8);
    expect(greedyTrial(frames[0].q).done).toBe(false);
  });
  it("bounds memory and rejects out-of-range or non-finite values", () => {
    expect(() => gridTrace({ ...gridDefaults, episodes: 10000 })).toThrow();
    expect(() => gridTrace({ ...gridDefaults, epsilon: NaN })).toThrow();
  });
});
