import { random, seq } from "./data";

export const actions = ["↑", "→", "↓", "←"];
export const directions = ["Up", "Right", "Down", "Left"];
export const walls = [6, 7, 13, 16, 18];
export const gridDefaults = {
  alpha: 0.5,
  gamma: 0.9,
  epsilon: 0.2,
  episodes: 60,
};
export type GridSettings = typeof gridDefaults;

export function transition(state: number, action: number) {
  if (state === 24) return { state, reward: 0, done: true };
  const target = state + [-5, 1, 5, -1][action];
  if (
    target < 0 ||
    target >= 25 ||
    walls.includes(target) ||
    (action === 1 && state % 5 === 4) ||
    (action === 3 && state % 5 === 0)
  )
    return { state, reward: -1, done: false };
  return {
    state: target,
    reward: target === 24 ? 10 : -0.1,
    done: target === 24,
  };
}

export function qUpdate(
  old: number,
  reward: number,
  bestNext: number,
  alpha: number,
  gamma: number,
) {
  return old + alpha * (reward + gamma * bestNext - old);
}

export type GridStep = {
  q: number[][];
  episode: number;
  move: number;
  from: number;
  to: number;
  action: number;
  explore: boolean;
  reward: number;
  total: number;
  bestNext: number;
  old: number;
  updated: number;
  done: boolean;
};

export function gridTrace(
  { alpha, gamma, epsilon, episodes }: GridSettings,
  seed = 31,
) {
  if (
    ![alpha, gamma, epsilon].every((x) => x >= 0 && x <= 1) ||
    !Number.isInteger(episodes) ||
    episodes < 1 ||
    episodes > 100
  )
    throw Error("Choose rates between 0 and 1 and 1–100 episodes.");
  const rng = random(seed);
  let q = seq(25, () => [0, 0, 0, 0]);
  const frames: GridStep[] = [
    {
      q,
      episode: 1,
      move: 0,
      from: 0,
      to: 0,
      action: -1,
      explore: false,
      reward: 0,
      total: 0,
      bestNext: 0,
      old: 0,
      updated: 0,
      done: false,
    },
  ];
  const rewards: number[] = [],
    starts: number[] = [];
  for (let episode = 1; episode <= episodes; episode++) {
    starts.push(frames.length);
    let state = 0,
      total = 0;
    for (let move = 1; move <= 80; move++) {
      const explore = rng() < epsilon,
        best = Math.max(...q[state]);
      const choices = q[state].flatMap((v, i) =>
        explore || v === best ? [i] : [],
      );
      const action = choices[Math.floor(rng() * choices.length)];
      const { state: to, reward, done } = transition(state, action);
      const bestNext = done ? 0 : Math.max(...q[to]);
      const old = q[state][action],
        updated = qUpdate(old, reward, bestNext, alpha, gamma);
      // Only the affected row changes, so earlier snapshots safely share all other rows.
      q = q.slice();
      q[state] = q[state].slice();
      q[state][action] = updated;
      total += reward;
      frames.push({
        q,
        episode,
        move,
        from: state,
        to,
        action,
        explore,
        reward,
        total,
        bestNext,
        old,
        updated,
        done,
      });
      state = to;
      if (done) break;
    }
    rewards.push(total);
  }
  return { frames, starts, rewards };
}

// Fix tie-breaking so a repeated state implies a loop during policy evaluation.
export function greedyTrial(q: number[][]) {
  const path = [0];
  let state = 0,
    total = 0;
  while (state !== 24) {
    const action = q[state].indexOf(Math.max(...q[state]));
    const result = transition(state, action);
    total += result.reward;
    state = result.state;
    if (path.includes(state))
      return { path: path.concat(state), done: false, total };
    path.push(state);
  }
  return { path, done: true, total };
}

export const gridPresets = [
  {
    title: "Warehouse robot",
    config: {},
    prompt:
      "Beginner · A robot leaves a loading dock to pick up a carton. Step once. The current and next action values begin at zero, so the first update is half of the immediate reward. Check the highlighted Q-table entry.",
  },
  {
    title: "Charging station",
    config: { gamma: 0 },
    prompt:
      "Beginner · A rover minimizes immediate energy use on its way to a charging station. Finish training. With no discount contribution, values far from the goal track immediate costs only. Compare the best value at state 0 with the default run.",
  },
  {
    title: "Maze survey",
    config: { epsilon: 1 },
    prompt:
      "Intermediate · A survey robot maps an unfamiliar maze by moving at random. Check late episode rewards against the learned arrows. Useful values can coexist with poor behavior during data collection.",
  },
  {
    title: "Repeated routes",
    config: { alpha: 0.05 },
    prompt:
      "Intermediate · A delivery cart gradually revises its route estimates. Count how many episodes the goal reward takes to influence state 0. A small step size spreads influence across more past experience.",
  },
  {
    title: "Greedy courier",
    config: { epsilon: 0, gamma: 0.95, alpha: 1 },
    prompt:
      "Advanced · A courier always takes the highest rated action. Compare late paths with the shortest feasible route. The goal is eight moves away, so an undetoured episode earns 10 − 7 × 0.1 = 9.3. Random ties still provide some exploration.",
  },
];
