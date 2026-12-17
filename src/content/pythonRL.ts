import { gridDefaults, type GridSettings } from "../algorithms/grid";

export function qPython(
  library: boolean,
  settings: Omit<GridSettings, "episodes"> & {
    episodes?: number;
  } = gridDefaults,
) {
  const { alpha, gamma, epsilon, episodes = gridDefaults.episodes } = settings;
  if (
    ![alpha, gamma, epsilon].every(
      (v) => Number.isFinite(v) && v >= 0 && v <= 1,
    ) ||
    !Number.isInteger(episodes) ||
    episodes < 1 ||
    episodes > 100
  )
    throw Error("Invalid grid settings");
  const lib = `import numpy as np
rng = np.random.default_rng(31)
Q = np.zeros((25, 4))

# Encode the entire transition model once with NumPy.
states = np.arange(25)[:, None]
rows = states // 5 + np.array([-1, 0, 1, 0])
cols = states % 5 + np.array([0, 1, 0, -1])
dest = 5 * rows + cols
blocked = ((rows < 0) | (cols < 0) | (rows >= 5) | (cols >= 5)
           | np.isin(dest, walls))
next_state = np.where(blocked, states, dest)
reward = np.where(blocked, -1., np.where(next_state == goal, 10., -0.1))


def choose(s):
    if rng.random() < epsilon:
        return rng.integers(4)
    best = np.flatnonzero(Q[s] == Q[s].max())
    return rng.choice(best)`;
  const scratch = `# Use the same seeded random stream as the browser.
def uniform(seed):
    while True:
        seed = (1664525 * seed + 1013904223) % (2**32)
        yield seed / (2**32)


draw = uniform(31)
Q = [[0.] * 4 for _ in range(25)]


def move(s, a):
    row, col = divmod(s, 5)
    dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][a]
    row, col = row + dr, col + dc
    dest = 5 * row + col
    if not (0 <= row < 5 and 0 <= col < 5) or dest in walls:
        return s, -1.
    return dest, 10. if dest == goal else -0.1


def choose(s):
    explore = next(draw) < epsilon
    choices = [a for a in range(4) if explore or Q[s][a] == max(Q[s])]
    return choices[int(next(draw) * len(choices))]`;
  return `import matplotlib.pyplot as plt

alpha, gamma, epsilon = ${alpha}, ${gamma}, ${epsilon}
episodes = ${episodes}
walls, goal = [6, 7, 13, 16, 18], 24

${library ? lib : scratch}


returns = []
for episode in range(episodes):
    s, total = 0, 0.
    for step in range(80):
        a = choose(s)
        dest, r = ${library ? "next_state[s, a], reward[s, a]" : "move(s, a)"}
        # Terminal rewards have no future value to bootstrap from.
        target = r if dest == goal else r + gamma * ${library ? "Q[dest].max()" : "max(Q[dest])"}
        Q[s][a] += alpha * (target - Q[s][a])  # [update]
        total += r
        s = dest
        if s == goal:
            break
    returns.append(total)

# Test greedy actions only, resolving ties in fixed action order.
s, path = 0, [0]
for _ in range(80):
    a = ${library ? "Q[s].argmax()" : "Q[s].index(max(Q[s]))"}
    s = ${library ? "next_state[s, a]" : "move(s, a)[0]"}
    repeated = int(s) in path
    path.append(int(s))
    if s == goal or repeated:
        break
print("First reward sum", returns[0], "Last reward sum", returns[-1])
print("Reached goal", s == goal, "Path", path)
plt.plot(range(1, episodes + 1), returns)
plt.xlabel("Episode")
plt.ylabel("Cumulative reward")
plt.show()`;
}
