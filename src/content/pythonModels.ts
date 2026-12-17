import { generate, type Point } from "../algorithms/data";
import { ids } from "../algorithms/models";

const defaults: Record<string, string> = {
  linear: "Trend",
  multiple: "Two features",
  polynomial: "Curve",
  ridge: "Curve",
  lasso: "Curve",
  logistic: "Blobs",
  svm: "Blobs",
  bayes: "Blobs",
  pca: "Trend",
};
export function defaultRows(id: string) {
  const kind = defaults[id] ?? (ids[2].includes(id) ? "Groups" : "Two moons");
  return id === "network"
    ? generate("Two moons", 120, 0.08)
    : generate(kind, 64, 0.09);
}

function inputs(id: string, data?: Point[]) {
  const regression = ids[0].includes(id),
    cluster = ids[2].includes(id);
  const rows = data ?? defaultRows(id);
  const cols = cluster
    ? "x, y"
    : regression
      ? id === "multiple"
        ? "x, z, target"
        : "x, target"
      : "x, y, class";
  const values = rows.map(({ x, y, z, c }) =>
    cluster
      ? [x, y]
      : regression
        ? id === "multiple"
          ? [x, z, y]
          : [x, y]
        : [x, y, c],
  );
  return `# Numerical rows in their original order (${cols})
rows = np.array([
${values.map((v) => "    [" + v.join(", ") + "],").join("\n")}
], dtype=float)
run(rows)
plt.tight_layout()
plt.show()`;
}

function regressionCode(id: string, library: boolean) {
  const powers = ["polynomial", "ridge", "lasso"].includes(id);
  const features = powers
    ? `# Build columns x, x², x³, x⁴ without an intercept.
    X = np.column_stack([X[:, 0] ** d for d in range(1, 5)])`
    : `# Each column is an independent predictor.`;
  const extra =
    id === "ridge"
      ? `
        grad[1:] += 2 * penalty * w[1:]  # Intercept is unpenalized.`
      : "";
  const shrink =
    id === "lasso"
      ? `
        # Soft threshold after a gradient step. Small entries become zero.
        size = np.maximum(np.abs(w[1:]) - rate * penalty, 0)
        w[1:] = np.sign(w[1:]) * size`
      : "";
  const scratch = `${features}
    A = np.column_stack([np.ones(len(y)), X])
    w = np.zeros(A.shape[1])
    rate = 0.2${extra || shrink ? "\n    penalty = 0.1" : ""}
    for step in range(60):
        error = A[:n] @ w - y[:n]
        # Differentiate the mean squared error.
        grad = 2 * A[:n].T @ error / n${extra}
        w -= rate * grad  # [update]${shrink}
    print("Intercept, slopes", w)
    prediction = A[n:] @ w
    mse = np.mean((y[n:] - prediction) ** 2)`;
  const model =
    id === "ridge"
      ? "Ridge(alpha=0.1 * n)"
      : id === "lasso"
        ? "Lasso(alpha=0.05)"
        : "LinearRegression()";
  const lib = `from sklearn.linear_model import ${model.split("(")[0]}
    from sklearn.metrics import mean_squared_error${
      powers
        ? `
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.pipeline import make_pipeline

    model = make_pipeline(
        PolynomialFeatures(4, include_bias=False),
        ${model}  # Match the penalty on the mean squared error.
    )`
        : `
    model = ${model}`
    }
    model.fit(X[:n], y[:n])
    prediction = model.predict(X[n:])
    mse = mean_squared_error(y[n:], prediction)`;
  return `${library ? lib : scratch}

    print("First prediction", prediction[0], "Test MSE", mse)
    # Perfect predictions would lie on this diagonal.
    plt.scatter(y[n:], prediction)
    plt.plot(y[n:], y[n:], "k--")
    plt.xlabel("Observed target")
    plt.ylabel("Predicted target")`;
}

function treeCode(forest: boolean) {
  return `def gini(labels):
        p = labels.mean()
        return 2 * p * (1 - p)

    def grow(rows, depth):
        y_here = train_y[rows]
        if depth == 0 or gini(y_here) == 0:
            return float(y_here.mean())
        best, split = np.inf, None
        # ${forest ? "Sample one feature at each node." : "Compare candidate cuts in both features."}
        for axis in ${forest ? "[0 if next(draw) > 0.5 else 1]" : "range(2)"}:
            values = train_X[rows, axis]
            unique = np.unique(values)
            for cut in (unique[1:] + unique[:-1]) / 2:
                mask = values < cut
                score = (mask.mean() * gini(y_here[mask])
                         + (1 - mask.mean()) * gini(y_here[~mask]))
                if score < best:  # [split]
                    best, split = score, (axis, cut, mask)
        if split is None:
            return float(y_here.mean())
        axis, cut, mask = split
        return (axis, cut, grow(rows[mask], depth-1),
                grow(rows[~mask], depth-1))

    def visit(tree, x):
        while isinstance(tree, tuple):
            axis, cut, left, right = tree
            tree = left if x[axis] < cut else right
        return tree  # Leaf fraction in class 1

    ${
      forest
        ? `draw = uniform(31)
    # Draw n rows with replacement for each tree.
    trees = []
    for _ in range(7):
        rows = np.array([int(n * next(draw)) for _ in range(n)])
        trees.append(grow(rows, 3))
    votes = [[visit(t, x) >= 0.5 for t in trees] for x in test_X]
    score = np.mean(votes, axis=1)  # [vote]`
        : `tree = grow(np.arange(n), 3)
    score = np.array([visit(tree, x) for x in test_X])`
    }`;
}

const classifiers: Record<string, string> = {
  tree: treeCode(false),
  forest: treeCode(true),
  logistic: `A = np.column_stack([np.ones(len(y)), X])
    w = np.zeros(A.shape[1])
    for step in range(60):
        p = 1 / (1 + np.exp(-(A[:n] @ w)))
        # Gradient of mean binary cross entropy
        grad = A[:n].T @ (p - train_y) / n
        w -= 0.2 * grad  # [update]
    score = 1 / (1 + np.exp(-(A[n:] @ w)))`,
  knn: `def predict(x):
        distances = np.sqrt(np.sum((train_X - x)**2, axis=1))
        indices = np.argsort(distances, kind="stable")[:3]
        return train_y[indices].mean()  # [vote]

    score = np.array([predict(x) for x in test_X])`,
  bayes: `log_joint = []
    for label in (0, 1):
        group = train_X[train_y == label]
        mu = group.mean(axis=0)
        var = group.var(axis=0) + 1e-6
        # Each feature contributes a conditional log density.
        log_density = -0.5 * (np.log(2 * np.pi * var)
                            + (test_X - mu)**2 / var)
        prior = len(group) / n
        log_joint.append(np.log(prior) + log_density.sum(axis=1))  # [evidence]
    # Convert the log odds into a posterior probability.
    score = 1 / (1 + np.exp(np.clip(log_joint[0] - log_joint[1], -700, 700)))`,
  svm: `# A constant feature supplies a regularized bias.
    A = np.column_stack([train_X, np.ones(n)])
    gram = np.einsum("ij,kj->ik", A, A)  # All pairwise dot products
    sign = 2 * train_y - 1
    alpha = np.zeros(n)
    for epoch in range(30):
        for i in range(n):
            # Maximize the dual along coordinate i, constrained to [0, C].
            margin = sign[i] * (gram[i] @ (alpha * sign))
            delta = (1 - margin) / gram[i, i]
            alpha[i] = np.clip(alpha[i] + delta, 0, 2)  # [update]
    w = A.T @ (alpha * sign)
    distance_score = test_X @ w[:-1] + w[-1]
    # A monotonic score for thresholding, not a calibrated probability.
    score = 1 / (1 + np.exp(-distance_score))`,
  network: `draw = uniform(87)
    widths = [2, 6, 4, 1]
    weights, biases = [], []
    for a, b in zip(widths, widths[1:]):
        radius = np.sqrt(6 / (a + b))
        # Draw incoming weights per neuron, then store inputs by row.
        values = [radius * (2 * next(draw) - 1) for _ in range(a * b)]
        weights.append(np.array(values).reshape(b, a).T)
        biases.append(np.zeros(b))

    def forward(batch):
        h = [batch]
        for j in range(3):
            z = h[-1] @ weights[j] + biases[j]  # [forward]
            h.append(np.tanh(z) if j < 2 else 1 / (1 + np.exp(-z)))
        return h

    params = weights + biases
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    t = 0
    order = np.arange(n)
    for epoch in range(150):
        for i in reversed(range(1, n)):
            j = int(next(draw) * (i + 1))
            order[i], order[j] = order[j], order[i]
        for start in range(0, n, 16):
            batch = order[start:start+16]
            h = forward(train_X[batch])
            # Binary cross entropy with sigmoid gives dL/dz = p - y.
            delta = (h[-1] - train_y[batch, None]) / len(batch)
            grads = [None] * len(params)
            for j in reversed(range(3)):
                grads[j] = h[j].T @ delta  # [backward]
                grads[j + 3] = delta.sum(axis=0)
                if j > 0:
                    delta = (delta @ weights[j].T) * (1 - h[j]**2)
            # Adam uses bias-corrected averages of gradients and squares.
            t += 1
            for j, g in enumerate(grads):
                first[j] = 0.9 * first[j] + 0.1 * g
                second[j] = 0.999 * second[j] + 0.001 * g**2
                m = first[j] / (1 - 0.9**t)
                v = second[j] / (1 - 0.999**t)
                params[j] -= 0.035 * m / (np.sqrt(v) + 1e-8)  # [update]
    score = forward(test_X)[-1][:, 0]`,
};

const sklearn: Record<string, [string, string]> = {
  logistic: ["linear_model", "LogisticRegression(penalty=None, max_iter=1000)"],
  knn: ["neighbors", "KNeighborsClassifier(n_neighbors=3)"],
  bayes: ["naive_bayes", "GaussianNB()"],
  svm: ["svm", 'LinearSVC(C=2, loss="hinge", dual=True, random_state=31)'],
  tree: ["tree", "DecisionTreeClassifier(max_depth=3, random_state=31)"],
  forest: [
    "ensemble",
    "RandomForestClassifier(n_estimators=7, max_depth=3, random_state=31)",
  ],
  network: [
    "neural_network",
    `MLPClassifier(hidden_layer_sizes=(6, 4), activation="tanh",
                          solver="adam", learning_rate_init=0.035,
                          alpha=0, batch_size=16, random_state=87,
                          max_iter=150, tol=0.001, n_iter_no_change=6)`,
  ],
};
function classify(id: string, library: boolean) {
  const [module, model] = sklearn[id];
  const lib = `from sklearn.${module} import ${model.split("(")[0]}
    from sklearn.metrics import accuracy_score

    model = ${model}
    model.fit(train_X, train_y)
    ${id === "svm" ? "score = 1 / (1 + np.exp(-model.decision_function(test_X)))" : "score = model.predict_proba(test_X)[:, 1]"}`;
  return `train_X, train_y = X[:n], y[:n]
    test_X, test_y = X[n:], y[n:]
    if len(np.unique(train_y)) < 2:
        raise ValueError("Include both classes in the training set.")
    ${library ? lib : classifiers[id]}

    pred = (score >= 0.5).astype(int)
    accuracy = ${library ? "accuracy_score(test_y, pred)" : "np.mean(test_y == pred)"}
    print("Test accuracy", accuracy, "First score", score[0])
    # Outline any misclassified test points.
    plt.scatter(*test_X.T, c=pred, cmap="coolwarm", vmin=0, vmax=1)
    plt.scatter(*test_X[pred != test_y].T, s=120, facecolors="none",
                edgecolors="black", label="Wrong prediction")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()`;
}
const unsupervised: Record<string, string> = {
  kmeans: `draw = uniform(31)
    pool = list(range(len(X)))
    seeds = [pool.pop(int(next(draw) * len(pool))) for _ in range(3)]
    centers = X[seeds]
    for step in range(60):
        d2 = ((X[:, None] - centers)**2).sum(axis=2)
        labels = np.argmin(d2, axis=1)  # [assign]
        # Keep the previous center if a cluster has no members.
        updated = centers.copy()
        for k in range(3):
            group = X[labels == k]
            if len(group):
                updated[k] = group.mean(axis=0)
        shift = np.linalg.norm(centers - updated, axis=1).max()
        centers = updated
        if shift < 1e-8:
            break
    d2 = ((X[:, None] - centers)**2).sum(axis=2)
    labels = d2.argmin(axis=1)
    print("Inertia", d2.min(axis=1).sum())
    plt.scatter(*centers.T, marker="+", c="black", s=180)`,
  hierarchical: `# Start with one group per row. Use average Euclidean linkage.
    D = np.linalg.norm(X[:, None] - X, axis=2)
    groups = [[i] for i in range(len(X))]
    while len(groups) > 3:
        cost, a, b = min(
            (D[np.ix_(g, h)].mean(), i, j)
            for i, g in enumerate(groups)
            for j, h in enumerate(groups) if j > i
        )
        groups[a].extend(groups.pop(b))  # [merge]
    labels = np.empty(len(X), dtype=int)
    for i, members in enumerate(groups):
        labels[members] = i`,
  dbscan: `from collections import deque

    D = np.linalg.norm(X[:, None] - X, axis=2)
    near = D <= 0.25
    core = near.sum(axis=1) >= 4  # Includes the point itself
    labels = np.full(len(X), -1)
    cluster = 0
    for seed in range(len(X)):
        if not core[seed] or labels[seed] >= 0:
            continue
        queue = deque([seed])
        labels[seed] = cluster
        while queue:
            i = queue.popleft()
            for j in np.flatnonzero(near[i] & (labels < 0)):
                labels[j] = cluster  # [expand]
                if core[j]:
                    queue.append(j)
        cluster += 1
    # Points still labeled -1 are noise.`,
};

function clustering(id: string, library: boolean) {
  const choices: Record<string, string> = {
    kmeans: 'KMeans(n_clusters=3, init="random", n_init=1, random_state=31)',
    hierarchical: 'AgglomerativeClustering(n_clusters=3, linkage="average")',
    dbscan: "DBSCAN(eps=0.25, min_samples=4)",
  };
  const model = choices[id];
  const lib = `from sklearn.cluster import ${model.split("(")[0]}
    from sklearn.metrics import silhouette_score
    from scipy.spatial.distance import cdist

    model = ${model}
    labels = model.fit_predict(X)${
      id === "kmeans"
        ? `
    print("Inertia", model.inertia_)
    plt.scatter(*model.cluster_centers_.T, marker="+", c="black", s=180)`
        : ""
    }`;
  const silhouette = `# Compare within-cluster distance with the best other cluster.
        D = np.linalg.norm(P[:, None] - P, axis=2)
        scores = []
        for i, group in enumerate(L):
            peers = L == group
            peers[i] = False
            if not peers.any():
                scores.append(0)
                continue
            a = D[i, peers].mean()
            b = min(D[i, L == k].mean() for k in np.unique(L) if k != group)
            scores.append((b - a) / max(a, b) if max(a, b) else 0)
        quality = np.mean(scores)`;
  return `${library ? lib : unsupervised[id]}

    # Compute silhouette only for clustered samples.
    keep = labels >= 0
    P, L = X[keep], labels[keep]
    print("Coverage", keep.mean(), "Groups", len(np.unique(L)))
    if 1 < len(np.unique(L)) < len(L):
        ${library ? 'quality = silhouette_score(cdist(P, P), L, metric="precomputed")' : silhouette}
        print("Silhouette", quality)
    else:
        print("Undefined silhouette")
    plt.scatter(*P.T, c=L, cmap="tab10")
    plt.scatter(*X[~keep].T, marker="x", c="gray")
    plt.xlabel("x")
    plt.ylabel("y")`;
}

function pca(library: boolean) {
  const lib = `from sklearn.decomposition import PCA
    model = PCA(n_components=1)
    scores = model.fit_transform(X)
    reconstruction = model.inverse_transform(scores)
    share = model.explained_variance_ratio_[0]`;
  const scratch = `center = X.mean(axis=0)
    centered = X - center
    cov = centered.T @ centered / len(X)
    # Diagonalize this symmetric 2 × 2 matrix by a rotation.
    angle = 0.5 * np.arctan2(2 * cov[0, 1], cov[0, 0] - cov[1, 1])
    axis = np.array([np.cos(angle), np.sin(angle)])
    scores = centered @ axis  # [project]
    reconstruction = center + scores[:, None] * axis
    total = np.trace(cov)
    share = scores.var() / total if total else np.nan`;
  return `${library ? lib : scratch}

    print("Variance share", share)
    error = np.sum((X - reconstruction)**2, axis=1)
    print("Mean squared distance", error.mean())
    plt.scatter(*X.T, label="Original")
    plt.scatter(*reconstruction.T, label="Projected")
    plt.axis("equal")
    plt.legend()`;
}

export function modelPython(id: string, library: boolean, data?: Point[]) {
  const regression = ids[0].includes(id),
    cluster = ids[2].includes(id);
  const prep = cluster
    ? `X = rows`
    : `X, y = rows[:, :-1], rows[:, -1]
    # Hold out the final 20% of the pre-shuffled rows.
    n = int(len(rows) * 0.8)`;
  const method = regression
    ? regressionCode(id, library)
    : id === "pca"
      ? pca(library)
      : cluster
        ? clustering(id, library)
        : classify(id, library);
  const sampler =
    !library && ["network", "kmeans", "forest"].includes(id)
      ? `
# Match the seeded random stream used by the browser simulation.
def uniform(seed):
    while True:
        seed = (1664525 * seed + 1013904223) % (2**32)
        yield seed / (2**32)

`
      : "";
  return `import numpy as np
import matplotlib.pyplot as plt

${sampler}
def run(rows):
    ${prep}
    ${method}


${inputs(id, data)}`;
}
