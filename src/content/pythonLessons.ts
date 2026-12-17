type Lesson = [setup: string, scratch: string, library: string, report: string];

const lessons: Record<string, Lesson> = {
  algebra: [
    `A = [[2, 1], [0, 3]]
v = [1, -1]`,
    `# Each row contributes one dot product.
u = [sum(a * b for a, b in zip(row, v)) for row in A]`,
    `import numpy as np
u = np.array(A) @ v`,
    `print(list(map(int, u)))  # [1, -3]`,
  ],
  probability: [
    `trials, successes, p = 5, 2, 0.4`,
    `# Count sequences with exactly two successes, then weight one sequence.
def factorial(n):
    product = 1
    for j in range(2, n + 1):
        product *= j
    return product


ways = factorial(trials) // (factorial(successes) * factorial(trials - successes))
mass = ways * p**successes * (1 - p)**(trials - successes)`,
    `from scipy.stats import binom
mass = binom.pmf(successes, trials, p)`,
    `print(round(float(mass), 5))  # 0.3456`,
  ],
  statistics: [
    `x = [1, 3, 3, 5]
y = [2, 3, 5, 6]`,
    `# The sample covariance uses n minus one.
mx = sum(x) / len(x)
my = sum(y) / len(y)
covariance = sum((a - mx) * (b - my) for a, b in zip(x, y)) / (len(x) - 1)`,
    `import numpy as np
covariance = np.cov(x, y, ddof=1)[0, 1]`,
    `print(round(float(covariance), 4))  # 2.6667`,
  ],
  calculus: [
    `import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-2, 2, 401)
y = x**3 - x`,
    `# A symmetric secant approximates the derivative at interior samples.
slope = [(y[i+1] - y[i-1]) / (x[i+1] - x[i-1])
         for i in range(1, len(x) - 1)]`,
    `slope = np.gradient(y, x)[1:-1]`,
    `print("Slope near 0", slope[199])  # Approximately -1
plt.plot(x[1:-1], slope, label="Numerical")
plt.plot(x, 3*x*x - 1, "--", label="Exact")
plt.xlabel("x")
plt.ylabel("Derivative")
plt.legend()
plt.show()`,
  ],
  gradient: [
    `import matplotlib.pyplot as plt


def loss(x):
    return (x - 1)**2


x = 4.0
path = [x]`,
    `for step in range(20):
    grad = 2 * (x - 1)
    x -= 0.1 * grad  # [update]
    path.append(x)`,
    `from scipy.optimize import minimize

result = minimize(lambda v: loss(v[0]), [x], method="BFGS",
                  callback=lambda v: path.append(v[0]))
x = result.x[0]`,
    `print("Final x, loss", x, loss(x))
plt.plot([loss(v) for v in path], "o-")
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.show()`,
  ],
  prepare: [
    `import math

measurements = [2, math.nan, 4, 6]
held_out = [math.nan, 10]`,
    `# Learn the replacement from known training values only.
known = sorted(x for x in measurements if math.isfinite(x))
mid = len(known) // 2
median = (known[mid] + known[(len(known)-1)//2]) / 2
clean = [x if math.isfinite(x) else median for x in held_out]`,
    `import numpy as np
from sklearn.impute import SimpleImputer

fill = SimpleImputer(strategy="median")
fill.fit(np.array(measurements)[:, None])
clean = fill.transform(np.array(held_out)[:, None]).ravel()`,
    `print(list(map(float, clean)))  # [4.0, 10.0]`,
  ],
  scale: [
    `train = [2., 4., 6.]
test = [1., 4., 7.]`,
    `# Use the same population standard deviation for both splits.
mu = sum(train) / len(train)
sd = (sum((v - mu)**2 for v in train) / len(train))**0.5
z = [(v - mu) / (sd or 1) for v in test]`,
    `import numpy as np
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler().fit(np.array(train)[:, None])
z = scaler.transform(np.array(test)[:, None]).ravel()`,
    `print([round(float(v), 3) for v in z])  # [-1.837, 0.0, 1.837]`,
  ],
  split: [
    `import numpy as np

# Last two observations are deliberately held back in time.
X = np.arange(1, 9, dtype=float)[:, None]
y = 2 * X[:, 0] + np.array([1, 0, 2, 1, 1, 1, 2, 0])`,
    `train, test = X[:6, 0], X[6:, 0]
mu = train.mean()
sd = train.std() or 1
z = (train - mu) / sd
# OLS on a centered feature. Test data never enters the calculation.
intercept = y[:6].mean()
slope = (z @ y[:6]) / (z @ z)
pred = intercept + slope * (test - mu) / sd`,
    `from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

train, test, target, _ = train_test_split(X, y, test_size=2, shuffle=False)
model = make_pipeline(StandardScaler(), LinearRegression())
model.fit(train, target)
pred = model.predict(test)`,
    `print("Predictions", pred)
print("Test MAE", np.abs(y[6:] - pred).mean())`,
  ],
  activation: [
    `import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-5, 5, 101)
logits = np.array([1., 2., 3.])`,
    `# Subtracting the maximum leaves the softmax ratios unchanged.
exp = np.exp(logits - logits.max())
prob = exp / exp.sum()
relu = [max(0, v) for v in x]
sigmoid = 1 / (1 + np.exp(-x))
tanh = (np.exp(2*x) - 1) / (np.exp(2*x) + 1)`,
    `from scipy.special import expit, softmax

prob = softmax(logits)
relu = np.maximum(x, 0)
sigmoid = expit(x)
tanh = np.tanh(x)`,
    `print("Softmax", prob, "sum", prob.sum())
plt.plot(x, relu, label="ReLU")
plt.plot(x, tanh, label="Tanh")
plt.plot(x, sigmoid, label="Sigmoid")
plt.xlabel("Input")
plt.ylabel("Activation")
plt.legend()
plt.show()`,
  ],
  cnn: [
    `import numpy as np
import matplotlib.pyplot as plt

image = np.zeros((6, 6))
image[:, 2] = 1
kernel = np.array([[-1, 0, 1]] * 3)
# Fixed filter demonstration. No learned weights.`,
    `response = np.zeros((4, 4))
for r in range(4):
    for c in range(4):
        patch = image[r:r+3, c:c+3]
        response[r, c] = np.sum(patch * kernel)  # [convolve]
active = np.maximum(response, 0)  # [relu]
pooled = np.zeros((2, 2))
for r in range(2):
    for c in range(2):
        pooled[r, c] = active[2*r:2*r+2, 2*c:2*c+2].max()  # [pool]`,
    `from scipy.signal import correlate2d
from scipy.ndimage import maximum_filter

# Use cross-correlation so the kernel orientation is preserved.
response = correlate2d(image, kernel, mode="valid")
active = np.maximum(response, 0)  # [relu]
pooled = maximum_filter(active, size=2)[1::2, 1::2]`,
    `print("Pooled features", pooled)
fig, axes = plt.subplots(1, 4)
for ax, values, title in zip(axes, [image, response, active, pooled],
                             ["Input", "Filtered", "ReLU", "Pooled"]):
    ax.imshow(values, cmap="coolwarm", vmin=-3, vmax=3)
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.show()`,
  ],
  rnn: [
    `import matplotlib.pyplot as plt
inputs = [1, 0, -1, 0.5, 1]
# Fixed recurrent weights. Training would also differentiate across time.`,
    `from math import tanh
states = [0.]
for x in inputs:
    h = tanh(0.8 * x + 0.7 * states[-1])  # [forward]
    states.append(h)`,
    `import numpy as np
from itertools import accumulate

def recurrent_cell(h, x):
    return np.tanh(np.dot([0.8, 0.7], [x, h]))


states = list(accumulate(inputs, recurrent_cell, initial=0.))`,
    `print("Final state", states[-1])
plt.step(range(len(states)), states, where="post")
plt.xlabel("Time step")
plt.ylabel("Hidden state")
plt.show()`,
  ],
  evaluation: [
    `import numpy as np
import matplotlib.pyplot as plt

# Estimate p(class 1) by the fraction positive among three neighbors.
x = np.array([0., 1., 2., 3., 4., 5.])
target = np.array([0, 0, 1, 0, 1, 1])
test = np.array([0.2, 1.6, 3.1, 4.7])
actual = np.array([0, 1, 1, 1])
threshold = 0.5`,
    `scores = np.array([target[np.argsort(abs(x - q))[:3]].mean() for q in test])
pred = scores >= threshold
tn = np.sum((actual == 0) & ~pred)
fp = np.sum((actual == 0) & pred)
fn = np.sum((actual == 1) & ~pred)
tp = np.sum((actual == 1) & pred)
matrix = np.array([[tn, fp], [fn, tp]])
precision = tp / (tp + fp) if tp + fp else np.nan
recall = tp / (tp + fn) if tp + fn else np.nan
f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan`,
    `from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

model = KNeighborsClassifier(n_neighbors=3)
model.fit(x[:, None], target)
scores = model.predict_proba(test[:, None])[:, 1]
pred = scores >= threshold
matrix = confusion_matrix(actual, pred, labels=[0, 1])
precision, recall, f1, _ = precision_recall_fscore_support(
    actual, pred, average="binary", zero_division=np.nan)`,
    `print("Accuracy", np.mean(actual == pred))
print("Precision, recall, F1", precision, recall, f1)
print(matrix)
plt.imshow(matrix, cmap="Blues")
plt.xticks([0, 1])
plt.yticks([0, 1])
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.show()`,
  ],
  errors: [
    `import numpy as np
import matplotlib.pyplot as plt

x = np.arange(7.)
y = np.array([1., 2., 4., 8., 8., 11., 12.])
observed = y[4:]`,
    `# Center the data before solving for the slope.
train = x[:4]
centered = train - train.mean()
slope = (centered @ y[:4]) / (centered @ centered)
pred = y[:4].mean() + slope * (x[4:] - train.mean())
residual = observed - pred
mae = np.abs(residual).mean()
mse = (residual**2).mean()
r2 = 1 - mse / observed.var() if observed.var() else np.nan`,
    `from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

model = LinearRegression().fit(x[:4, None], y[:4])
pred = model.predict(x[4:, None])
mae = mean_absolute_error(observed, pred)
mse = mean_squared_error(observed, pred)
r2 = r2_score(observed, pred, force_finite=False)`,
    `print("MAE, MSE, RMSE, R²", mae, mse, np.sqrt(mse), r2)
plt.scatter(pred, observed - pred)
plt.axhline(0, linestyle="--")
plt.xlabel("Predicted value")
plt.ylabel("Residual")
plt.show()`,
  ],
  validation: [
    `import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(31)
x = rng.uniform(-1, 1, size=60)
y = 2*x**2 + x + rng.normal(0, 0.15, len(x))
degrees = [1, 2, 5, 9]
errors = []`,
    `for degree in degrees:
    A = np.column_stack([x**i for i in range(degree + 1)])
    mse = []
    for held_out in np.array_split(np.arange(len(y)), 5):
        train = np.ones(len(y), dtype=bool)
        train[held_out] = False
        # Fit independent coefficients for every training fold.
        w = np.linalg.lstsq(A[train], y[train], rcond=None)[0]
        pred = A[held_out] @ w
        mse.append(np.mean((y[held_out] - pred)**2))
    errors.append(np.mean(mse))`,
    `from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

for degree in degrees:
    model = make_pipeline(PolynomialFeatures(degree, include_bias=False),
                          LinearRegression())
    scores = cross_val_score(model, x[:, None], y, cv=5,
                             scoring="neg_mean_squared_error")
    errors.append(-scores.mean())`,
    `print("Best validation degree", degrees[np.argmin(errors)])
plt.plot(degrees, errors, "o-")
plt.xlabel("Polynomial degree")
plt.ylabel("Mean fold MSE")
plt.show()`,
  ],
};

export function lessonPython(id: string, library: boolean) {
  const [head, scratch, lib, tail] = lessons[id];
  return [head, library ? lib : scratch, tail].join("\n\n");
}
