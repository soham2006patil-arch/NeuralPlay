import type { Point } from "../algorithms/data";
import { modelNames } from "../algorithms/models";
import { title } from "./index";
import { modelPython } from "./pythonModels";
import { lessonPython } from "./pythonLessons";
import { qPython } from "./pythonRL";

export function python(id: string, data?: Point[], library = false): string {
  const body =
    id === "q"
      ? qPython(library)
      : id in modelNames || id === "network"
        ? modelPython(id, library, data)
        : lessonPython(id, library);
  return (
    "# NeuralPlay · " +
    title[id] +
    " · " +
    (library ? "Using libraries" : "From scratch") +
    "\n" +
    body +
    "\n"
  );
}

export const pythonNotes: Record<string, string> = {
  linear:
    "The first coefficient shifts the fitted line. The second gives its slope. Compare the 60 gradient steps with the least-squares solution from LinearRegression.",
  multiple:
    "The columns x and z enter the design matrix separately. Hold one fixed to interpret the other slope. LinearRegression solves least squares directly.",
  polynomial:
    "Expanding each input into four powers lets a linear solver learn curvature. Direct least squares may differ from the finite gradient descent trace.",
  ridge:
    "Ignore the intercept when adding the L2 penalty. Ridge minimizes a sum of squared errors, so its penalty multiplies the browser value by the training size.",
  lasso:
    "Shrink each slope toward zero after a gradient step. Lasso uses half the mean squared error, so its penalty is half the browser penalty. The library uses coordinate descent.",
  logistic:
    "The sigmoid turns a linear score into a probability. The scratch loop takes 60 gradient steps while the library solves the unpenalized objective to a stopping tolerance.",
  knn: "A neighbor contributes one vote. Compare the fraction of positive votes with 0.5. Equal distances can produce different neighbor orderings.",
  tree: "Grow each branch by minimizing weighted Gini impurity. The library fit method also selects cuts recursively. Ties may be resolved differently.",
  forest:
    "Bootstrap rows and sample a feature at each split. The lab counts hard votes. RandomForestClassifier averages leaf probabilities. The random streams differ.",
  svm: "The scratch solver updates one dual coefficient at a time. LinearSVC uses its own solver for a linear margin. The displayed sigmoid score is uncalibrated.",
  bayes:
    "Sum conditional log densities before taking posterior odds. GaussianNB derives its variance floor from feature variance. The scratch version adds a fixed 0.000001.",
  kmeans:
    "Alternate nearest-center assignment with cluster means. The library fit_predict method combines these steps. Starting centers can differ across random number generators.",
  hierarchical:
    "Average linkage measures all pairwise distances across two groups. The library builds its own merge tree. Tied distances can produce different merges.",
  dbscan:
    "Expand a cluster through core points. Both versions count the center itself. The label −1 denotes noise. Silhouette excludes those points.",
  pca: "Project centered rows onto one axis and rotate them back into the original coordinates. PCA uses a matrix factorization. Opposite axis signs encode the same projection.",
  network:
    "The 2–6–4–1 network runs forward, computes derivatives, then updates parameters with Adam. MLPClassifier handles these stages internally and may stop early. Initialization and batch order can differ.",
  cnn: "A vertical-edge filter slides over a 6 × 6 image. The second script uses SciPy cross-correlation and windowed maxima. This example uses fixed weights.",
  rnn: "Each hidden state uses the preceding state and current input. The NumPy dot product and accumulate implement this same fixed recurrence.",
  activation:
    "Three pointwise activations share a graph. Softmax instead normalizes a whole vector, so the printed probabilities sum to one.",
  q: "The first script computes a move on demand. NumPy constructs transition and reward tables for every action. Both learners update one state-action value at a time. Random ties can change the path.",
  algebra:
    "Multiply each row of a matrix by the input vector. NumPy performs the same row-wise sums with the @ operator.",
  probability:
    "Compute the chance of exactly two successes in five independent trials with success probability 0.4. The binomial probability mass is 0.3456.",
  statistics:
    "Subtract each sample mean before multiplying paired values. Dividing by n − 1 gives the sample covariance.",
  calculus:
    "Compare a central finite difference with the exact cubic derivative. Reduce the grid spacing and check the error near zero.",
  gradient:
    "The scratch loop uses a fixed learning rate. SciPy chooses BFGS steps for this quadratic. Both seek a minimizer at x = 1.",
  prepare:
    "The training median fills the missing value in the held-out set. Its observed value 10 never enters that median.",
  scale:
    "Use the training mean and population deviation to transform unseen measurements. A constant training feature uses scale one.",
  split:
    "Reserve the last two time steps before fitting. Standardization and regression must both use only the first six rows.",
  evaluation:
    "Calculate positive scores from a three-neighbor classifier. Change the threshold and check which cells of the matrix change.",
  errors:
    "Fit a line using only four observations. Compute errors on the final three, then inspect the residuals around zero.",
  validation:
    "For each degree, refit in five folds. Compare mean squared errors on the excluded rows. Keep separate test data for a final estimate.",
};
