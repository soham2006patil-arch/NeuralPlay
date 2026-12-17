# NeuralPlay

**Machine learning, brought to life.**

See the mathematics. Understand the model. Learn by experimenting.

NeuralPlay is a static learning laboratory for students of computer science, data science and quantitative methods. Change the inputs, inspect a numerical step, then compare the browser calculation with two Python implementations. All bundled datasets are synthetic.

![NeuralPlay homepage with an interactive two-moons classifier](docs/neuralplay.png)

[View the K-means workspace in the black theme](docs/kmeans-black.png)

## Run locally

Use a recent Node.js release compatible with Vite 8 and npm. The development machine used Node 26.8.1 and npm 11.19.0. Node 22.12 or newer is a suitable starting point.

```sh
npm ci
npm run dev
```

Open the local URL printed by Vite, normally [localhost:5173](http://localhost:5173). No environment variables, API keys, login, database, backend, Python installation or external data service are required to run the app.

### A first experiment

1. Open **Learn → Regression → Linear regression**. The initial line has both coefficients set to zero. Advance one step and compare the residuals with the change in mean squared error.
2. Choose **Final result** and drag an observation. The model recomputes the fit at the current stage. Move the learning rate and check the loss history.
3. Expand **Follow the operation in Python** to locate the corresponding numerical operation. Open **Examples** for five new datasets.
4. Try **Compare Models** on a curved regression dataset. Check held-out RMSE before concluding that a more flexible curve helps.

Use Cmd+K or Ctrl+K to search, the arrow keys to move, Enter to open and Escape to close. Search includes local definitions, exercise names, lessons, code examples and case studies.

## Implemented inventory

| Route | What works |
| --- | --- |
| `/` | Interactive two-moons classifier with dataset selection, epoch replay, architecture, loss and validation accuracy. Module illustrations, experiments, learning path and case studies. |
| `/learn` and `/learn/module/0` through `/learn/module/7` | Eight modules with 31 lesson groups. Detailed explanations, KaTeX equations, worked calculations, applications, trade-offs, revision and Python. |
| `/learn/:id` | A common teaching workspace with a topic sidebar and deep links such as `/learn/kmeans`, `/learn/logistic?tab=Python` and `/learn/algebra?topic=4`. |
| `/mathematics` | Interactive linear algebra, probability, statistics, calculus and optimization. The math and preprocessing modules together include 66 adjustable subtopic exercises. Convex and non-convex descent in two and three dimensions. |
| `/playground` | Seeded generation, point editing, local CSV mapping, distribution and correlation charts, data export and model selection. |
| `/neural-network` | Dense binary network with training worker, topology and optimizer controls, validation curves, inspection of activations and replay of a real mini-batch update. |
| `/compare` | Six binary classifiers, four regression methods and three clustering algorithms. Per-model settings, plots, predictions, held-out metrics or cluster measures, model size and timing. |
| `/evaluation` | Threshold analysis, clickable confusion cells, ROC, AUC, precision–recall, regression metrics, residual plot and fold errors. Includes a deliberately imbalanced dataset. |
| `/learn/q` | Grid world, Q-table, movement log, step-by-step updates, policy arrows, episode returns and a greedy trial. |
| `/case-studies` and `/case-studies/0` through `/case-studies/9` | Ten guided problems with descriptive statistics, data inspection, preprocessing, model fit, reference results, limitations and Python scripts. |
| `/about` | Mission, architecture and developer information. |

The 15 classical algorithms and the dense network each have five guided synthetic datasets. The exercises progress from small clear patterns to noisy, overlapping, imbalanced or multivariate inputs. Reinforcement learning has five grid-world configurations. CNN and RNN activities demonstrate fixed-weight calculations. Evaluation, math and preparation include numerical practice.

### Machine learning implementation

- **Regression** uses full-batch gradients with cached design matrices. Simple and multiple linear models include an intercept. Polynomial, ridge and lasso experiments use powers of x. Ridge adds an L2 gradient and lasso applies a soft-threshold step. Intercepts are unpenalized. A divergent run stops at its last usable fit.
- **Classification** uses sigmoid cross-entropy, Euclidean voting, Gini splits, bootstrapped feature-randomized trees, a soft-margin kernel solver and Gaussian Naive Bayes. The SVM uses a regularized constant feature and 30 coordinate sweeps. Its sigmoid score is uncalibrated. Forest predictions are hard-vote fractions. Some library implementations use different conventions.
- **Unsupervised learning** implements seeded Lloyd updates, agglomerative merging with three linkages, density expansion and a closed-form eigensystem for two-dimensional PCA. Silhouette excludes noise, gives singletons zero within an otherwise valid partition, and is unavailable for fewer than two groups or all singletons.
- **Networks** use TypeScript arrays so each scalar multiplication, activation, derivative and parameter update is inspectable. A small network at this scale does not need TensorFlow.js or GPU tensor allocation. Training supports SGD and Adam, dropout and L2. The maximum is four hidden layers of 12 units each and 300 epochs. Navigation, cancellation or reconfiguration releases the worker. The trace stores epoch checkpoints and only the last batch update of each epoch.
- **Evaluation** uses the first 80% of the seeded row order for classical supervised fits and holds out the rest. Neural training has an adjustable split. Clustering uses all input rows. Comparison timings measure fitting and snapshot construction with the browser clock and exclude playback and plotting. They are sensitive to browser scheduling and timer resolution. K-fold training uses the development subset. Undefined ratios display an em dash. For rigorous tuning use a separate validation set before a final untouched test.

### Data and privacy

The site bundles its fonts, icons, equations and content. It stores only the light or black theme preference in localStorage. There is no progress tracking, telemetry or upload endpoint. Files are parsed in the active page and datasets are discarded on navigation or reload. Use **Download CSV** before leaving to retain edits.

CSV input accepts comma-separated files up to 300 KB, 6–180 data rows, 2–30 unique, nonempty headers and complete finite numeric values within ±1 billion in the selected fields. Select a feature x and target y for regression, with optional second feature z. Classification requires two inputs x and y plus a distinct binary target c containing 0 or 1. Clustering requires just x and y. Missing fields are counted and invalid selections are rejected. Clean or encode categorical data first.

Continuous uploaded columns, including regression responses, are divided by their training maximum absolute value, using a divisor of one for a zero column. Unsupervised tasks use all rows. Extremely large held-out values are rejected. Statistics and predictions use the displayed scaled coordinates. Exports use original units and canonical column names. The holdout is the end of the supplied file. Choose a row order appropriate to the experiment. A training-only transformation used for an outer holdout is not separately recalculated inside every exploratory CV fold for an imported dataset.

## Architecture

| Location | Responsibility |
| --- | --- |
| `public/brand/` | Custom connected-N icon, favicon, and light and dark horizontal SVG wordmarks |
| `src/main.tsx`, `src/style.css` | React Router routes, theme, keyboard search, shared layout, responsive styles and Tailwind CSS |
| `src/pages/` | Home, learning, network, dataset, comparison, evaluation and case study compositions |
| `src/content/` | Curriculum and lesson schema, exercises, explanations, generated examples, cases, Python source generators and recorded homepage trace |
| `src/algorithms/` | Seeded inputs, math, CSV validation, fitting, metrics, optimization, deep-learning operations and tabular Q-learning |
| `src/engine/` | Isolated network training worker |
| `src/components/` | Playback controller and inputs, trace inspection, SVG plots, D3 contours, KaTeX, Prism Python viewer and reusable model panels |
| `src/tests/`, `e2e/`, `scripts/` | Numerical and content tests, Playwright flows, Python execution and trace generation |

The topic registry in `src/content/index.ts` maps each module to stable IDs. Each group in `lessons.ts` supplies a definition, rationale, equation, symbol explanations, strengths and limitations, complexity, ordered operations, a solved example and revision. The applications and subtopic experiments use the same IDs. Extend the registry and matching content, then add the experiment and Python generators. The tests check registry coverage and render every main lesson equation.

### Playback and visualization

The algorithms produce actual numerical snapshots. The React playback hook in `components/common.tsx` controls the current frame, timing, reverse steps, scrubbing, restart and pause. Model fitting is separate from drawing. Changing inputs recomputes the deterministic trace. A playback step can represent an optimizer iteration, neighbor vote, split, merge, projection or other algorithm-specific event. Semantic operation IDs map steps to comments in the scratch Python source.

The homepage starts paused at epoch 63 of a 100-epoch reference run. Regenerate its bundled trace with `node scripts/demo-trace.mjs` after changing the trainer or generator. A unit test checks every rounded snapshot against a fresh fit. Other demo datasets compute short traces on selection. Full network training runs in a worker. Classical fits are deliberately bounded and run in the page. Motion for React handles the introductory transition and the CSS respects reduced motion. Lucide supplies the controls, and the plots and network diagrams are custom SVG.

## Testing and production build

```sh
npm run lint
npm test
npm run build
npm run e2e
TEST_BUILD=1 npm run e2e
npm run preview
```

Playwright defaults to locally installed Google Chrome. For the bundled Chromium alternative, run `npx playwright install chromium` and set `CHROME_CHANNEL=chromium` for the test command. The normal suite starts or reuses Vite at 127.0.0.1 port 5173. The optional `TEST_BUILD=1` switch targets the existing production output on port 4173. These switches affect testing only.

### Verified on this checkout

| Check | Result |
| --- | --- |
| ESLint, TypeScript and Vite production build | Passed |
| Vitest | 73 tests passed across five files |
| Playwright against the production build | 28 tests passed in headless Chrome |
| Python | 252 complete script runs and 4,862 subtopic snippet runs completed. 204 selected numerical checks matched the TypeScript reference. |

The browser suite covers 58 routes in desktop light and mobile black layouts, the 66 foundation and preparation activities, the 75 classical practical examples, training, point edits, CSV validation, replay, navigation, search, theme, copy API calls and downloads. It does not exhaustively test every parameter combination, browser or assistive technology. See [PYTHON.md](./PYTHON.md) for dependencies, exact verification scope, tolerances and independent reproduction.

## Static deployment

Build with `npm ci` followed by `npm run build`. Vite writes the site to `dist/`. For Vercel, use the folder containing package.json as the project root, the Vite preset, the build command above and `dist` as the output directory. The root `vercel.json` routes application deep links back to `index.html`. On a different static host, configure the equivalent history fallback while serving static asset files normally. Source is hosted on [GitHub](https://github.com/soham2006patil-arch/NeuralPlay).

## Scope and remaining work

- Related concepts are grouped into 31 learning workspaces. Many individual terms are explained inside their parent lesson or worked experiment. A separate full-length page with every section for each term is still pending.
- Model examples reuse parameterized problem families. The 80 datasets are small teaching exercises. Several scenarios intentionally share inputs for comparison. The digit study uses two simulated shape descriptors to separate 0 and 8. The spam study uses message features. Neither trains on raw images or raw text.
- The full training labs cover small dense binary networks and tabular Q-learning. CNNs and RNNs are fixed-weight concept demonstrations. Custom CSV fitting is confined to the classical playground. Model comparisons use the built-in datasets.
- Python is displayed, copied and downloaded for local execution. Most scripts reproduce initial datasets and default settings, rather than all current point edits and hyperparameters. Foundation snippets use the chosen value and Q-learning supports the selected controls. High-level library highlights do not represent internal Python execution.
- Financial, healthcare and business contexts are hypothetical teaching examples. Outputs have no professional validation.
- Cross-browser certification, expert review of every derivation, and validation of every possible input combination remain open. No paid services, social links, accounts or backend are configured.

Built by Soham Sandeep Patil · B.Tech Computer Science & Engineering · ITM Skills University, Navi Mumbai.

**Built by a student, for students.**
