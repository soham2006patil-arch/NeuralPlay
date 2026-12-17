import { generate, random, type Point } from "../algorithms/data";
import { ids } from "../algorithms/models";
import { cases } from "./index";

export const levels = [
  "Beginner",
  "Beginner",
  "Intermediate",
  "Intermediate",
  "Advanced",
];
// All quantitative variables are centered on domain-specific baselines and dimensionless.
const regression = [
  [
    "Study time and marks",
    "Study hours",
    "Attendance",
    "Mark",
    "Estimate how a higher weekly study time changes the expected exam mark.",
    "Attendance may partially explain the relationship.",
  ],
  [
    "Electricity use",
    "Operating time",
    "Room temperature",
    "Energy usage",
    "Estimate daily consumption as operating time increases.",
    "A device may draw power even while idle.",
  ],
  [
    "House prices",
    "Floor area",
    "Building age",
    "Price",
    "Predict a sale price. Compare an area-only estimate with one that uses age too.",
    "Leaving out age can increase residual spread.",
  ],
  [
    "Advertising response",
    "Ad spend",
    "Seasonality index",
    "Sales lift",
    "Test whether slowing gains make high advertising budgets less effective.",
    "Curvature makes linear extrapolation unreliable.",
  ],
  [
    "Financial factor exposure",
    "Market return",
    "Style factor",
    "Asset return",
    "Measure exposure to simulated factor shocks. Inspect the residuals at extreme market values.",
    "The coefficients are synthetic and have no investment use.",
  ],
];
const classification = [
  [
    "Pass or fail",
    "Practice score",
    "Attendance",
    "Pass",
    "Find a boundary between passing and failing students.",
    "Scores measured after the exam would leak the outcome.",
  ],
  [
    "Customer purchase",
    "Browsing time",
    "Repeat visits",
    "Purchase",
    "Estimate which sessions lead to a purchase.",
    "Repeated visitors make independent sampling questionable.",
  ],
  [
    "Bank marketing response",
    "Prior contacts",
    "Engagement",
    "Response",
    "Test how a curved response region changes the ranking.",
    "A linear rule can miss distinct customer groups.",
  ],
  [
    "Overlapping materials",
    "Hardness",
    "Density",
    "Material B",
    "Distinguish two materials despite noisy measurements.",
    "Some samples are ambiguous even with both measurements.",
  ],
  [
    "Rare machine faults",
    "Vibration",
    "Heat",
    "Fault",
    "Compare missed faults and unnecessary inspections at different thresholds.",
    "A small test fold may contain only a few positive examples.",
  ],
];
const unsupervised = [
  [
    "Group planar points",
    "Horizontal position",
    "Vertical position",
    "Group",
    "Find repeated patterns in a plotted sample.",
    "The coordinate units determine distance.",
  ],
  [
    "Study habits",
    "Study time",
    "Practice frequency",
    "Profile",
    "Describe groups of students with similar schedules.",
    "A group is descriptive and says nothing about ability.",
  ],
  [
    "Customer segments",
    "Visit frequency",
    "Spend",
    "Segment",
    "Locate customer profiles without using sales labels.",
    "Different spending scales can distort geometry.",
  ],
  [
    "Fictional assets",
    "Volatility",
    "Liquidity",
    "Profile",
    "Inspect whether curved structure survives the transformation.",
    "Synthetic proximities imply no future relationship.",
  ],
  [
    "Cluster quality across scales",
    "Sensor A",
    "Sensor B",
    "Group",
    "Vary the resolution and compare compactness with coverage.",
    "Better compactness alone does not imply meaningful groups.",
  ],
];
export function exampleInfo(id: string, i: number) {
  return (
    ids[0].includes(id)
      ? regression
      : ids[1].includes(id) || id === "network"
        ? classification
        : unsupervised
  )[i];
}
export function exampleData(id: string, i: number): Point[] {
  let rng = random(97 + i),
    reg = ids[0].includes(id),
    cls = ids[1].includes(id) || id === "network";
  let kind = reg
    ? ["Trend", "Trend", "Two features", "Curve", "Two features"][i]
    : cls
      ? ["Linear", "Blobs", "Two moons", "Blobs", "Imbalanced"][i]
      : ["Groups", "Blobs", "Groups", "Two moons", "Groups"][i];
  let data = generate(
    kind,
    [28, 42, 56, 72, 110][i],
    cls && i === 3 ? 0.32 : [0.04, 0.09, 0.11, 0.1, 0.17][i],
    1,
    113 + i,
  );
  return data.map((p) => {
    if (reg)
      p.y =
        [
          0.66 * p.x + 0.18 * p.z,
          0.52 * p.x + 0.13 * p.z + 0.16,
          0.48 * p.x - 0.37 * p.z,
          0.65 * p.x - 0.4 * p.x ** 2 + 0.1 * p.z,
          0.65 * p.x + 0.16 * p.z,
        ][i] +
        (rng() - 0.5) * (0.16 + 0.09 * i);
    if (id === "pca")
      p.y = [
        0.8 * p.x + 0.2 * p.y,
        0.35 * p.x + 0.65 * p.y,
        -0.9 * p.x + 0.4 * p.y,
        p.y,
        0.9 * p.y,
      ][i];
    if (id === "dbscan" && rng() < 0.09) p.x += 0.5;
    return p;
  });
}
export function caseData(i: number): Point[] {
  let id = cases[i][1],
    d = generate(
      [
        "Blobs",
        "Two features",
        "Groups",
        "XOR",
        "Blobs",
        "Circles",
        "Two moons",
        "XOR",
        "Groups",
        "Two features",
      ][i],
      80,
      0.11,
      0.9,
      492 + i,
    );
  let rng = random(99);
  return d.map((p, j) => {
    if (id === "multiple")
      p.y =
        i === 1
          ? 0.63 * p.x - 0.3 * p.z + 0.15 * (rng() - 0.5)
          : 0.5 * p.x + 0.35 * p.z + 0.5 * (rng() - 0.5);
    if (id === "dbscan" && j % 17 === 0) {
      p.x = rng() > 0.5 ? 1 : -1;
      p.y = 0.9 - j / 45;
    }
    if (i === 3) p.c = +(p.x > 0.24 || p.y > 0.54);
    if (i === 5) {
      p.x = p.x * 0.7 + 0.18 * p.c;
      p.y = p.y * 0.45 + 0.38 * p.c;
    }
    return p;
  });
}
export const caseContexts = [
  "Each row is a prospective customer. The two response groups overlap, so lowering a cutoff may recover responses at the cost of additional calls.",
  "Each row is a sale. Compare two homes at the same area by moving along the age axis. The data generator subtracts 0.30 units for each unit of age.",
  "Each row represents one shopping history. Three loose groups are present by construction. Compare k = 2, 3 and 5 before reading a segment as a customer type.",
  "Each row describes one fictional employee. The simulator assigns departures when either workload or commute exceeds a cutoff. A shallow tree can test these rules separately.",
  "Each row contains two continuous message descriptors. The model estimates one Gaussian density per descriptor and class. A word-count model would need a different likelihood.",
  "Each row summarizes one digit. A 0 is class 0 and an 8 is class 1. The simulator uses two noisy curved bands as a proxy for shape features. This is a feature-level demonstration, with no pixel classifier.",
  "Each row represents a simulated portfolio. The two profiles curve around one another. Compare a straight margin with a radial kernel, then inspect the support vectors.",
  "Each row is a user–product pair. The simulated click depends on an interaction between the signs of two features. Individual trees can disagree near the axes.",
  "Each row describes one payment. Every seventeenth record has a deliberately extreme amount. Compare its neighborhood with dense regions before changing the radius.",
  "Each row represents a hypothetical period. The simulator uses slopes 0.50 and 0.35 with independent noise. Check whether the fitted coefficients recover these values.",
];
