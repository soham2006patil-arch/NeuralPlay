import { fmt, seq, mean, variance, sum } from "../algorithms/data";
import { foundationTopics } from "./FoundationTopics";

type Slider = [
  label: string,
  value: number,
  min: number,
  max: number,
  step: number,
];
export type ExerciseResult = [
  value: number,
  equation: string,
  before?: Array<number | null>,
  after?: Array<number | null>,
];
function exercise(
  slider: Slider,
  output: string,
  meaning: string,
  formula: string,
  method: string,
  caution: string,
  calc: (x: number) => ExerciseResult,
  scratch: string,
  library: string,
) {
  return {
    slider,
    output,
    meaning,
    formula,
    method,
    caution,
    calc,
    scratch,
    library,
  };
}
export type Exercise = ReturnType<typeof exercise>;
export function snippetPair(ex: Exercise, x: number): [string, string] {
  const base = "# " + ex.slider[0] + "\nx = " + fmt(x, 8) + "\n";
  return [base + ex.scratch, "import numpy as np\n" + base + ex.library];
}

const unit: Slider = ["Input x", 2, -5, 5, 0.25];
const prob: Slider = ["Probability x", 0.4, 0, 1, 0.02];
const input: Slider = ["Observation x", 5, 1, 10, 1];
const point: Slider = ["Coordinate x", 2, -4, 4, 0.2];
const toRow = (v: number[]) => "[" + v.map((a) => fmt(a)).join(", ") + "]";
const median = (a: number[]) => {
  const b = [...a].sort((i, j) => i - j);
  return (b[Math.floor((b.length - 1) / 2)] + b[Math.floor(b.length / 2)]) / 2;
};
const mode = (a: number[]) =>
  [...new Set(a)].sort(
    (i, j) =>
      a.filter((v) => v === j).length - a.filter((v) => v === i).length ||
      i - j,
  )[0];
const factorial = (n: number) =>
  seq(n, (i) => i + 1).reduce((a, b) => a * b, 1);
export const exercises: Record<string, Exercise[]> = {
  algebra: [
    exercise(
      ["Scalar x", 2, -3, 3, 0.25],
      "Scaled first component",
      "A scalar is a single number. Multiplying a vector by one rescales every coordinate.",
      "x(3,1)=(3x,x)",
      "Apply gain x to two sensor readings. A negative gain reverses the direction.",
      "Scaling preserves the ratio of nonzero components unless x is zero.",
      (x) => [
        3 * x,
        "(" + fmt(x) + " × 3, " + fmt(x) + " × 1) = " + toRow([3 * x, x]),
        [3, 1],
        [3 * x, x],
      ],
      "print([x*a for a in (3,1)])",
      "print(x*np.array([3,1]))",
    ),
    exercise(
      point,
      "Length",
      "A vector is an ordered collection of numbers. Its length measures distance from the origin.",
      "\\|(x,3)\\|_2=\\sqrt{x^2+9}",
      "Square each coordinate of a displacement, add, then take the square root.",
      "Distances between feature vectors depend on units. Convert incompatible scales first.",
      (x) => [
        Math.hypot(x, 3),
        "√(" + fmt(x * x) + " + 9) = " + fmt(Math.hypot(x, 3)),
        [x, 0],
        [x, 3],
      ],
      "print((x*x+9)**.5)",
      "print(np.linalg.norm([x,3]))",
    ),
    exercise(
      point,
      "Resulting x coordinate",
      "Vector addition combines paired coordinates. Think of two consecutive movements.",
      "(x,1)+(2,3)=(x+2,4)",
      "Start at (x, 1), walk two units right and three up.",
      "Vectors need compatible dimensions and matching feature order.",
      (x) => [
        x + 2,
        "(" + x + " + 2, 1 + 3) = " + toRow([x + 2, 4]),
        [x, 1],
        [x + 2, 4],
      ],
      "print([a+b for a,b in zip([x,1],[2,3])])",
      "print(np.add([x,1],[2,3]))",
    ),
    exercise(
      point,
      "Distance",
      "Subtracting vectors gives the displacement from the second point to the first.",
      "\\|(x,1)-(2,3)\\|=\\sqrt{(x-2)^2+4}",
      "A nearest-neighbor search computes each coordinate difference and then measures its length.",
      "Swapping points changes the displacement sign but preserves its length.",
      (x) => [
        Math.hypot(x - 2, 2),
        toRow([x - 2, -2]) + " → √(" + fmt((x - 2) ** 2) + " + 4)",
        [x, 1],
        [x - 2, -2],
      ],
      "print(((x-2)**2+4)**.5)",
      "print(np.linalg.norm(np.subtract([x,1],[2,3])))",
    ),
    exercise(
      point,
      "Weighted sum",
      "The dot product adds component-wise products. A neuron uses it to weight its inputs.",
      "(x,2)\\cdot(3,-1)=3x-2",
      "Multiply each feature by its weight and sum the contributions.",
      "A zero product means perpendicular directions for nonzero vectors. Vector length also affects this score.",
      (x) => [
        3 * x - 2,
        "3 × " + x + " + (−1) × 2 = " + fmt(3 * x - 2),
        [x, 2],
        [3 * x, -2],
      ],
      "print(sum(a*b for a,b in zip([x,2],[3,-1])))",
      "print(np.dot([x,2],[3,-1]))",
    ),
    exercise(
      unit,
      "Column mean",
      "A matrix is a rectangular array. In a data matrix each row often represents an observation.",
      "X=\\begin{bmatrix}x&2\\\\4&1\\end{bmatrix}",
      "Read the first feature down the rows of X. Its typical value here is the column mean.",
      "Averages of category identifiers rarely carry meaning.",
      (x) => [
        (x + 4) / 2,
        "Column 1 → (" + x + " + 4) ÷ 2 = " + fmt((x + 4) / 2),
        [x, 4],
        [2, 1],
      ],
      "X=[[x,2],[4,1]]\nprint(sum(r[0] for r in X)/len(X))",
      "print(np.mean([[x,2],[4,1]],axis=0)[0])",
    ),
    exercise(
      unit,
      "Top-left entry",
      "Matrix multiplication composes linear operations. Every output entry is a row–column dot product.",
      "\\begin{bmatrix}x&2\\\\1&0\\end{bmatrix}\\begin{bmatrix}3&1\\\\4&2\\end{bmatrix}",
      "Match row one with column one. Repeat for each row and column pair.",
      "The inner dimensions must agree. Exchanging the factors can change the result.",
      (x) => [
        3 * x + 8,
        "(" + x + " × 3) + (2 × 4) = " + fmt(3 * x + 8) + ". Row 2 is [3, 1].",
        [x, 2],
        [3 * x + 8, x + 4],
      ],
      "A=[[x,2],[1,0]]\nB=[[3,1],[4,2]]\nprint([[sum(a*b for a,b in zip(r,c)) for c in zip(*B)] for r in A])",
      "print(np.array([[x,2],[1,0]]) @ [[3,1],[4,2]])",
    ),
    exercise(
      unit,
      "First column sum after transpose",
      "Transposition exchanges rows and columns while keeping individual values unchanged.",
      "\\begin{bmatrix}x&3\\\\2&4\\end{bmatrix}^{T}=\\begin{bmatrix}x&2\\\\3&4\\end{bmatrix}",
      "The first row becomes column one. Sum its two entries. Transposing feature tables makes feature-wise operations convenient.",
      "Transposing twice restores the original. A transpose is generally different from an inverse.",
      (x) => [
        x + 3,
        "First row of X → first column of Xᵀ → " + x + " + 3 = " + fmt(x + 3),
        [x, 3],
        [x, 2],
      ],
      "T=list(zip(*[[x,3],[2,4]]))\nprint(T,sum(row[0] for row in T))",
      "T=np.array([[x,3],[2,4]]).T\nprint(T,T[:,0].sum())",
    ),
    exercise(
      ["Horizontal shear x", 0.5, -2, 2, 0.1],
      "Transformed x coordinate",
      "A matrix transformation maps a vector to a new vector. A shear shifts horizontally in proportion to height.",
      "\\begin{bmatrix}1&x\\\\0&1\\end{bmatrix}\\binom{1}{2}=\\binom{1+2x}{2}",
      "For image augmentation, keep the vertical coordinate fixed and add x times height to horizontal position.",
      "This shear preserves area but changes lengths.",
      (x) => [
        1 + 2 * x,
        "1 + 2 × " + x + " = " + fmt(1 + 2 * x),
        [1, 2],
        [1 + 2 * x, 2],
      ],
      "print([1+2*x,2])",
      "print(np.array([[1,x],[0,1]]) @ [1,2])",
    ),
    exercise(
      ["Coupling x", 1, -2, 2, 0.1],
      "Eigenvalue of (1, 1)",
      "An eigenvector is a nonzero vector whose matrix image is a scalar multiple of itself. That scalar is its eigenvalue.",
      "\\begin{bmatrix}2&x\\\\x&2\\end{bmatrix}\\binom11=(2+x)\\binom11",
      "Both output coordinates equal 2 + x. For covariance matrices, large eigenvalues mark directions of high variation.",
      "Some real matrices have no real eigenvector. This example is symmetric and always has real eigenvalues.",
      (x) => [
        2 + x,
        "(2 + " + x + ", " + x + " + 2) = " + fmt(2 + x) + " × (1, 1)",
        [1, 1],
        [2 + x, 2 + x],
      ],
      "a,b=2+x,x+2\nprint(a if a==b else None)",
      "A=np.array([[2,x],[x,2]])\nv=np.ones(2)\nprint(v@A@v/(v@v))\nprint(np.linalg.eigvalsh(A))",
    ),
    exercise(
      ["Lower-left element x", 2, -4, 4, 0.2],
      "Second pivot",
      "A decomposition factors one matrix into simpler matrices. LU uses lower and upper triangular factors for solving linear systems.",
      "\\begin{bmatrix}2&1\\\\x&3\\end{bmatrix}=\\begin{bmatrix}1&0\\\\x/2&1\\end{bmatrix}\\begin{bmatrix}2&1\\\\0&3-x/2\\end{bmatrix}",
      "To eliminate x below the first pivot, subtract x/2 times row one from row two. The bottom-right entry becomes the next pivot.",
      "A zero first pivot can require row exchanges. This example uses a fixed first pivot of two.",
      (x) => [
        3 - x / 2,
        "Row 2 − " + fmt(x / 2) + " × row 1 = " + toRow([0, 3 - x / 2]),
        [x, 3],
        [0, 3 - x / 2],
      ],
      "L=[[1,0],[x/2,1]]\nU=[[2,1],[0,3-x/2]]\nprint(L,U)",
      "from scipy.linalg import lu\nP,L,U=lu([[2,1],[x,3]])\n# Pivoting can change factors\nprint(P,L,U,P@L@U)",
    ),
  ],
  probability: [
    exercise(
      ["Winning faces x", 2, 0, 6, 1],
      "Probability",
      "A sample space contains all possible outcomes. An event selects some of them.",
      "P(A)=|A|/6",
      "For a fair die the event A includes faces 1 through x. Divide the count of favorable outcomes by six.",
      "Counting only works for equally likely outcomes.",
      (x) => [
        x / 6,
        "{" +
          seq(x, (i) => i + 1).join(", ") +
          "} → " +
          x +
          " / 6 = " +
          fmt(x / 6),
      ],
      "print(len(range(1,x+1))/6)",
      "from scipy.stats import randint\nprint(randint.cdf(x,1,7))",
    ),
    exercise(
      ["Rainy days with delays x", 3, 0, 10, 1],
      "Conditional probability",
      "Conditional probability measures the chance of one event after restricting to another event.",
      "P(D\\mid R)=P(D\\cap R)/P(R)",
      "Of 30 days, 10 had rain R and x had both rain and a delay D. Use only rainy days in the denominator.",
      "Conditioning on an event of probability zero leaves this ratio undefined.",
      (x) => [x / 10, "(" + x + " / 30) ÷ (10 / 30) = " + fmt(x / 10)],
      "print((x/30)/(10/30))",
      "print(np.mean(np.arange(10)<x))",
    ),
    exercise(
      ["Joint probability x", 0.25, 0, 0.5, 0.01],
      "Dependence gap",
      "Independent events do not change each other’s probability when observed. Their joint probability factors.",
      "P(A\\cap B)-P(A)P(B)",
      "Two sensors each activate half the time. Compare the joint frequency x with the product of their marginal probabilities.",
      "A nonzero gap implies dependence. It cannot by itself establish causation.",
      (x) => [
        x - 0.25,
        x +
          " − 0.5 × 0.5 = " +
          fmt(x - 0.25) +
          (x === 0.25 ? " · independent" : " · dependent"),
      ],
      "print(x-.5*.5)",
      "p=np.array([[x,.5-x],[.5-x,x]])\nprint(x-p[1].sum()*p[:,1].sum())",
    ),
    exercise(
      ["Prior defect probability x", 0.1, 0, 1, 0.01],
      "Posterior probability",
      "Bayes’ theorem updates a prior belief by comparing the evidence under competing hypotheses.",
      "P(D\\mid A)=\\frac{0.9x}{0.9x+0.1(1-x)}",
      "A factory alarm A detects 90% of defects D and triggers on 10% of good parts. Divide true alarms by all alarms.",
      "Ignoring the base rate x exaggerates the importance of alarms for rare defects.",
      (x) => [
        (0.9 * x) / (0.8 * x + 0.1),
        fmt(0.9 * x) + " ÷ (" + fmt(0.9 * x) + " + " + fmt(0.1 * (1 - x)) + ")",
      ],
      "print(.9*x/(.9*x+.1*(1-x)))",
      "joint=np.array([x,1-x])*[.9,.1]\nprint(joint[0]/joint.sum())",
    ),
    exercise(
      ["Observed die face x", 4, 1, 6, 1],
      "Payout",
      "A random variable maps each possible outcome to a number. Here the outcome is one die face.",
      "Y(x)=2x-3",
      "Pay three tokens and receive twice the observed face value. Subtract the cost to calculate net payout Y.",
      "A single observed payout differs from the average over repeated trials.",
      (x) => [2 * x - 3, "2 × " + x + " − 3 = " + (2 * x - 3)],
      "print(2*x-3)",
      "print(np.arange(-1,10,2)[x-1])",
    ),
    exercise(
      prob,
      "Expected payout",
      "Expected value is the probability-weighted mean of outcomes.",
      "E[Y]=5x-2(1-x)",
      "Gain five tokens with chance x or lose two otherwise. Sum the two weighted payouts.",
      "An average over many plays can conceal a large chance of a loss.",
      (x) => [
        7 * x - 2,
        fmt(5 * x) + " − " + fmt(2 * (1 - x)) + " = " + fmt(7 * x - 2),
      ],
      "print(5*x-2*(1-x))",
      "print(np.average([5,-2],weights=[x,1-x]))",
    ),
    exercise(
      prob,
      "Variance",
      "Variance is the mean squared distance from the expected value.",
      "\\mathrm{Var}(Y)=x(1-x)^2+(1-x)x^2",
      "A switch equals one with chance x and zero otherwise. Its mean is x. Square each deviation, then weight by probability.",
      "Variance is measured in squared units. It peaks here at equal odds.",
      (x) => [
        x * (1 - x),
        fmt(x * (1 - x) ** 2, 5) +
          " + " +
          fmt((1 - x) * x * x, 5) +
          " = " +
          fmt(x * (1 - x), 5),
      ],
      "print(x*(1-x)**2+(1-x)*x**2)",
      "from scipy.stats import bernoulli\nprint(bernoulli.var(x))",
    ),
    exercise(
      ["Ticket count x", 2, 0, 3, 1],
      "Cumulative probability",
      "A probability distribution allocates total mass one across outcomes. The cumulative distribution adds up everything at or below a threshold.",
      "F(x)=P(Y\\le x)",
      "Daily tickets Y have probabilities [0.1, 0.3, 0.4, 0.2] for counts zero through three. Add probabilities through x.",
      "A cumulative distribution never decreases. A density can exceed one because areas, rather than heights, give probabilities.",
      (x) => {
        let p = [0.1, 0.3, 0.4, 0.2];
        return [
          sum(p.slice(0, x + 1)),
          p.slice(0, x + 1).join(" + "),
          p,
          seq(4, (i) => sum(p.slice(0, i + 1))),
        ];
      },
      "print(sum([.1,.3,.4,.2][:x+1]))",
      "print(np.cumsum([.1,.3,.4,.2])[x])",
    ),
    exercise(
      ["Outcome x", 1, 0, 1, 1],
      "Probability mass",
      "A Bernoulli variable models one success or failure. A success has value one.",
      "P(Y=x)=0.7^x\\,0.3^{1-x}",
      "A component passes with chance 0.7. Switch x to compare the probability of passing and failing.",
      "Both outcomes must cover every possibility without overlap.",
      (x) => [x ? 0.7 : 0.3, x ? "Pass → 0.7" : "Fail → 1 − 0.7 = 0.3"],
      "print(.7**x*.3**(1-x))",
      "from scipy.stats import bernoulli\nprint(bernoulli.pmf(x,.7))",
    ),
    exercise(
      ["Successes x", 3, 0, 8, 1],
      "Probability mass",
      "A binomial distribution counts successes in a fixed number of independent trials with the same probability.",
      "P(Y=x)=\\binom8x0.4^x0.6^{8-x}",
      "For eight tests with pass chance 0.4, multiply the probability of one ordering by the number of ways to place x passes.",
      "Correlated tests or changing pass rates break this model.",
      (x) => {
        let ways = factorial(8) / factorial(x) / factorial(8 - x);
        return [
          ways * 0.4 ** x * 0.6 ** (8 - x),
          ways + " × 0.4^" + x + " × 0.6^" + (8 - x),
        ];
      },
      "from math import comb\nprint(comb(8,x)*.4**x*.6**(8-x))",
      "from scipy.stats import binom\nprint(binom.pmf(x,8,.4))",
    ),
    exercise(
      ["Standard score x", 1, -4, 4, 0.1],
      "Density",
      "A normal distribution is a symmetric continuous model characterized by mean and variance.",
      "f(x)=\\frac{e^{-x^2/2}}{\\sqrt{2\\pi}}",
      "Measure a sensor error x in standard deviations from its mean. The standard normal has mean zero and variance one.",
      "Density is height. Integrate over an interval to get a probability. Heavy-tailed errors can make normal assumptions misleading.",
      (x) => [
        Math.exp((-x * x) / 2) / Math.sqrt(2 * Math.PI),
        "exp(" + fmt((-x * x) / 2) + ") ÷ √(2π)",
      ],
      "from math import exp,sqrt,pi\nprint(exp(-x*x/2)/sqrt(2*pi))",
      "from scipy.stats import norm\nprint(norm.pdf(x))",
    ),
    exercise(
      ["Wait threshold x", 3, -1, 7, 0.1],
      "Cumulative probability",
      "A continuous uniform distribution has constant density over a finite interval. Equal lengths have equal probability inside the interval.",
      "P(Y\\le x)=\\min(1,\\max(0,x/6))",
      "Suppose wait Y is uniform from zero to six minutes. Divide the included interval length by six.",
      "Uniformity requires no preferred location inside the interval. Check the endpoints.",
      (x) => [
        Math.min(1, Math.max(0, x / 6)),
        fmt(Math.min(6, Math.max(0, x))) + " minutes ÷ 6 minutes",
      ],
      "print(min(1,max(0,x/6)))",
      "from scipy.stats import uniform\nprint(uniform.cdf(x,loc=0,scale=6))",
    ),
    exercise(
      ["Arrivals x", 2, 0, 12, 1],
      "Probability mass",
      "A Poisson variable counts independent arrivals during a fixed window at a constant average rate.",
      "P(Y=x)=e^{-3}3^x/x!",
      "At an average of three arrivals per hour, raise three to the count and divide by its factorial, then multiply by the exponential term.",
      "Clustering and changing arrival rates can produce more variation than Poisson predicts.",
      (x) => [
        (Math.exp(-3) * 3 ** x) / factorial(x),
        "exp(−3) × " + 3 ** x + " ÷ " + factorial(x),
      ],
      "from math import exp,factorial\nprint(exp(-3)*3**x/factorial(x))",
      "from scipy.stats import poisson\nprint(poisson.pmf(x,3))",
    ),
  ],
  statistics: [
    exercise(
      input,
      "Mean",
      "The arithmetic mean is the balance point of a list of values.",
      "\\bar y=(2+4+6+x)/4",
      "Average four delivery times in minutes by summing them and dividing by four.",
      "Each observation has equal weight. Extreme delays pull the mean toward them.",
      (x) => [
        (12 + x) / 4,
        fmt(12 + x) + " ÷ 4 = " + fmt((12 + x) / 4),
        [2, 4, 6, x],
        Array(4).fill((12 + x) / 4),
      ],
      "a=[2,4,6,x]\nprint(sum(a)/len(a))",
      "print(np.mean([2,4,6,x]))",
    ),
    exercise(
      input,
      "Median",
      "The median is a middle value of ordered observations. With an odd count, exactly one position is central.",
      "\\operatorname{med}(y)=y_{(3)}\\quad(n=5)",
      "Sort the five prices, then take the third smallest. This reduces the influence of extreme values.",
      "With an even count we average the two central values. Sorting discards original order.",
      (x) => {
        let a = [1, 3, x, 7, 8],
          b = [...a].sort((u, v) => u - v);
        return [b[2], toRow(b) + " → third entry " + b[2], a, b];
      },
      "print(sorted([1,3,x,7,8])[2])",
      "print(np.median([1,3,x,7,8]))",
    ),
    exercise(
      ["Count of category 2", 3, 1, 7, 1],
      "Smallest mode",
      "A mode is a value with the highest frequency. It also works for unordered categories.",
      "\\operatorname{mode}=\\arg\\max_k n_k",
      "Category 1 appears four times and category 2 appears x times. Compare counts n for each category k.",
      "Several categories can tie. We display the smaller code on ties and explain the ambiguity.",
      (x) => [
        x > 4 ? 2 : 1,
        "Counts [4, " +
          x +
          "] → " +
          (x === 4 ? "both modes" : x > 4 ? "category 2" : "category 1"),
      ],
      "a=[1]*4+[2]*x\nprint(max(sorted(set(a)),key=a.count))",
      "from scipy.stats import mode\nprint(mode([1]*4+[2]*x).mode)",
    ),
    exercise(
      input,
      "Population SD",
      "Standard deviation is the positive square root of variance, or zero for constant data. It puts spread back in the original units.",
      "\\sigma=\\sqrt{\\frac1n\\sum_i(y_i-\\bar y)^2}",
      "Use the four values as the entire population. Subtract the mean, square each deviation, average, then take the root.",
      "When estimating population variance from an independent sample with unknown mean, divide the sum of squares by n − 1.",
      (x) => {
        let a = [2, 4, 6, x],
          m = mean(a),
          v = variance(a);
        return [
          Math.sqrt(v),
          "Mean " + fmt(m) + " → variance " + fmt(v) + " → √" + fmt(v),
          a,
          a.map((y) => (y - m) ** 2),
        ];
      },
      "a=[2,4,6,x]\nm=sum(a)/4\nprint((sum((v-m)**2 for v in a)/4)**.5)",
      "print(np.std([2,4,6,x],ddof=0))",
    ),
    exercise(
      unit,
      "Population covariance",
      "Covariance is an average product of deviations. It records whether two quantities tend to vary together.",
      "\\operatorname{Cov}(U,V)=E[(U-EU)(V-EV)]",
      "For paired features U = [1,2,3] and V = [1,3,x], center each column and average the three products.",
      "Magnitude depends on both units. A zero covariance may hide nonlinear dependence.",
      (x) => [
        (x - 1) / 3,
        "Centered U = [−1, 0, 1] → (−1 + " + x + ") ÷ 3",
        [1, 3, x],
        [0, 1, 2].map((i) => (i - 1) * ([1, 3, x][i] - (4 + x) / 3)),
      ],
      "a,b=[1,2,3],[1,3,x]\nprint(sum((i-2)*(j-sum(b)/3) for i,j in zip(a,b))/3)",
      "print(np.cov([1,2,3],[1,3,x],ddof=0)[0,1])",
    ),
    exercise(
      unit,
      "Pearson correlation",
      "Correlation divides covariance by the product of standard deviations. It measures linear association on a scale from −1 to +1.",
      "r=\\frac{\\operatorname{Cov}(U,V)}{\\sigma_U\\sigma_V}",
      "Pair U = [1,2,3] with V = [1,3,x]. Center each, calculate population covariance, then divide by the product of their spreads.",
      "A constant feature makes correlation undefined. Correlation alone gives no causal conclusion.",
      (x) => {
        let den = Math.sqrt((2 / 3) * variance([1, 3, x]));
        return [
          (x - 1) / 3 / den,
          fmt((x - 1) / 3) + " ÷ " + fmt(den),
          [1, 2, 3],
          [1, 3, x],
        ];
      },
      "a=[-1,0,1]\nb=[v-(4+x)/3 for v in [1,3,x]]\nprint(sum(i*j for i,j in zip(a,b))/(2*sum(j*j for j in b))**.5)",
      "print(np.corrcoef([1,2,3],[1,3,x])[0,1])",
    ),
    exercise(
      ["Sample size x", 5, 1, 10, 1],
      "Sample mean",
      "A sample is a subset or sequence of observations used to learn about a larger population.",
      "\\bar y_x=\\frac1x\\sum_{i=1}^x y_i",
      "Take a prefix of a fixed shuffled order [8,1,3,5,2,9,4,7,6,10]. Compare its mean with the full population mean of 5.5.",
      "A longer sample can still give a worse result in one run. The sampling design determines which populations it represents.",
      (x) => {
        let a = [8, 1, 3, 5, 2, 9, 4, 7, 6, 10].slice(0, x);
        return [mean(a), toRow(a) + " → " + sum(a) + " ÷ " + x];
      },
      "a=[8,1,3,5,2,9,4,7,6,10][:x]\nprint(sum(a)/x)",
      "print(np.mean([8,1,3,5,2,9,4,7,6,10][:x]))",
    ),
    exercise(
      ["Observed successes x", 11, 0, 20, 1],
      "Estimated success rate",
      "An estimator is a rule that uses observations to approximate an unknown population parameter.",
      "\\hat p=x/20",
      "In 20 independent trials with the same chance p, count successes and divide by 20. This proportion maximizes the binomial likelihood.",
      "A sample estimate is uncertain, even when all outcomes agree.",
      (x) => [x / 20, x + " successes ÷ 20 trials = " + fmt(x / 20)],
      "print(x/20)",
      "print(np.mean(np.arange(20)<x))",
    ),
    exercise(
      ["Sample size x", 25, 4, 100, 1],
      "95% margin of error",
      "A confidence interval is produced by a procedure that covers the true parameter in a specified fraction of repeated samples.",
      "\\bar y\\pm1.96\\,\\sigma/\\sqrt{x}",
      "Assume independent normal observations with known population SD σ = 5 and observed mean 20. Multiply the standard error by the approximate 95% critical value.",
      "Coverage applies to the repeated procedure. Unknown spread requires a different calculation, such as a t interval.",
      (x) => {
        let d = (1.96 * 5) / Math.sqrt(x);
        return [d, "20 ± " + fmt(d) + " → " + toRow([20 - d, 20 + d])];
      },
      "margin=1.96*5/x**.5\nprint(20-margin,20+margin)",
      "from scipy.stats import norm\n# Exact normal quantile\nprint(norm.interval(.95,loc=20,scale=5/x**.5))",
    ),
    exercise(
      ["Observed mean x", 22, 16, 24, 0.1],
      "Test statistic z",
      "A hypothesis test compares an observed statistic with what a specified null model predicts.",
      "z=\\frac{x-20}{5/\\sqrt{25}}",
      "Test whether the population mean equals 20 using 25 independent normal observations with known SD 5. Reject the null when |z| exceeds approximately 1.96 for a two-sided 5% test.",
      "Failing to reject leaves the question open. A p-value measures extremeness under the null, not the probability the null is true.",
      (x) => [
        x - 20,
        "(" +
          x +
          " − 20) ÷ 1 = " +
          fmt(x - 20) +
          " → " +
          (Math.abs(x - 20) > 1.96 ? "reject" : "do not reject"),
      ],
      "z=(x-20)/(5/25**.5)\nprint(z,abs(z)>1.96)",
      "from scipy.stats import norm\nz=x-20\nprint(z,2*norm.sf(abs(z))<.05)",
    ),
  ],
  calculus: [
    exercise(
      unit,
      "Output",
      "A function associates each allowed input with exactly one output. A linear predictor with an intercept is an affine function.",
      "f(x)=2x+1",
      "A machine consumes one unit of standby power plus two units per unit of load x. Multiply first and add the baseline.",
      "The algebra permits negative inputs. A physical interpretation needs nonnegative loads.",
      (x) => [2 * x + 1, "2 × " + x + " + 1 = " + fmt(2 * x + 1)],
      "def f(x):\n    return 2*x+1\nprint(f(x))",
      "print(np.polyval([2,1],x))",
    ),
    exercise(
      ["Offset h", 0.2, -1, 1, 0.01],
      "Secant slope or limit",
      "A limit is the value approached as an input nears a chosen point. It can exist even when the original expression is undefined there.",
      "\\lim_{h\\to0}\\frac{(2+h)^2-4}{h}=\\lim_{h\\to0}(4+h)=4",
      "Use the slider as h. Expand the square and cancel h for nonzero offsets. Approach zero from either side.",
      "At h = 0 only the continuous extension is shown. Direct division would give 0/0.",
      (x) => [4 + x, x ? "4 + " + x + " = " + fmt(4 + x) : "h = 0 → limit 4"],
      "h=x\nprint(((2+h)**2-4)/h if h else 4)",
      "print(np.polyval([1,4],x))",
    ),
    exercise(
      unit,
      "Derivative",
      "The derivative is the limiting change in output per unit change in input. It gives the tangent slope.",
      "f(x)=x^2,\\qquad f\\prime(x)=2x",
      "Expand (x + h)², subtract x², divide by h and take h toward zero. The term h vanishes.",
      "A zero derivative identifies a stationary point, which need not be a minimum for other functions.",
      (x) => [2 * x, "2 × " + x + " + h → " + fmt(2 * x)],
      "h=1e-5\nprint(((x+h)**2-(x-h)**2)/(2*h))",
      "print(np.polyval(np.polyder([1,0,0]),x))",
    ),
    exercise(
      unit,
      "Partial derivative in x",
      "A partial derivative changes a single coordinate while holding all others fixed.",
      "f=x^2+xy,\\qquad \\partial_x f=2x+y",
      "Set y = 3. Differentiate the square and product separately, treating y as a constant.",
      "If y changes along with x, this partial derivative omits part of the change.",
      (x) => [2 * x + 3, "2 × " + x + " + 3 = " + fmt(2 * x + 3)],
      "def f(x,y):\n    return x*x+x*y\nh=1e-5\nprint((f(x+h,3)-f(x-h,3))/(2*h))",
      "print(np.polyval(np.polyder([1,3,0]),x))",
    ),
    exercise(
      unit,
      "Composite derivative",
      "The chain rule multiplies sensitivities along a sequence of functions. A neural network backpropagates error this way.",
      "u=2x+1,\\quad y=u^2,\\quad dy/dx=2u\\cdot2",
      "First calculate the inner output u. Multiply the outer slope 2u by the inner slope 2.",
      "When several paths lead to the same output, add the path contributions.",
      (x) => [
        4 * (2 * x + 1),
        "u = " + fmt(2 * x + 1) + " → " + fmt(2 * (2 * x + 1)) + " × 2",
      ],
      "u=2*x+1\nprint(2*u*2)",
      "u=np.poly1d([2,1])\nprint((u**2).deriv()(x))",
    ),
    exercise(
      unit,
      "Gradient magnitude",
      "The gradient collects all first partial derivatives of a scalar output into a vector. It points toward steepest local increase in Euclidean space.",
      "f=x^2+y^2,\\quad\\nabla f=(2x,2y)",
      "Hold y = 1. Compute both partials and measure the length of the gradient. The opposite direction is used for descent.",
      "At a stationary point the gradient gives no direction.",
      (x) => [
        Math.hypot(2 * x, 2),
        "Gradient " +
          toRow([2 * x, 2]) +
          " → length " +
          fmt(Math.hypot(2 * x, 2)),
        [x, 1],
        [2 * x, 2],
      ],
      "print(((2*x)**2+4)**.5)",
      "print(np.linalg.norm(2*np.array([x,1])))",
    ),
    exercise(
      unit,
      "Squared loss",
      "Optimization searches for the input that gives the best objective value. A loss function assigns a cost to a prediction.",
      "L(x)=(x-2)^2,\\quad L\\prime(x)=2(x-2)",
      "Predict a target of two. Move the input until the derivative vanishes. Since a square cannot be negative, zero loss certifies a global minimum.",
      "Some objectives have several local minima. Check the domain and boundaries too.",
      (x) => [
        (x - 2) ** 2,
        "Residual " + fmt(x - 2) + " → slope " + fmt(2 * (x - 2)),
      ],
      "print((x-2)**2,2*(x-2))",
      "from scipy.optimize import minimize_scalar\nprint(np.square(x-2),minimize_scalar(lambda v:(v-2)**2).x)",
    ),
  ],
  gradient: [
    exercise(
      ["Start x", 0.8, -1, 1, 0.05],
      "Next parameter",
      "Gradient descent subtracts a fraction of the loss gradient from each parameter.",
      "x_{t+1}=x_t-\\eta\\nabla L(x_t)",
      "On L(x) = x² the gradient is 2x. With step size η = 0.2, subtract 0.4x from the current parameter at iteration t.",
      "A step large enough to cross a valley can make convergence slower or unstable.",
      (x) => [0.6 * x, x + " − 0.2 × " + fmt(2 * x) + " = " + fmt(0.6 * x)],
      "print(x-.2*2*x)",
      "print(x-.2*np.polyval(np.polyder([1,0,0]),x))",
    ),
    exercise(
      ["Single target y", 0.5, -1, 1, 0.05],
      "Next parameter",
      "Stochastic gradient descent uses a randomly selected observation for each gradient estimate.",
      "w_{t+1}=w_t-0.2\\,2(w_t-y)",
      "For initial prediction w = 0.8 and observed target y, estimate the gradient of squared loss using just this observation.",
      "The single-example estimate can move uphill on the full dataset.",
      (x) => [0.8 - 0.4 * (0.8 - x), "0.8 − 0.2 × " + fmt(2 * (0.8 - x))],
      "w=.8\nprint(w-.2*2*(w-x))",
      "print(.8-.2*np.gradient(np.square(np.array([.7,.8,.9])-x),.1)[1])",
    ),
    exercise(
      ["Batch size x", 2, 1, 4, 1],
      "Next parameter",
      "Mini-batch descent averages several sample gradients before stepping.",
      "w_{t+1}=w_t-\\frac{0.2}{x}\\sum_{i=1}^x 2(w_t-y_i)",
      "For w = 0.8 use the first x targets of [−0.5, 0, 0.5, 0]. Compare the update as the batch grows.",
      "Larger batches reduce sampling noise under independent draws but cost more per update.",
      (x) => {
        let a = [-0.5, 0, 0.5, 0].slice(0, x).map((y) => 2 * (0.8 - y));
        return [
          0.8 - 0.2 * mean(a),
          "Gradients " + toRow(a) + " → mean " + fmt(mean(a)),
        ];
      },
      "a=[-.5,0,.5,0][:x]\nprint(.8-.2*sum(2*(.8-y) for y in a)/x)",
      "print(.8-.2*np.mean(2*(.8-np.array([-.5,0,.5,0][:x]))))",
    ),
    exercise(
      ["Learning rate η", 0.2, 0.01, 1.4, 0.01],
      "Next loss",
      "The learning rate scales how far each update travels along the negative gradient.",
      "L_{t+1}=(0.8-1.6\\eta)^2",
      "A parameter of 0.8 has slope 1.6 under squared loss. Compare the new cost with 0.64 as η changes.",
      "Here η above 0.5 overshoots and η above 1 diverges. Other losses have different stable ranges.",
      (x) => [
        (0.8 - 1.6 * x) ** 2,
        "Next x = " + fmt(0.8 - 1.6 * x) + " → square it",
      ],
      "print((.8-1.6*x)**2)",
      "print(np.square(.8-1.6*x))",
    ),
    exercise(
      ["Past velocity", 0.4, -1, 1, 0.05],
      "Next parameter",
      "Momentum retains a decaying sum of past gradients so persistent directions accumulate.",
      "v_{t+1}=0.9v_t+g_t,\\quad w_{t+1}=w_t-0.2v_{t+1}",
      "The current gradient g is 1.6 at w = 0.8. Add 90% of the past velocity before updating.",
      "Velocity can continue past a minimum and cause oscillations.",
      (x) => [
        0.8 - 0.2 * (0.9 * x + 1.6),
        "v = " + fmt(0.9 * x + 1.6) + " → 0.8 − 0.2v",
      ],
      "v=.9*x+1.6\nprint(.8-.2*v)",
      "print(.8-.2*np.dot([.9,1],[x,1.6]))",
    ),
    exercise(
      ["First gradient g", 1.6, -2, 2, 0.05],
      "Next parameter",
      "Adam tracks exponential averages of gradients and squared gradients. It corrects their initial bias and scales the update coordinate by coordinate.",
      "w_{t+1}=w_t-\\eta\\,\\hat m_t/(\\sqrt{\\hat v_t}+10^{-8})",
      "On the first step from w = 0.8 with rate η = 0.2, corrected mean m equals g and corrected second moment v equals g².",
      "The first step mostly depends on sign. Later steps depend on the gradient history.",
      (x) => [
        0.8 - (0.2 * x) / (Math.abs(x) + 1e-8),
        "Corrected moments " + toRow([x, x * x]) + " → 0.8 − 0.2g / (|g| + ε)",
      ],
      "m=.1*x\nv=.001*x*x\nprint(.8-.2*(m/.1)/((v/.001)**.5+1e-8))",
      "print(.8-.2*x/(np.sqrt(x*x)+1e-8))",
    ),
    exercise(
      ["Start x", -0.7, -1, 1, 0.05],
      "Non-convex loss",
      "A local minimum is best within a neighborhood. A global minimum is best across the entire domain.",
      "L(x)=(x^2-0.36)^2+0.06x+0.05",
      "The quartic creates two valleys and the linear term tilts them. Compare the cost near x = −0.6 with the cost near +0.6.",
      "Descent from the right can settle in the higher valley. Trying multiple starting points can help.",
      (x) => [
        (x * x - 0.36) ** 2 + 0.06 * x + 0.05,
        fmt((x * x - 0.36) ** 2) + " + " + fmt(0.06 * x) + " + 0.05",
      ],
      "print((x*x-.36)**2+.06*x+.05)",
      "print(np.polyval([1,0,-.72,.06,.1796],x))",
    ),
  ],
  prepare: [
    exercise(
      ["Study hours x", 3, 0, 8, 0.5],
      "Predicted mark",
      "A feature is an input available at prediction time. A target is the outcome to estimate.",
      "\\hat y=40+6x",
      "Use hours x as the feature and marks y as the target. This illustrative rule increases the predicted mark by six points per hour.",
      "This rule is assumed for illustration. It cannot establish a causal effect of studying.",
      (x) => [
        40 + 6 * x,
        "40 + 6 × " + x + " = " + fmt(40 + 6 * x),
        [1, 2, x],
        [46, 52, 40 + 6 * x],
      ],
      "print([40+6*h for h in [1,2,x]])",
      "print(40+6*np.array([1,2,x]))",
    ),
    exercise(
      ["Item count x", 2, 1, 5, 1],
      "Line total",
      "Numerical features measure quantities. Categorical features identify groups whose names have no arithmetic meaning.",
      "T_i=p(c_i)n_i",
      "A shelf has categories A and B with prices p(A) = 4 and p(B) = 7. Multiply each quantity n by its category price p. Change the second row quantity x.",
      "A numeric category ID can look like a measurement. Use an explicit lookup when a price is defined by category.",
      (x) => [
        7 * x,
        "Category B → unit price 7 → 7 × " + x,
        [1, x, 2],
        [4, 7 * x, 8],
      ],
      'p={"A":4,"B":7}\nprint([p[c]*n for c,n in zip("ABA",[1,x,2])])',
      'import pandas as pd\nprint(pd.Series(list("ABA")).map({"A":4,"B":7})*[1,x,2])',
    ),
    exercise(
      ["Unavailable entries x", 2, 0, 6, 1],
      "Missing fraction",
      "A missing value records the absence of a measurement. A binary indicator preserves information about where gaps occurred.",
      "r=x/6",
      "Flag unavailable readings with one and observed readings with zero. Average the six indicators to find the missing rate r.",
      "Replacing gaps with zero silently changes both the distribution and the meaning of the data.",
      (x) => [
        x / 6,
        x + " absent ÷ 6 rows",
        seq(6, (i) => (i < x ? null : i + 1)),
        seq(6, (i) => +(i < x)),
      ],
      "a=[None]*x+list(range(x+1,7))\nprint(sum(v is None for v in a)/6)",
      "import pandas as pd\nprint(pd.Series([None]*x+list(range(x+1,7))).isna().mean())",
    ),
    exercise(
      input,
      "Replacement",
      "Mean imputation fills numeric gaps with the average of observed training values.",
      "\\bar y=(2+4+x)/3",
      "Use only the three known readings. Put their arithmetic mean in row three.",
      "Repeated mean values compress variance and are sensitive to outliers.",
      (x) => [
        (6 + x) / 3,
        "(" + fmt(6 + x) + ") ÷ 3",
        [2, 4, null, x],
        [2, 4, (6 + x) / 3, x],
      ],
      "print(sum([2,4,x])/3)",
      "from sklearn.impute import SimpleImputer\na=[[2],[4],[np.nan],[x]]\nprint(SimpleImputer().fit_transform(a)[2,0])",
    ),
    exercise(
      input,
      "Replacement",
      "Median imputation fills gaps with the central ordered value, making the fill robust to a single extreme.",
      "m=\\operatorname{median}(2,4,x)",
      "Sort the three observed values and replace the gap by the middle one.",
      "The fill ignores relationships between columns and can create an artificial spike.",
      (x) => {
        let a = [2, 4, x],
          m = median(a);
        return [
          m,
          toRow(a.sort((u, v) => u - v)) + " → middle " + m,
          [2, 4, null, x],
          [2, 4, m, x],
        ];
      },
      "print(sorted([2,4,x])[1])",
      'from sklearn.impute import SimpleImputer\nprint(SimpleImputer(strategy="median").fit_transform([[2],[4],[np.nan],[x]])[2,0])',
    ),
    exercise(
      ["Category x", 2, 1, 3, 1],
      "Replacement",
      "Mode imputation uses the most frequent observed category to replace a missing label in a feature column.",
      "m=\\arg\\max_k n_k",
      "Count categories k in [1,2,1,2,x]. Fill the gap with the most frequent code, choosing the smallest tied code.",
      "The method amplifies common groups. It may hide a meaningful pattern of missingness.",
      (x) => {
        let a = [1, 2, 1, 2, x],
          m = mode(a);
        return [
          m,
          "Counts " +
            toRow([1, 2, 3].map((k) => a.filter((v) => v === k).length)) +
            " → " +
            m,
          [...a, null],
          [...a, m],
        ];
      },
      "a=[1,2,1,2,x]\nprint(max(sorted(set(a)),key=a.count))",
      'from sklearn.impute import SimpleImputer\nprint(SimpleImputer(strategy="most_frequent").fit_transform([[1],[2],[1],[2],[x],[np.nan]])[-1,0])',
    ),
    exercise(
      ["Last record ID x", 2, 1, 6, 1],
      "Unique records",
      "Duplicate observations repeat the same underlying record. Keeping them can give some events excessive influence.",
      "n_{\\rm unique}=|\\{1,2,3,2,x\\}|",
      "For records identified by a unique ID, keep the first appearance and mark repeated IDs for removal.",
      "Repeated measurements may be legitimate. Verify what each identifier represents before dropping rows.",
      (x) => {
        let a = [1, 2, 3, 2, x],
          b = a.map((v, i) => (a.indexOf(v) === i ? v : null));
        return [
          new Set(a).size,
          "Removed " + (5 - new Set(a).size) + " repeated rows",
          a,
          b,
        ];
      },
      "print(list(dict.fromkeys([1,2,3,2,x])))",
      "import pandas as pd\nprint(pd.Series([1,2,3,2,x]).drop_duplicates())",
    ),
    exercise(
      ["New reading x", 14, 0, 20, 0.5],
      "Outlier flag",
      "An outlier is unusual relative to a reference distribution. Interquartile fences are one robust screening rule.",
      "[Q_1-1.5I, Q_3+1.5I],\\quad I=Q_3-Q_1",
      "Reference readings [3,4,5,6,7] give quartiles Q₁ = 4 and Q₃ = 6. Compare a new reading with the resulting fences.",
      "A flagged observation deserves inspection. It can be a genuine rare event.",
      (x) => [
        +(x < 1 || x > 9),
        "I = 2 → fences [1, 9] → " + (x < 1 || x > 9 ? "inspect" : "inside"),
        [3, 4, 5, 6, 7, x],
        [0, 0, 0, 0, 0, +(x < 1 || x > 9)],
      ],
      "print(int(x<1 or x>9))",
      "a,b=np.percentile([3,4,5,6,7],[25,75])\nprint(int(x<a-1.5*(b-a) or x>b+1.5*(b-a)))",
    ),
  ],
  scale: [
    exercise(
      ["Third measurement x", 7, 1, 12, 0.5],
      "Third z score",
      "Standardization subtracts the training mean and divides by the training standard deviation.",
      "z_i=(y_i-\\bar y)/\\sigma",
      "Use measurements [2,4,x]. Compute their population SD and express each deviation in units of that spread.",
      "A constant column has no spread. Drop it or define its centered training values as zero.",
      (x) => {
        let a = [2, 4, x],
          m = mean(a),
          s = Math.sqrt(variance(a)),
          b = a.map((v) => (v - m) / s);
        return [b[2], "(" + x + " − " + fmt(m) + ") ÷ " + fmt(s), a, b];
      },
      "a=[2,4,x]\nm=sum(a)/3\ns=(sum((v-m)**2 for v in a)/3)**.5\nprint([(v-m)/s for v in a])",
      "from sklearn.preprocessing import StandardScaler\nprint(StandardScaler().fit_transform([[2],[4],[x]]))",
    ),
    exercise(
      ["Third measurement x", 6, 1, 15, 0.5],
      "Third scaled value",
      "Min-max normalization maps the smallest and largest training observations to zero and one.",
      "u_i=(y_i-\\min y)/(\\max y-\\min y)",
      "Find the range of [2,8,x]. Subtract the minimum, then divide by the range for each observation.",
      "Future data may fall outside [0,1]. An extreme observation can compress most values into a narrow band.",
      (x) => {
        let a = [2, 8, x],
          m = Math.min(...a),
          r = Math.max(...a) - m,
          b = a.map((v) => (v - m) / r);
        return [b[2], "(" + x + " − " + m + ") ÷ " + r, a, b];
      },
      "a=[2,8,x]\nprint([(v-min(a))/(max(a)-min(a)) for v in a])",
      "from sklearn.preprocessing import MinMaxScaler\nprint(MinMaxScaler().fit_transform([[2],[8],[x]]))",
    ),
    exercise(
      ["Selected class x", 2, 1, 3, 1],
      "Second indicator",
      "One-hot encoding uses a separate binary column for each possible category.",
      "e_j=\\mathbb{1}[x=j]",
      "Represent three unordered product colors with codes 1, 2 and 3. Put one only in column j matching x.",
      "Large category sets can create many columns. Define a policy for unseen categories.",
      (x) => {
        let a = [1, 2, 3],
          b = a.map((i) => +(x === i));
        return [b[1], "Code " + x + " → " + toRow(b), a, b];
      },
      "print([int(x==j) for j in [1,2,3]])",
      "from sklearn.preprocessing import OneHotEncoder\nprint(OneHotEncoder(sparse_output=False).fit([[1],[2],[3]]).transform([[x]]))",
    ),
    exercise(
      ["Size code x", 3, 1, 3, 1],
      "Ordinal rank",
      "Ordinal encoding replaces a category with its position in a known order.",
      "r(c_j)=j-1",
      "Supplier codes are 1 for large, 2 for small and 3 for medium. Put sizes in increasing order [2,3,1] then assign ranks from zero.",
      "Ranks imply order. A linear model might incorrectly treat the spacing between adjacent ranks as equal.",
      (x) => [
        [2, 3, 1].indexOf(x),
        "Code " +
          x +
          " → position " +
          ([2, 3, 1].indexOf(x) + 1) +
          " → subtract 1",
        [1, 2, x],
        [2, 0, [2, 3, 1].indexOf(x)],
      ],
      "print([2,3,1].index(x))",
      'from sklearn.preprocessing import OrdinalEncoder\nprint(OrdinalEncoder(categories=[["2","3","1"]]).fit([["1"],["2"],["3"]]).transform([[str(x)]]))',
    ),
    exercise(
      ["Third side length x", 4, 1, 8, 0.25],
      "Third area",
      "Feature engineering derives new predictors from available inputs. A nonlinear transformation can reveal a simpler relationship with a target.",
      "A_i=s_i^2",
      "A square panel’s material cost often varies with area. Square side lengths s before fitting a linear cost model.",
      "Derived features can magnify errors or duplicate information. Evaluate their value on unseen observations.",
      (x) => [
        x * x,
        x + " × " + x + " = " + fmt(x * x),
        [1, 2, x],
        [1, 4, x * x],
      ],
      "print([s*s for s in [1,2,x]])",
      "print(np.square([1,2,x]))",
    ),
  ],
  split: [
    exercise(
      ["Training rows x", 7, 2, 9, 1],
      "Test fraction",
      "A train-test split reserves observations for estimating generalization after fitting.",
      "r_{test}=(10-x)/10",
      "Take the first x rows of a previously shuffled ten-row table as training data. A zero marks train and a one marks test.",
      "For time series train on the past and test on the future. Keep related records together when independence matters.",
      (x) => [
        (10 - x) / 10,
        "Ten rows − " + x + " training = " + (10 - x) + " test",
        seq(10, (i) => i + 1),
        seq(10, (i) => +(i >= x)),
      ],
      "a=list(range(1,11))\nprint(a[:x],a[x:])",
      "from sklearn.model_selection import train_test_split\nprint(train_test_split(range(1,11),train_size=x,shuffle=False))",
    ),
    exercise(
      ["Held-out value x", 8, 0, 14, 0.5],
      "Scaled test feature",
      "A pipeline chains preprocessing operations so each learned transformation is fitted on the training rows alone.",
      "u=(x-2)/(6-2)",
      "Train on [2, missing, 6]. Fill the gap with training mean four, then fit a min-max scaler. Apply the same rule to test x.",
      "Fitting any step on the full table uses information unavailable at training time.",
      (x) => [
        (x - 2) / 4,
        "Mean = 4 → range = 4 → (" + x + " − 2) ÷ 4",
        [2, null, 6, x],
        [0, 0.5, 1, (x - 2) / 4],
      ],
      "a=[2,None,6]\nknown=[v for v in a if v is not None]\nb=[sum(known)/len(known) if v is None else v for v in a]\nprint((x-min(b))/(max(b)-min(b)))",
      "from sklearn.pipeline import make_pipeline\nfrom sklearn.impute import SimpleImputer\nfrom sklearn.preprocessing import MinMaxScaler\npipe=make_pipeline(SimpleImputer(),MinMaxScaler())\nprint(pipe.fit([[2],[np.nan],[6]]).transform([[x]]))",
    ),
    exercise(
      ["Positive cases x", 5, 1, 50, 1],
      "Majority accuracy",
      "Class imbalance means some labels are much more frequent than others. Accuracy alone can reward a model that ignores a minority.",
      "A=(100-x)/100",
      "Among 100 observations, x are positive. Predict negative every time. Compare the true class counts with the predicted counts.",
      "Positive recall is always zero for this rule. Inspect confusion counts alongside accuracy.",
      (x) => [
        (100 - x) / 100,
        100 - x + " correct of 100 · zero true positives",
        [100 - x, x],
        [100, 0],
      ],
      "print((100-x)/100)",
      "from sklearn.metrics import accuracy_score\nprint(accuracy_score(np.arange(100)<x,np.zeros(100)))",
    ),
    exercise(
      ["Held-out value x", 10, 0, 20, 0.5],
      "Change in training mean",
      "Leakage occurs when information unavailable at prediction time influences training or evaluation.",
      "\\Delta=(2+4+6+x)/4-4",
      "Center the training values [2,4,6] with their own mean. Then include held-out x in the mean. Compare clean centering with leaked centering.",
      "A zero difference for one dataset does not validate the procedure. Separate before fitting transformations.",
      (x) => [
        (x - 4) / 4,
        "Leaked mean " + fmt((12 + x) / 4) + " − training mean 4",
        [-2, 0, 2],
        [2, 4, 6].map((v) => v - (12 + x) / 4),
      ],
      "print((12+x)/4-4)",
      "print(np.mean([2,4,6,x])-np.mean([2,4,6]))",
    ),
    exercise(
      ["Positive cases x", 10, 1, 50, 1],
      "Weight per positive",
      "Balanced weighting makes each class contribute the same total weight to the loss.",
      "w_k=100/(2n_k)",
      "Divide the sample count by twice class k’s count n. Multiply each class count by its weight to see the effective totals.",
      "Very large weights amplify mislabeled minority observations. Fit the weights on training rows alone.",
      (x) => [
        50 / x,
        "Positive weight = 50 ÷ " + x + " → total = 50",
        [100 - x, x],
        [50, 50],
      ],
      "print([50/(100-x),50/x])",
      'from sklearn.utils.class_weight import compute_class_weight\ny=(np.arange(100)<x).astype(int)\nprint(compute_class_weight("balanced",classes=np.array([0,1]),y=y))',
    ),
  ],
};
export function foundationExamples() {
  return Object.keys(foundationTopics).flatMap((id) =>
    exercises[id].map((ex) => snippetPair(ex, ex.slider[1])),
  );
}
