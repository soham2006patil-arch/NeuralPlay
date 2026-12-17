import Papa from "papaparse";
import { mean, seq, split, type Point } from "./data";

export const minRows = 6;
export const maxRows = 180;
export const maxBytes = 300000;
export type Columns = { x: string; y: string; c?: string; z?: string };
export type Csv = { headers: string[]; rows: string[][] };
export type Source = { name: string; columns: Columns; points: Point[] };

export function parseCsv(text: string): Csv {
  if (new TextEncoder().encode(text).length > maxBytes)
    throw Error("Choose a CSV of 300 KB or less.");
  // Work with arrays so names such as "__proto__" remain plain labels and
  // duplicated headers can be rejected before any field can be overwritten.
  const parsed = Papa.parse<string[]>(text, {
    delimiter: ",",
    skipEmptyLines: true,
  });
  const [header, ...rows] = parsed.data;
  if (
    parsed.errors.length ||
    !header ||
    header.length < 2 ||
    header.length > 30 ||
    rows.length < minRows ||
    rows.length > maxRows ||
    rows.some((r) => r.length !== header.length)
  )
    throw Error(
      "Use 6–180 data rows, a header and 2–30 comma-separated columns. Every row needs the same number of fields.",
    );
  const headers = header.map((h) => h.trim());
  if (
    new Set(headers).size !== headers.length ||
    headers.some((k) => !k || k.length > 80)
  )
    throw Error(
      "Give each column a distinct, nonempty header of up to 80 characters.",
    );
  return { headers, rows };
}

export function defaultColumns(headers: string[], task: number): Columns {
  // Prefer named fields so both x,y,c,z and x,y,z,c exports map correctly.
  const named = (key: string) => headers.find((h) => h.toLowerCase() === key);
  const c =
    task === 1
      ? (named("c") ??
        named("class") ??
        named("target") ??
        (headers.length > 2 ? headers.at(-1) : undefined))
      : undefined;
  const features = headers.filter((k) => k !== c);
  const x = named("x") ?? features[0] ?? headers[0];
  const y = named("y") ?? features.find((k) => k !== x) ?? headers[1];
  const z = task === 0 ? named("z") : undefined;
  return { x, y, c, z: z === x || z === y ? undefined : z };
}
const numberPattern = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;
export function mapPoints(csv: Csv, columns: Columns, task: number): Point[] {
  const { headers, rows } = csv;
  const requested = [columns.x, columns.y];
  if (task === 1) {
    if (!columns.c || headers.length < 3)
      throw Error(
        "Classification needs two features and a third column containing a 0/1 target.",
      );
    requested.push(columns.c);
  }
  if (task === 0 && columns.z) requested.push(columns.z);
  if (
    new Set(requested).size !== requested.length ||
    requested.some((k) => !headers.includes(k))
  )
    throw Error("Choose distinct columns for each feature and the target.");
  const idx = requested.map((k) => headers.indexOf(k));
  return rows.map((row, i) => {
    const [x, y, v] = idx.map((j) => {
      const source = row[j].trim(),
        n = Number(source);
      if (
        !numberPattern.test(source) ||
        !Number.isFinite(n) ||
        Math.abs(n) > 1e9
      )
        throw Error(
          "Data row " +
            (i + 1) +
            ", " +
            headers[j] +
            ". Choose complete numeric columns with values within ±1 billion.",
        );
      return n;
    });
    if (task === 1 && v !== 0 && v !== 1)
      throw Error(
        "Data row " + (i + 1) + ". The classification target must be 0 or 1.",
      );
    return { x, y, z: task === 0 ? (v ?? 0) : 0, c: task === 1 ? v : 0 };
  });
}

const unit = { x: 1, y: 1, z: 1 };
export function scaleData(points: Point[], task: number, scale = true) {
  if (!scale) return { data: points, divisors: unit };
  const train = task === 2 ? points : split(points)[0];
  const divisor = (k: "x" | "y" | "z") =>
    Math.max(...train.map((p) => Math.abs(p[k]))) || 1;
  const divisors = { x: divisor("x"), y: divisor("y"), z: divisor("z") };
  const data = points.map((p) => ({
    x: p.x / divisors.x,
    y: p.y / divisors.y,
    z: p.z / divisors.z,
    c: p.c,
  }));
  if (
    data.some((p) => Math.max(Math.abs(p.x), Math.abs(p.y), Math.abs(p.z)) > 4)
  )
    throw Error(
      "A held-out value exceeds four times the training scale. Inspect extreme values or choose different columns.",
    );
  return { data, divisors };
}

export function toCsv(points: Point[], task: number, withZ: boolean) {
  const fields =
    task === 1
      ? ["x", "y", "c"]
      : task === 0 && withZ
        ? ["x", "y", "z"]
        : ["x", "y"];
  return Papa.unparse(points, { columns: fields });
}

export function quantile(sorted: number[], q: number) {
  if (!sorted.length || q < 0 || q > 1) return NaN;
  const pos = (sorted.length - 1) * q,
    lo = Math.floor(pos),
    hi = Math.ceil(pos);
  return sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);
}
export function distribution(values: number[]) {
  const sorted = values.slice().sort((a, b) => a - b),
    low = sorted[0],
    high = sorted[sorted.length - 1],
    span = high - low;
  const q = (t: number) => quantile(sorted, t);
  const bins = seq(span ? 12 : 1, () => 0);
  sorted.forEach(
    (v) => bins[span ? Math.min(11, Math.floor(((v - low) / span) * 12)) : 0]++,
  );
  return { low, high, q1: q(0.25), median: q(0.5), q3: q(0.75), bins };
}
export function correlation(x: number[], y: number[]) {
  if (!x.length || x.length !== y.length) return NaN;
  const mx = mean(x),
    my = mean(y);
  let xy = 0,
    xx = 0,
    yy = 0;
  for (let i = 0; i < x.length; i++) {
    let dx = x[i] - mx,
      dy = y[i] - my;
    xx += dx * dx;
    yy += dy * dy;
    xy += dx * dy;
  }
  // The mean of repeated non-integer values can differ by an ulp.
  if (x.every((v) => v === x[0]) || y.every((v) => v === y[0])) return NaN;
  return Math.max(-1, Math.min(1, xy / Math.sqrt(xx * yy)));
}
