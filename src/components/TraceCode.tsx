import { qPython } from "../content/pythonRL";
import type { GridSettings } from "../algorithms/grid";
import { lazy, Suspense, useState, useMemo } from "react";
import type { Point } from "../algorithms/data";

const Python = lazy(() => import("./Python"));
export function TraceCode({
  id,
  op,
  data,
  grid,
}: {
  id: string;
  op?: string;
  data?: Point[];
  grid?: GridSettings;
}) {
  const [open, set] = useState(false);
  const snippets = useMemo(
    () => (grid ? [qPython(false, grid), qPython(true, grid)] : undefined),
    [grid],
  );
  return (
    <details onToggle={(e) => set(e.currentTarget.open)}>
      <summary>Follow the operation in Python</summary>
      {open && (
        <Suspense fallback={<p>Loading Python…</p>}>
          <p>
            {grid
              ? "Both scripts use your current training parameters. The random number generators differ, so the exact paths may vary."
              : "The highlighted line shows the corresponding operation in the lesson’s default example. The library version delegates operations to its numerical routines."}
          </p>
          <Python id={id} op={op} data={data} snippets={snippets} />
        </Suspense>
      )}
    </details>
  );
}
