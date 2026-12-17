import { useEffect, useMemo, useRef, useState } from "react";
import { Check, Copy, Download, FileCode2 } from "lucide-react";
import Prism from "prismjs";
import "prismjs/components/prism-python";
import type { Point } from "../algorithms/data";
import { modelNames } from "../algorithms/models";
import { python, pythonNotes } from "../content/python";
import { download } from "./common";
import "./python.css";

type CodeProps = {
  scratch: string;
  library: string;
  id?: string;
  description?: string;
  op?: string;
};
type Props = {
  id: string;
  data?: Point[];
  op?: string;
  snippets?: string[];
  description?: string;
};

function describeOp(op: string) {
  return (
    (
      {
        update: "Parameter update",
        split: "Find a split",
        vote: "Count votes",
        evidence: "Accumulate evidence",
        assign: "Assign clusters",
        merge: "Merge groups",
        expand: "Expand cluster",
        project: "Project samples",
        forward: "Forward pass",
        backward: "Backpropagation",
        convolve: "Filter response",
        relu: "Apply ReLU",
        pool: "Pool responses",
      } as Record<string, string>
    )[op] ?? op
  );
}

export function Code({
  scratch,
  library,
  id = "example",
  description,
  op,
}: CodeProps) {
  const [lib, setLibrary] = useState(false);
  const [copyState, setCopyState] = useState<"idle" | "copied" | "failed">(
    "idle",
  );
  const source = lib ? library : scratch;
  const ref = useRef<HTMLPreElement>(null);
  const html = useMemo(
    () =>
      source
        .trimEnd()
        .split("\n")
        .map((line) => Prism.highlight(line, Prism.languages.python, "python")),
    [source],
  );
  const lines = source.split("\n");
  const marked =
    op && !lib
      ? lines.findIndex(
          (line) => line.includes("[" + op + "]") && line.includes("#"),
        )
      : -1;
  useEffect(() => {
    const pre = ref.current;
    if (!pre) return;
    const current = pre.querySelector<HTMLElement>(".marked");
    pre.scrollTop = current
      ? Math.max(0, current.offsetTop - pre.clientHeight / 2)
      : 0;
    pre.scrollLeft = 0;
    setCopyState("idle");
  }, [source, marked]);
  useEffect(() => {
    if (copyState !== "copied") return;
    const timer = window.setTimeout(() => setCopyState("idle"), 2100);
    return () => window.clearTimeout(timer);
  }, [copyState]);
  async function copy() {
    try {
      await navigator.clipboard.writeText(source);
      setCopyState("copied");
    } catch {
      const selection = window.getSelection();
      if (ref.current && selection) {
        const range = document.createRange();
        range.selectNodeContents(ref.current);
        selection.removeAllRanges();
        selection.addRange(range);
      }
      setCopyState("failed");
    }
  }
  return (
    <section className="py-workspace">
      <div className="bar">
        <h3>
          <FileCode2 size={19} />
          Python
        </h3>
        <button type="button" title="Copy code" onClick={copy}>
          {copyState === "copied" ? <Check /> : <Copy />}
          <span aria-live="polite">
            {copyState === "copied" ? "Copied" : "Copy code"}
          </span>
        </button>
        <button
          type="button"
          title="Download Python file"
          onClick={() =>
            download(
              "neuralplay-" + id + (lib ? "-library" : "-scratch") + ".py",
              source,
            )
          }
        >
          <Download />
          Download .py
        </button>
      </div>
      <div className="tabs">
        <button
          type="button"
          className={lib ? "" : "chosen"}
          aria-pressed={!lib}
          onClick={() => setLibrary(false)}
        >
          From scratch
        </button>
        <button
          type="button"
          className={lib ? "chosen" : ""}
          aria-pressed={lib}
          onClick={() => setLibrary(true)}
        >
          Using libraries
        </button>
      </div>
      {description && <p>{description}</p>}
      {copyState === "failed" && (
        <p role="alert">
          Clipboard access is unavailable. Press ⌘C or Ctrl+C to copy the
          selected text.
        </p>
      )}
      {marked >= 0 && op && (
        <small className="py-marker">
          {describeOp(op)} · line {marked + 1}
        </small>
      )}
      <pre ref={ref} tabIndex={0} aria-label="Python source">
        <code>
          {html.map((line, i) => (
            <span
              key={i}
              data-number={i + 1}
              className={"py-line" + (i === marked ? " marked" : "")}
            >
              <span dangerouslySetInnerHTML={{ __html: line }} />
              {"\n"}
            </span>
          ))}
        </code>
      </pre>
      <small>
        Run locally with Python 3. The browser computes the interactive steps in
        TypeScript.
      </small>
    </section>
  );
}

export default function Python({ id, data, op, snippets, description }: Props) {
  const scripts = useMemo(
    () => snippets ?? [python(id, data), python(id, data, true)],
    [id, data, snippets],
  );
  return (
    <>
      <Code
        id={id}
        op={op}
        scratch={scripts[0]}
        library={scripts[1]}
        description={description ?? (snippets ? undefined : pythonNotes[id])}
      />
      {!snippets && (id in modelNames || id === "network") && (
        <p>
          The scripts include the initial numerical rows at the bottom of each
          file and use the default model settings. Interactive edits stay in the
          browser.
        </p>
      )}
    </>
  );
}
