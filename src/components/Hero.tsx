import demo from "../content/demo.json";
import { useState, useMemo } from "react";
import {
  Play,
  Pause,
  RotateCcw,
  ChevronDown,
  Maximize2,
  Activity,
  SkipForward,
} from "lucide-react";
import { Link } from "react-router-dom";
import { generate, sets, pct, fmt } from "../algorithms/data";
import { defaults, trainNet, forward } from "../algorithms/network";
import { usePlayback } from "./common";
import { Scatter, Architecture, Curve } from "./charts";
export default function Hero() {
  let [kind, set] = useState(sets[0]);
  const data = useMemo(() => generate(kind, 110, 0.072), [kind]);
  const frames = useMemo(
    () =>
      kind === sets[0] ? demo : trainNet(data, { ...defaults, epochs: 100 }),
    [data],
  );
  const p = usePlayback(frames.length - 1, data, kind === sets[0] ? 63 : 0),
    f = frames[p.i];
  const predict = useMemo(
    () => (point: (typeof data)[number]) => forward(f.w, point, "Tanh").prob,
    [f],
  );
  return (
    <div className="demo">
      <div className="demohead">
        <Activity size={19} className="purple" />
        <strong>Neural network</strong>
        <label>
          <select
            aria-label="Demo dataset"
            value={kind}
            onChange={(e) => set(e.target.value)}
          >
            {sets.slice(0, 6).map((s) => (
              <option key={s}>{s}</option>
            ))}
          </select>
          <ChevronDown size={14} />
        </label>
        <Link to="/neural-network" title="Open Neural Network Lab">
          <Maximize2 size={17} />
        </Link>
      </div>
      <div className="demobody">
        <div className="demoplot">
          <Scatter hero data={data} predict={predict} limit={1.25} />
        </div>
        <div className="demoside">
          <div>Architecture</div>
          <Architecture w={f.w} p={data[0]} fn="Tanh" />
          <div className="losstitle">
            Loss <code>{f.loss.toFixed(4)}</code>
          </div>
          <Curve
            mini
            values={frames.slice(0, p.i + 1).map((f) => f.loss)}
            h={69}
          />
        </div>
      </div>
      <div className="demofoot">
        <button className="primary" onClick={p.toggle}>
          {p.playing ? (
            <Pause fill="currentColor" />
          ) : (
            <Play fill="currentColor" />
          )}
          {p.playing ? "Pause" : "Train"}
        </button>
        <button
          title="Next epoch"
          onClick={() => p.seek(p.i + 1)}
          disabled={p.i === p.last}
        >
          <SkipForward />
        </button>
        <button title="Reset training" onClick={() => p.seek(0)}>
          <RotateCcw />
        </button>
        <span>
          Epoch <code>{fmt(p.i)}</code>
        </span>
        <span title="Validation accuracy">
          Accuracy <code>{pct(f.accuracy)}</code>
        </span>
      </div>
    </div>
  );
}
