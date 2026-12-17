import { applications } from "../content/applications";
import { lazy, useState } from "react";
import {
  useLocation,
  useParams,
  Link,
  NavLink,
  useSearchParams,
} from "react-router-dom";
import { ArrowRight, ChevronRight, ListTree } from "lucide-react";
import katex from "katex";
import "katex/dist/katex.min.css";
import {
  curriculum,
  modules,
  title,
  topicLink,
  descriptions,
} from "../content";
import { lessons } from "../content/lessons";
import { foundationTopics } from "../content/FoundationTopics";
import { modelNames } from "../algorithms/models";
import { Cards, Modules } from "./Home";
import { Model } from "../components/Model";
import Python from "../components/Python";
import { Examples } from "./Studies";
import Network from "./Network";
const Foundations = lazy(() => import("../components/Foundations")),
  Deep = lazy(() => import("../components/Deep"));
function MathText({ id }: { id: string }) {
  let t = lessons[id];
  return (
    <div className="reading">
      <h2>The mathematics</h2>
      <div
        className="formula"
        dangerouslySetInnerHTML={{
          __html: katex.renderToString(t[2], { displayMode: true }),
        }}
      />
      <p>{t[3]}</p>
      <h3>How it works</h3>
      <ol>
        {t[6].split("|").map((s) => (
          <li key={s}>{s}</li>
        ))}
      </ol>
      <h3>Solved example</h3>
      <p>{t[7]}</p>
    </div>
  );
}
function Sidebar({ m }: { m: number }) {
  let [open, show] = useState(false);
  return (
    <aside>
      <button className="mobile" onClick={() => show(!open)}>
        <ListTree /> Curriculum
      </button>
      <div className={open ? "" : "mobileHidden"}>
        {modules.map((s, i) => (
          <details key={i} open={m === i}>
            <summary>{s}</summary>
            {curriculum[i].map((k) => (
              <NavLink key={k} to={topicLink(k)}>
                {title[k]}
              </NavLink>
            ))}
          </details>
        ))}
      </div>
    </aside>
  );
}
function Lab({ id }: { id: string }) {
  if (id in modelNames) return <Model id={id} withCode />;
  if (foundationTopics[id]) return <Foundations id={id} />;
  if (id === "network") return <Network embedded />;
  if (["evaluation", "errors", "validation"].includes(id))
    return (
      <Model
        id={
          id === "evaluation"
            ? "logistic"
            : id === "errors"
              ? "linear"
              : "polynomial"
        }
        evalOpen
      />
    );
  return <Deep id={id} />;
}
function EvaluationExamples({ id }: { id: string }) {
  let cls = id === "evaluation";
  let problems = cls
    ? [
        "Out of 100 rows, five are positive. A constant negative prediction gets 95 / 100 accuracy and 0 / 5 recall. Precision has denominator zero.",
        "If 12 alerts contain 9 true positives, then 3 alerts are false. Precision is 9 / 12 = 0.75.",
        "With 9 true positives and 6 misses, recall is 9 / (9 + 6) = 0.6.",
        "Combining the preceding counts gives F1 = 18 / (18 + 3 + 6) ≈ 0.667.",
        "For positives scoring 0.9 and 0.4 and negatives scoring 0.6 and 0.2, three of four positive-negative pairs rank correctly. AUC = 3 / 4.",
      ]
    : [
        "Residuals of 1, −2 and 3 yield MAE = (1 + 2 + 3) / 3 = 2.",
        "Square those residuals. MSE = (1 + 4 + 9) / 3 ≈ 4.667. Taking its square root gives RMSE ≈ 2.16.",
        "With squared error 15 and total variation 10, R² = 1 − 15 / 10 = −0.5. The mean baseline is better.",
        "For 40 development rows and five folds, each fit uses 32 training rows and 8 validation rows. Across all five fits there are 40 held-out predictions.",
        "Degree 1 has training and validation MSE 4 and 5. Degree 8 gives 1 and 7. The second gap is 6 versus 1. Select degree 1 by validation error and confirm on new test data.",
      ];
  return (
    <div className="reading">
      <h2>Five worked problems</h2>
      <ol>
        {problems.map((s) => (
          <li key={s}>{s}</li>
        ))}
      </ol>
      <Link className="btn" to="/evaluation">
        Explore evaluation <ArrowRight />
      </Link>
    </div>
  );
}
function Lesson({ id, m, math }: { id: string; m: number; math: boolean }) {
  const [query, set] = useSearchParams();
  let t = lessons[id],
    examples = id in modelNames || id === "network",
    tabs = [
      "Experiment",
      "Mathematics",
      "Python",
      ...(examples || m === 6 ? ["Examples"] : []),
      "Revision",
    ];
  let tab = query.get("tab") ?? tabs[0],
    next = curriculum.flat()[curriculum.flat().indexOf(id) + 1];
  return (
    <div className="wrap page layout">
      <Sidebar m={m} />
      <main>
        <div className="row crumb">
          <Link to="/learn">Learn</Link>
          <ChevronRight size={14} />
          <Link to={"/learn/module/" + m}>{modules[m]}</Link>
        </div>
        {math && (
          <div className="tabs">
            {curriculum[0].map((k) => (
              <Link
                key={k}
                className={k === id ? "chosen" : ""}
                to={"/mathematics?group=" + k}
              >
                {title[k]}
              </Link>
            ))}
          </div>
        )}
        <h1>{math ? "Mathematics Lab" : title[id]}</h1>
        <p>{t[0]}</p>
        <div className="tabs">
          {tabs.map((s) => (
            <button
              key={s}
              className={tab === s ? "chosen" : ""}
              onClick={() => {
                let q = new URLSearchParams(query);
                q.set("tab", s);
                set(q);
              }}
            >
              {s}
            </button>
          ))}
        </div>
        {tab === "Python" ? (
          <Python id={id} />
        ) : tab === "Examples" ? (
          examples ? (
            <Examples id={id} />
          ) : (
            <EvaluationExamples id={id} />
          )
        ) : tab === "Mathematics" ? (
          <MathText id={id} />
        ) : tab === "Revision" ? (
          <section className="reading box">
            <h3>Quick revision</h3>
            <p>{t[8]}</p>
            <MathText id={id} />
          </section>
        ) : (
          <>
            <Lab id={id} />
            <div className="reading">
              <h2>Why use it?</h2>
              <p>{t[1]}</p>
              <MathText id={id} />
              <h3>Application</h3>
              <p>{applications[id]}</p>
              <h3>Strengths and limitations</h3>
              <p>
                {t[4]} {t[5]}
              </p>
              <h3>Quick revision</h3>
              <p>{t[8]}</p>
            </div>
          </>
        )}
        {next && (
          <Link className="btn mt-8" to={topicLink(next)}>
            Next · {title[next]}
            <ArrowRight />
          </Link>
        )}
      </main>
    </div>
  );
}
export default function Learn() {
  let path = useLocation(),
    math = path.pathname === "/mathematics",
    [q] = useSearchParams(),
    { id, index } = useParams();
  let k = math
    ? (curriculum[0].find((s) => s === q.get("group")) ?? "algebra")
    : id;
  if (k && Object.hasOwn(lessons, k))
    return (
      <Lesson
        key={k}
        id={k}
        m={curriculum.findIndex((a) => a.includes(k))}
        math={math}
      />
    );
  let i = Number(index);
  if (curriculum[i])
    return (
      <main className="wrap page">
        <div className="crumb">
          <Link to="/learn">← Learning modules</Link>
        </div>
        <h1>{modules[i]}</h1>
        <p>{descriptions[i]}</p>
        <Cards
          items={curriculum[i].map((s) => [
            title[s],
            topicLink(s),
            lessons[s][0],
          ])}
        />
      </main>
    );
  return (
    <main className="wrap page">
      <h1>Learning modules</h1>
      <p>
        Start with the foundations or open a model to explore its mathematics,
        experiments and Python implementations.
      </p>
      <Modules />
      <h2>Browse the curriculum</h2>
      <div className="pair">
        {modules.map((s, i) => (
          <section className="box" key={s}>
            <h3>{s}</h3>
            {curriculum[i].map((k) => (
              <Link className="topicRow" key={k} to={topicLink(k)}>
                {title[k]}
                <ChevronRight />
              </Link>
            ))}
          </section>
        ))}
      </div>
    </main>
  );
}
