import { foundationTopics } from "./content/FoundationTopics";
import { useEffect, useState, lazy, Suspense } from "react";
import { createRoot } from "react-dom/client";
import {
  BrowserRouter,
  Link,
  Routes,
  Route,
  useLocation,
  useNavigate,
  NavLink,
} from "react-router-dom";
import {
  Moon,
  Sun,
  Search,
  Menu,
  X,
  ChevronDown,
  ArrowUpRight,
} from "lucide-react";
import { MotionConfig } from "motion/react";
import "@fontsource-variable/inter";
import "@fontsource-variable/space-grotesk";
import "@fontsource-variable/jetbrains-mono";
import "./style.css";
import Home from "./pages/Home";
import { nav, title, modules, cases, topicLink } from "./content";
const Learn = lazy(() => import("./pages/Learn")),
  Network = lazy(() => import("./pages/Network")),
  Lab = lazy(() => import("./pages/Lab")),
  Studies = lazy(() => import("./pages/Studies"));
function Brand() {
  return (
    <Link to="/" className="brand">
      <img src="/brand/icon.svg" alt="" />
      NeuralPlay
    </Link>
  );
}
function words(s: string) {
  return s
    .toLowerCase()
    .normalize("NFKD")
    .replace(/['’]/g, "")
    .replace(/[–−-]/g, " ");
}
const searchIndex = [
  ...nav,
  ...modules.map((m, i) => [m, "/learn/module/" + i]),
  ...Object.entries(foundationTopics).flatMap(([id, topics]) =>
    topics.map((topic, i) => [topic, topicLink(id) + "?topic=" + i]),
  ),
  ...Object.entries(title).flatMap(([id, name]) => [
    [name, topicLink(id)],
    [
      "Python · " + name,
      topicLink(id) + "?tab=Python",
      "NumPy from scratch library " + id,
    ],
  ]),
  ...cases.map(([c, , , , , d], i) => [c, "/case-studies/" + i, d]),
];
function SearchBox({ close }: { close: () => void }) {
  let [q, set] = useState(""),
    [i, go] = useState(0),
    navigate = useNavigate();
  // Index titles eagerly so a fast ArrowDown / Enter works even before the
  // full definitions have arrived in their lazy-loaded chunks.
  const [details, add] = useState<Record<string, string>>({});
  useEffect(() => {
    Promise.all([
      import("./content/lessons"),
      import("./content/applications"),
      import("./content/FoundationExercises"),
    ]).then(([{ lessons }, { applications }, { exercises }]) => {
      const descriptions: Record<string, string> = {};
      for (const [id, t] of Object.entries(lessons))
        descriptions[topicLink(id)] = t.join(" ") + " " + applications[id];
      for (const [id, group] of Object.entries(exercises))
        group.forEach(
          (ex, j) =>
            (descriptions[topicLink(id) + "?topic=" + j] =
              ex.meaning + " " + ex.method),
        );
      add(descriptions);
    });
  }, []);
  const matches = (s: string) =>
    words(q)
      .trim()
      .split(/\s+/)
      .every((k) => words(s).includes(k));
  const items = searchIndex
    .map((row) => ({
      row,
      rank: matches(row[0])
        ? 3
        : matches(row.join(" "))
          ? 2
          : matches(row.join(" ") + " " + (details[row[1]] ?? ""))
            ? 1
            : 0,
    }))
    .filter((item) => item.rank)
    .sort((a, b) => b.rank - a.rank)
    .map((item) => item.row);
  useEffect(() => {
    document
      .querySelector(".results .chosen")
      ?.scrollIntoView({ block: "nearest" });
  }, [i]);
  return (
    <div className="overlay" onClick={close}>
      <div
        role="dialog"
        aria-label="Search"
        className="searchbox"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="row">
          <Search />
          <input
            autoFocus
            placeholder="Search topics, definitions, Python and cases"
            value={q}
            onChange={(e) => {
              set(e.target.value);
              go(0);
            }}
            onKeyDown={(e) => {
              if (["ArrowUp", "ArrowDown"].includes(e.key)) {
                e.preventDefault();
                go(
                  (i + (e.key === "ArrowDown" ? 1 : -1) + items.length) %
                    (items.length || 1),
                );
              }
              if (e.key === "Enter" && items[i]) {
                navigate(items[i][1]);
                close();
              }
            }}
          />
          <button title="Close" onClick={close}>
            <X />
          </button>
        </div>
        <div className="results">
          {items.map(([name, url], j) => (
            <Link
              className={j === i ? "chosen" : ""}
              key={url}
              to={url}
              onClick={close}
            >
              {name}
              <ArrowUpRight />
            </Link>
          ))}
          {!items.length && (
            <p>No results. Try a model name or a shorter term.</p>
          )}
        </div>
      </div>
    </div>
  );
}
function Header() {
  const [dark, toggle] = useState(() => {
      try {
        return localStorage.getItem("theme") === "black";
      } catch {
        return false;
      }
    }),
    [menu, set] = useState(""),
    loc = useLocation();
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    try {
      localStorage.setItem("theme", dark ? "black" : "light");
    } catch {
      /* Storage can be disabled in private browser sessions. */
    }
  }, [dark]);
  useEffect(() => {
    set("");
    window.scrollTo(0, 0);
  }, [loc.pathname]);
  useEffect(() => {
    function key(e: KeyboardEvent) {
      if (e.key === "Escape") set("");
      if (e.key === "k" && (e.metaKey || e.ctrlKey)) {
        e.preventDefault();
        set("search");
      }
    }
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);
  const links = (a: number, b: number) =>
    nav.slice(a, b).map(([n, u]) => (
      <NavLink key={u} onClick={() => set("")} to={u}>
        {n}
      </NavLink>
    ));
  return (
    <header>
      <div className="wrap head">
        <Brand />
        <nav>
          {links(0, 2)}
          <div className="dropdown">
            <button
              onClick={() => set(menu === "labs" ? "" : "labs")}
              aria-expanded={menu === "labs"}
            >
              Playgrounds <ChevronDown />
            </button>
            {menu === "labs" && <div className="fly">{links(2, 6)}</div>}
          </div>
          {links(6, 9)}
        </nav>
        <div className="tools">
          <button
            className="search"
            onClick={() => set("search")}
            aria-label="Search"
          >
            <Search />
            <span>Search...</span>
            <kbd>⌘ K</kbd>
          </button>
          <button
            title={dark ? "Light theme" : "Black theme"}
            onClick={() => toggle(!dark)}
          >
            {dark ? <Sun /> : <Moon />}
          </button>
          <button
            title="Menu"
            className="mobile"
            onClick={() => set(menu === "mobile" ? "" : "mobile")}
          >
            {menu === "mobile" ? <X /> : <Menu />}
          </button>
        </div>
      </div>
      {["labs", "mobile"].includes(menu) && (
        <div className="backdrop" onClick={() => set("")} />
      )}
      {menu === "mobile" && <div className="fly mobile">{links(0, 9)}</div>}
      {menu === "search" && <SearchBox close={() => set("")} />}
    </header>
  );
}
function App() {
  return (
    <MotionConfig reducedMotion="user">
      <BrowserRouter>
        <Header />
        <Suspense
          fallback={<div className="wrap page">Loading laboratory…</div>}
        >
          <Routes>
            <Route path="/" element={<Home />} />
            {[
              "/learn",
              "/learn/module/:index",
              "/learn/:id",
              "/mathematics",
            ].map((path) => (
              <Route key={path} path={path} element={<Learn />} />
            ))}
            <Route path="/neural-network" element={<Network />} />
            {["playground", "evaluation", "compare"].map((p) => (
              <Route
                key={p}
                path={"/" + p}
                element={<Lab key={p} mode={p} />}
              />
            ))}
            <Route path="/case-studies/:index?" element={<Studies />} />
            <Route
              path="/about"
              element={
                <main className="wrap page narrow">
                  <Brand />
                  <h1>Machine learning, brought to life.</h1>
                  <p>
                    NeuralPlay was created to make machine learning easier to
                    understand through visual experimentation, mathematical
                    reasoning and practical programming.
                  </p>
                  <h2>
                    See the mathematics. Understand the model. Learn by
                    experimenting.
                  </h2>
                  <p>
                    Move a point. Predict what will change. Step through each
                    calculation and use the Python examples to check your
                    reasoning.
                  </p>
                  <h2>Inside the laboratory</h2>
                  <p>
                    React and TypeScript run directly in your browser. Seeded
                    experiments produce replayable snapshots. A dedicated worker
                    trains small networks, and SVG charts draw the results. Your
                    datasets stay on this device.
                  </p>
                  <h2>Soham Sandeep Patil</h2>
                  <p>
                    B.Tech Computer Science &amp; Engineering
                    <br />
                    ITM Skills University, Navi Mumbai
                  </p>
                  <strong>Built by a student, for students.</strong>
                </main>
              }
            />
            <Route
              path="*"
              element={
                <main className="wrap page">
                  <h2>Page not found</h2>
                  <Link to="/">Return home</Link>
                </main>
              }
            />
          </Routes>
        </Suspense>
        <footer>
          <div className="wrap">
            <Brand />
            <Link to="/about">About NeuralPlay</Link>
          </div>
        </footer>
      </BrowserRouter>
    </MotionConfig>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
