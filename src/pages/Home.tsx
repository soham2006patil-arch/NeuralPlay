import { Link } from "react-router-dom";
import { ArrowRight, ArrowUpRight, FlaskConical, Orbit } from "lucide-react";
import { motion } from "motion/react";
import { modules, descriptions, title, cases, topicLink } from "../content";
import { seq, generate } from "../algorithms/data";
import Hero from "../components/Hero";
import { color } from "../components/charts";
const hues = [
  "#6753ed",
  "#079b8e",
  "#3378f5",
  "#ea802d",
  "#7a59df",
  "#376ae2",
  "#0da478",
  "#df7331",
];
export function Art({ i }: { i: number }) {
  let hue = hues[i];
  return (
    <svg
      className="art"
      style={{
        color: hue,
        background: "color-mix(in srgb, " + hue + " 5%,var(--surface))",
      }}
      viewBox="0 0 260 120"
      aria-hidden
    >
      <defs>
        <pattern
          id={"g" + i}
          width="15"
          height="15"
          patternUnits="userSpaceOnUse"
        >
          <circle cx="1" cy="1" r=".8" fill="currentColor" opacity=".21" />
        </pattern>
      </defs>
      <rect width="260" height="120" fill={"url(#g" + i + ")"} />
      {i === 0 && (
        <g transform="translate(130 62)">
          <path d="M-90 0H90M0 -48V48" stroke="currentColor" opacity=".45" />
          {seq(11, (k) => (
            <path
              key={k}
              d={
                "M-86 " +
                (k - 5) * 6 +
                " C-43 " +
                (-75 + k * 6) +
                " 43 " +
                (75 - k * 6) +
                " 86 " +
                (5 - k) * 6
              }
              fill="none"
              stroke="currentColor"
              strokeWidth="1.6"
              opacity={0.25 + k * 0.065}
            />
          ))}
        </g>
      )}
      {i === 1 && (
        <>
          {[0, 1].map((k) => (
            <g key={k}>
              {seq(15, (j) => {
                let h = 70 * Math.exp(-((j - (k ? 9 : 5)) ** 2) / 13);
                return (
                  <rect
                    key={j}
                    x={47 + j * 11}
                    y={94 - h}
                    height={h}
                    width="8"
                    rx="2"
                    opacity=".48"
                    fill={k ? "#08b499" : "#3983f6"}
                  />
                );
              })}
              <polyline
                points={seq(120, (j) =>
                  [
                    47 + 1.4 * j,
                    94 -
                      77 *
                        Math.exp(
                          -(((1.4 * j - 4) / 11 - (k ? 9 : 5)) ** 2) / 13,
                        ),
                  ].join(","),
                ).join(" ")}
                fill="none"
                stroke={k ? "currentColor" : "#3983f6"}
                strokeWidth="2"
              />
            </g>
          ))}
        </>
      )}
      {[2, 3, 4].includes(i) && (
        <>
          {generate(
            i === 2 ? "Trend" : i === 3 ? "Blobs" : "Groups",
            i === 4 ? 63 : 42,
            i === 2 ? 0.28 : 0.08,
          ).map((p, k) => (
            <circle
              key={k}
              cx={130 + p.x * 80}
              cy={62 - p.y * 39}
              r="3.7"
              fill={i === 2 ? "currentColor" : color(p.c)}
              opacity=".85"
            />
          ))}
          {i !== 4 && (
            <path
              d={i === 2 ? "M42 91L219 24" : "M97 15L161 105"}
              stroke={i === 2 ? hue : "var(--accent)"}
              strokeDasharray={i === 3 ? "5 4" : undefined}
              strokeWidth="2.6"
            />
          )}
        </>
      )}
      {i === 5 &&
        [3, 5, 3].map((n, l) =>
          seq(n, (j) => (
            <g key={j}>
              {l < 2 &&
                seq(l ? 3 : 5, (k) => (
                  <line
                    key={k}
                    x1={60 + 70 * l}
                    y1={60 + (j - (n - 1) / 2) * 20}
                    x2={130 + 70 * l}
                    y2={60 + (k - (l ? 1 : 2)) * 20}
                    stroke="currentColor"
                    opacity=".4"
                  />
                ))}
              <circle
                cx={60 + 70 * l}
                cy={60 + (j - (n - 1) / 2) * 20}
                r="6"
                fill={color(l === 1 ? 3 : l)}
              />
            </g>
          )),
        )}
      {i > 5 &&
        seq(16, (j) => (
          <rect
            key={j}
            x={83 + (j % 4) * 24}
            y={13 + Math.floor(j / 4) * 24}
            width="22"
            height="22"
            rx="3"
            fill="currentColor"
            fillOpacity={
              (i === 6 ? j % 5 === 0 : [0, 4, 5, 6, 10, 14, 15].includes(j))
                ? 0.9
                : 0.13 + (j % 3) * 0.08
            }
          />
        ))}
    </svg>
  );
}
export function Modules() {
  return (
    <div className="moduleGrid">
      {modules.map((name, i) => (
        <Link key={name} className="module" to={"/learn/module/" + i}>
          <Art i={i} />
          <div>
            <h3>
              {name}
              <ArrowUpRight />
            </h3>
            <p>{descriptions[i]}</p>
          </div>
        </Link>
      ))}
    </div>
  );
}
export function Cards({ items }: { items: string[][] }) {
  return (
    <div className="cards">
      {items.map(([name, url, desc]) => (
        <Link key={url} to={url}>
          <h3>
            {name}
            <ArrowUpRight />
          </h3>
          <p>{desc}</p>
        </Link>
      ))}
    </div>
  );
}
export default function Home() {
  return (
    <>
      <section className="hero">
        <motion.div
          className="wrap heroInner"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
        >
          <div>
            <div className="pill">
              <Orbit size={16} />
              Interactive ML Laboratory
            </div>
            <h1>
              Understand how
              <br />
              <span>machines learn.</span>
            </h1>
            <p>
              Explore machine learning through interactive models, mathematical
              visualizations and{" "}
              <span className="whitespace-nowrap">hands-on</span> experiments.
            </p>
            <div className="actions">
              <Link className="btn primary" to="/learn">
                Start learning <ArrowRight />
              </Link>
              <Link className="btn" to="/playground">
                <FlaskConical /> Open playground
              </Link>
            </div>
          </div>
          <Hero />
        </motion.div>
      </section>
      <main className="wrap home">
        <div className="sectionTitle">
          <h2>Learning modules</h2>
          <Link to="/learn">
            View all modules <ArrowRight />
          </Link>
        </div>
        <Modules />
        <h2>Featured experiments</h2>
        <Cards
          items={["gradient", "knn", "q"].map((k, i) => [
            title[k],
            topicLink(k),
            [
              "Change the learning rate and watch the loss.",
              "Place a sample and inspect its neighbors.",
              "Guide an agent with rewards.",
            ][i],
          ])}
        />
        <h2>A beginner’s learning path</h2>
        <Cards
          items={[
            [
              "01 · See the mathematics",
              "/mathematics",
              "Start with vectors and slopes. Change one input and follow the calculation.",
            ],
            [
              "02 · Fit your first model",
              "/learn/linear",
              "Edit a dataset, step through the updates and compare the Python implementations.",
            ],
            [
              "03 · Test your reasoning",
              "/compare",
              "Compare models on unseen examples and explain where they fail.",
            ],
          ]}
        />
        <h2>Case studies</h2>
        <Cards
          items={cases
            .slice(0, 3)
            .map(([name, , , , , desc], i) => [
              name,
              "/case-studies/" + i,
              desc,
            ])}
        />
      </main>
    </>
  );
}
