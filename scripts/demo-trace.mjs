import { createServer } from "vite";
import { writeFile } from "node:fs/promises";
const server = await createServer({
  configFile: false,
  server: { middlewareMode: true, ws: false, hmr: false, watch: null },
  optimizeDeps: { noDiscovery: true },
});
try {
  const { generate } = await server.ssrLoadModule("/src/algorithms/data.ts");
  const { defaults, trainNet } = await server.ssrLoadModule(
    "/src/algorithms/network.ts",
  );
  const frames = trainNet(generate("Two moons", 110, 0.072), {
    ...defaults,
    epochs: 100,
  });
  await writeFile(
    "src/content/demo.json",
    JSON.stringify(frames, (k, v) =>
      typeof v === "number" ? +v.toFixed(8) : v,
    ),
  );
} finally {
  await server.close();
}
