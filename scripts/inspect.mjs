import { tmpdir } from "node:os";
import { join } from "node:path";
import { chromium } from "playwright";
const browser = await chromium.launch({ channel: "chrome" });
const p = await browser.newPage({ reducedMotion: "reduce" });
p.on("pageerror", (e) => console.error(e));
p.on("console", (m) => {
  if (["error", "warning"].includes(m.type()))
    console.log(m.text().slice(0, 240));
});
for (const [i, path] of process.argv.slice(2).entries()) {
  let [page, w = "1440", theme] = path.split(",");
  await p.setViewportSize({ width: +w, height: 920 });
  await p.goto("http://127.0.0.1:5173/" + page);
  if (theme) await p.getByTitle("Black theme").click();
  await p.waitForTimeout(750);
  console.log(
    path,
    await p.title(),
    await p.evaluate(() => [
      document.body.scrollWidth,
      document.body.scrollHeight,
    ]),
  );
  await p.screenshot({ path: join(tmpdir(), "neural-" + i + ".png") });
}
await browser.close();
