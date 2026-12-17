import { test, expect } from "@playwright/test";
import { readFile } from "node:fs/promises";
import { caseData } from "../src/content/examples";

test("copy and download complete standalone scripts with the active mode", async ({
  page,
}) => {
  // Capture the Clipboard API call in this test page without changing the user's clipboard.
  const copied: string[] = [];
  await page.exposeFunction("capturePython", (text: string) =>
    copied.push(text),
  );
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "clipboard", {
      value: {
        writeText: (text: string) =>
          (
            window as unknown as { capturePython: (v: string) => Promise<void> }
          ).capturePython(text),
      },
    });
  });
  await page.goto("/learn/linear?tab=Python");
  const panel = page.locator(".py-workspace");
  await expect(panel.locator("pre .token.keyword").first()).toBeVisible();
  await panel.getByTitle("Copy code").click();
  await expect(panel.getByText("Copied", { exact: true })).toBeVisible();
  expect(copied).toEqual([await panel.locator("pre").textContent()]);
  await panel.getByRole("button", { name: "Using libraries" }).click();
  await expect(panel.locator("pre")).toContainText("from sklearn.linear_model");
  const promise = page.waitForEvent("download");
  await panel.getByTitle("Download Python file").click();
  const file = await promise;
  expect(file.suggestedFilename()).toBe("neuralplay-linear-library.py");
  expect(await readFile(await file.path(), "utf8")).toBe(
    await panel.locator("pre").textContent(),
  );
});

test("scratch highlights operation markers and a case embeds its original rows on mobile", async ({
  page,
}) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await page.goto("/learn/kmeans");
  const summary = page
    .locator("summary")
    .filter({ hasText: "Follow the operation in Python" });
  await summary.click();
  await expect(summary.locator("..")).toHaveAttribute("open", "");
  const panel = page.locator(".py-workspace");
  await expect(panel.locator(".marked")).toContainText("[assign]");
  await panel.getByRole("button", { name: "Using libraries" }).click();
  await expect(panel.locator(".marked")).toHaveCount(0);
  await expect(panel.locator("pre")).toContainText("KMeans(");
  await page.goto("/case-studies/1");
  await expect(panel.locator("pre")).toContainText("Intercept, slopes");
  const source = await panel.locator("pre").textContent();
  const embedded = source!
    .split("rows = np.array([")[1]
    .split("], dtype=float)")[0]
    .trim()
    .split("\n")
    .map((line) => JSON.parse(line.trim().slice(0, -1)));
  const rows = caseData(1);
  expect(embedded.length).toBe(rows.length);
  rows.forEach(({ x, z, y }, i) =>
    [x, z, y].forEach((num, j) => expect(embedded[i][j]).toBeCloseTo(num, 12)),
  );
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(375);
});
