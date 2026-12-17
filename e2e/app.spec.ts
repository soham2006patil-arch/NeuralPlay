import { test, expect } from "@playwright/test";
import { ids } from "../src/algorithms/models";
import { title, cases, curriculum } from "../src/content";
test("homepage model runs, advances, resets and changes dataset", async ({
  page,
}) => {
  await page.goto("/");
  const demo = page.locator(".demo");
  await expect(demo).toContainText("Epoch 63");
  await demo.getByRole("button", { name: "Train", exact: true }).click();
  await expect(demo).not.toContainText("Epoch 63");
  await demo.getByRole("button", { name: "Pause" }).click();
  await demo.getByTitle("Reset training").click();
  await expect(demo).toContainText("Epoch 0");
  await demo.getByTitle("Next epoch").click();
  await expect(demo).toContainText("Epoch 1");
  await demo.getByLabel("Demo dataset").selectOption("Circles");
  await expect(demo).toContainText("Epoch 0");
  await page.getByText("Start learning").click();
  await expect(page).toHaveURL(/\/learn$/);
  await page.getByRole("link", { name: /^Regression Predict/ }).click();
  await expect(page).toHaveURL(/module\/2/);
});
test("global search, keyboard navigation, theme state and mobile menu", async ({
  page,
}) => {
  await page.goto("/");
  await page.getByTitle("Black theme").click();
  await page.reload();
  await expect(page.locator("html")).toHaveCSS(
    "background-color",
    "rgb(0, 0, 0)",
  );
  await page.keyboard.press("Control+k");
  let search = page.getByRole("dialog");
  await search.getByRole("textbox").fill("python logistic");
  await expect(search.locator(".chosen")).toHaveText(
    "Python · Logistic regression",
  );
  await page.keyboard.press("Enter");
  await expect(page.locator(".py-workspace")).toBeVisible();
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await search.getByRole("textbox").fill("matrix");
  await page.keyboard.press("ArrowDown");
  await expect(search.locator("a").nth(1)).toHaveClass("chosen");
  await page.keyboard.press("Escape");
  await page.setViewportSize({ width: 390, height: 800 });
  await page.getByTitle("Menu", { exact: true }).click();
  await page.locator(".fly.mobile").getByText("Case Studies").click();
  await expect(page.locator("h1")).toHaveText("Case studies");
});
test("regression replay and plot editing, reset, fullscreen and speed", async ({
  page,
}) => {
  await page.goto("/learn/linear");
  let panel = page.locator(".panel");
  await panel.getByTitle("Next step").click();
  await expect(panel).toContainText("Step 1/60");
  await panel.getByTitle("Previous step").click();
  await expect(panel).toContainText("Step 0/60");
  await panel.getByLabel("Speed").selectOption("2");
  await panel.getByRole("slider", { name: "Iterations" }).press("End");
  await panel.getByText("Add", { exact: true }).click();
  await panel.locator(".scatter.edit").click();
  await expect(panel).toContainText("52 visible");
  await panel.getByText("Final result").click();
  await expect(panel).toContainText("Step 160/160");
  await panel.getByTitle("Full screen").click();
  await expect(panel).toHaveClass(/full/);
  await page.keyboard.press("Escape");
  await panel.getByText("Reset example").click();
  await expect(panel).toContainText("51 visible");
  await expect(panel).toContainText("Step 0/60");
});
test("evaluation highlights actual held-out predictions and keeps threshold in sync", async ({
  page,
}) => {
  await page.goto("/evaluation");
  let panel = page.locator("section.panel");
  await panel.getByRole("slider", { name: "Positive threshold" }).press("Home");
  await expect(
    panel.getByRole("slider", { name: "Threshold", exact: true }),
  ).toHaveValue("0");
  const cell = panel.getByRole("button", { name: /False \+/ });
  await cell.click();
  const count = Number((await cell.innerText()).split("·")[1]);
  expect(count).toBeGreaterThan(0);
  await expect(
    panel.locator(".scatter").last().locator('circle[r="6.3"]'),
  ).toHaveCount(count);
  await page.getByText("Regression", { exact: true }).click();
  await expect(page.getByText("Residuals vs predictions")).toBeVisible();
});
test("compare changes model family and parameters", async ({ page }) => {
  await page.goto("/compare");
  await page.getByRole("button", { name: "Random forest" }).click();
  await expect(
    page.getByRole("heading", { name: "Random forest" }),
  ).toBeVisible();
  await page.getByRole("slider", { name: "Trees", exact: true }).press("End");
  await page.getByRole("button", { name: "Clustering" }).click();
  await expect(page.getByText("Silhouette", { exact: true })).toHaveCount(3);
  await page.getByRole("button", { name: "Regression" }).click();
  await expect(page.getByText("RMSE", { exact: true })).toHaveCount(3);
});
for (const [name, models] of [
  ["regression", ids[0]],
  ["classification", ids[1]],
  ["unsupervised", ids[2]],
] as const)
  test(
    name + " · every model reaches its final state and five examples",
    async ({ page }) => {
      test.setTimeout(110000);
      const errors: string[] = [];
      page.on("pageerror", (e) => errors.push(page.url() + " — " + e.stack));
      for (let id of models) {
        await page.goto("/learn/" + id);
        await expect(page.locator("h1")).toHaveText(title[id]);
        await page.getByText("Final result").click();
        await expect(page.locator("section.panel")).not.toContainText(
          /Infinity|NaN/,
        );
        await page
          .getByRole("button", { name: "Examples", exact: true })
          .click();
        const selector = page.getByRole("combobox", {
          name: "Choose a practical problem",
        });
        await expect(selector.locator("option")).toHaveCount(5);
        for (let i = 0; i < 5; i++) {
          await selector.selectOption({ index: i });
          await expect(
            page.getByText("Reference result with the original settings"),
          ).toBeVisible();
          await expect(
            page.locator(".reading .py-workspace pre"),
          ).toContainText("import numpy");
          await expect(page.locator(".reading")).not.toContainText(
            /NaN|Infinity/,
          );
        }
      }
      expect(errors).toEqual([]);
    },
  );
for (const mobile of [false, true])
  test(
    "check route coverage, " + (mobile ? "black phone" : "light desktop"),
    async ({ page }) => {
      test.setTimeout(120000);
      const errors: string[] = [];
      page.on("pageerror", (e) => errors.push(page.url() + " — " + e.stack));
      if (mobile) {
        await page.setViewportSize({ width: 375, height: 800 });
        await page.addInitScript(() => localStorage.setItem("theme", "black"));
      }
      const paths = [
        "",
        "learn",
        "mathematics",
        "compare",
        "playground",
        "evaluation",
        "about",
        "neural-network",
        "case-studies",
        ...cases.map((_, i) => "case-studies/" + i),
        ...curriculum.map((_, i) => "learn/module/" + i),
        ...curriculum.flat().map((id) => "learn/" + id),
      ];
      for (const path of paths) {
        await page.goto("/" + path);
        await expect(
          page.locator("main h1,.hero h1").first(),
          path,
        ).toBeVisible();
        await page.evaluate(() => document.fonts.ready);
        expect(
          await page.evaluate(
            () => document.documentElement.scrollWidth - window.innerWidth,
          ),
          path,
        ).toBeLessThanOrEqual(1);
        await expect(page.locator("main")).not.toContainText("Page not found");
      }
      expect(errors).toEqual([]);
    },
  );
