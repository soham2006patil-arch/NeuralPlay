import { test, expect, type Page } from "@playwright/test";
import { readFile } from "node:fs/promises";
import { parseCsv } from "../src/algorithms/csv";

const example =
  "x,y,c,z\n1,2,0,4\n2,8,1,8\n3,5,0,2\n4,8,0,4\n5,4,1,8\n6,16,1,1";
const pair = "hours,score\n1,2\n2,3\n3,5\n4,8\n5,6\n6,9";
async function upload(page: Page, source: string) {
  await page.getByLabel("Choose CSV").setInputFiles({
    name: "local.csv",
    mimeType: "text/csv",
    buffer: Buffer.from(source),
  });
}
async function apply(page: Page) {
  await page.getByRole("button", { name: "Use selected columns" }).click();
}
test.beforeEach(async ({ page }) => {
  await page.goto("/playground");
});

test("class import maps c, lists missing values, keeps data local, and exports the original coordinates", async ({
  page,
}) => {
  const posted: string[] = [];
  page.on("request", (r) => {
    if (r.method() !== "GET") posted.push(r.url());
  });
  await upload(page, pair);
  await expect(page.getByRole("alert")).toContainText("binary target");
  await upload(page, example.replace("2,8,1", "2,,1"));
  await expect(page.getByText(/Feature y · 1 missing/)).toBeVisible();
  await apply(page);
  await expect(page.getByRole("alert")).toContainText("numeric");
  await upload(page, example);
  await expect(page.getByLabel("Class c", { exact: true })).toHaveValue("c");
  await page.getByLabel("Class c", { exact: true }).selectOption("x");
  await apply(page);
  await expect(page.getByRole("alert")).toContainText("distinct");
  await page.getByLabel("Class c", { exact: true }).selectOption("c");
  await apply(page);
  await expect(
    page.getByRole("heading", { name: "Local CSV · scaled data" }),
  ).toBeVisible();
  await expect(
    page.getByRole("img", { name: "Class 0 · 3 rows, class 1 · 3 rows" }),
  ).toBeVisible();
  const pending = page.waitForEvent("download");
  await page.getByText("Download CSV").click();
  const raw = await readFile(await (await pending).path(), "utf8");
  const csv = parseCsv(raw);
  expect(csv.headers).toEqual(["x", "y", "c"]);
  expect(csv.rows.at(-1)).toEqual(["6", "16", "1"]);
  await upload(page, raw);
  await apply(page);
  await expect(page.locator(".box .scatter circle")).toHaveCount(6);
  expect(posted).toEqual([]);
});
test("two-column regression never reuses the target and optional z unlocks multiple regression", async ({
  page,
}) => {
  await page.getByRole("button", { name: "Regression", exact: true }).click();
  const model = page.getByRole("combobox", { name: "Model", exact: true });
  await model.selectOption({ label: "Multiple linear regression" });
  await upload(page, pair);
  await apply(page);
  await expect(model).toHaveValue("Linear regression");
  await expect(model.locator("option", { hasText: "Multiple" })).toHaveCount(0);
  await upload(page, example);
  await page.getByLabel("Feature z", { exact: true }).selectOption("y");
  await apply(page);
  await expect(page.getByRole("alert")).toContainText("distinct");
  await page.getByLabel("Feature z", { exact: true }).selectOption("z");
  await apply(page);
  await model.selectOption({ label: "Multiple linear regression" });
  await expect(page.getByRole("slider", { name: "Rotation" })).toBeVisible();
  await page.getByText("Inspect distributions and correlations").click();
  await expect(page.getByRole("img", { name: /histogram/ })).toHaveCount(3);
  await expect(page.locator("table").first()).not.toContainText("Class c");
});
test("mobile clustering selects only x and y and respects dark appearance", async ({
  page,
}) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await page.getByTitle("Black theme").click();
  await page.getByRole("button", { name: "Clustering", exact: true }).click();
  await upload(page, pair);
  await expect(page.getByLabel("Feature z", { exact: true })).toHaveCount(0);
  await apply(page);
  await page.getByText("Inspect distributions and correlations").click();
  await expect(page.getByRole("img", { name: /histogram/ })).toHaveCount(2);
  await expect(page.getByText("Class distribution")).toHaveCount(0);
  await expect(page.locator(".box table")).toContainText("Feature y");
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth + 1,
    ),
  ).toBe(true);
});
test("plot edits, local import, reset and generator limits stay synchronized", async ({
  page,
}) => {
  const chart = page.locator(".box .scatter");
  await page.getByRole("slider", { name: "Samples" }).press("Home");
  await page.getByRole("button", { name: "Add 1" }).click();
  await chart.click();
  await expect(chart.locator("circle")).toHaveCount(21);
  await page.getByRole("button", { name: "Delete" }).click();
  await chart.click();
  await expect(chart.locator("circle")).toHaveCount(20);
  await upload(page, example);
  await apply(page);
  await expect(chart.locator("circle")).toHaveCount(6);
  await page.getByRole("button", { name: "Reset dataset" }).click();
  await expect(chart.locator("circle")).toHaveCount(90);
  await expect(page.getByRole("slider", { name: "Samples" })).toHaveValue("90");
  await expect(
    page.getByRole("button", { name: "Use selected columns" }),
  ).toHaveCount(0);
  await expect(
    page.getByRole("heading", { name: "Synthetic dataset" }),
  ).toBeVisible();
});
