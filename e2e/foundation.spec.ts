import { test, expect } from "@playwright/test";
import { foundationTopics } from "../src/content/FoundationTopics";

for (const [id, topics] of Object.entries(foundationTopics)) {
  test(
    "explore each " + id + " experiment by direct link",
    async ({ page }) => {
      const errors: string[] = [];
      page.on("pageerror", (error) => errors.push(error.message));
      for (const [i, title] of topics.entries()) {
        const compact = i % 2 === 0;
        await page.setViewportSize(
          compact ? { width: 375, height: 812 } : { width: 1320, height: 976 },
        );
        await page.goto("/learn/" + id + "?topic=" + i);
        const panel = page
          .locator("section.panel")
          .filter({
            has: page.getByRole("heading", { name: title, exact: true }),
          })
          .last();
        await expect(panel).toBeVisible();
        const toggle = page.getByRole("button", {
          name: compact ? "Black theme" : "Light theme",
          exact: true,
        });
        if (await toggle.isVisible()) await toggle.click();
        await expect(panel.locator(".katex")).toBeVisible();
        await expect(panel.locator("svg.graph")).toBeVisible();
        const slider = panel.locator("[type=range]").first();
        const start = await slider.inputValue();
        await slider.press(
          Number(start) === Number(await slider.getAttribute("max"))
            ? "Home"
            : "End",
        );
        await expect(slider).not.toHaveValue(start);
        await expect(panel).not.toContainText(/NaN|undefined ×|Infinity/);
        await panel
          .getByText("Python for this calculation", { exact: true })
          .click();
        await expect(panel.locator("pre")).toContainText("print");
        await panel.getByRole("button", { name: "Using libraries" }).click();
        await expect(panel.locator("pre")).toContainText("import");
        await panel.getByRole("button", { name: "Reset example" }).click();
        await expect(slider).toHaveValue(start);
        expect(
          await page.evaluate(
            () => document.documentElement.scrollWidth <= innerWidth + 1,
          ),
        ).toBe(true);
      }
      expect(errors).toEqual([]);
    },
  );
}
test("replay a gradient step on a 3D surface and change experiment", async ({
  page,
}) => {
  await page.goto("/learn/gradient");
  const panel = page
    .locator("section.panel")
    .filter({ has: page.getByText("Descent laboratory", { exact: true }) });
  await panel
    .getByRole("combobox", { name: /Plot/ })
    .selectOption({ label: "3D surface" });
  await panel.getByTitle("Next step").click();
  await expect(panel.getByLabel("Timeline")).toHaveValue("1");
  await expect(panel.locator(".stats")).toContainText("(0.48, 0.48)");
  await panel.getByTitle("Previous step").click();
  await expect(panel.getByLabel("Timeline")).toHaveValue("0");
  await panel.getByTitle("Full screen").click();
  await expect(panel).toHaveClass(/full/);
  await page.keyboard.press("Escape");
  await expect(panel).not.toHaveClass(/full/);
  await page
    .getByRole("combobox", { name: /Worked experiment/ })
    .selectOption({ label: "Adam optimizer" });
  await expect(page).toHaveURL(/topic=5/);
  await expect(
    panel.getByRole("combobox", { name: /Update rule/ }),
  ).toHaveValue("Adam");
});
