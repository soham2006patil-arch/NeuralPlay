import { test, expect } from "@playwright/test";

test("trains a configured network in a worker and inspects a real update", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (err) => errors.push(err.message));
  await page.goto("/neural-network");
  await page.getByRole("button", { name: "Add layer", exact: true }).click();
  await page.getByTitle("Add neuron to H3").click();
  await page.getByRole("button", { name: /H3 unit 5 activation/ }).click();
  await expect(page.getByText("H3 · 5", { exact: true })).toBeVisible();
  await page.getByText(/Training settings ·/).click();
  await page.getByLabel("Optimizer").selectOption("SGD");
  await page
    .getByRole("combobox", { name: "Hidden activation" })
    .selectOption("ReLU");
  await page.getByRole("button", { name: "Train network" }).click();
  await page.getByRole("button", { name: "Final epoch" }).click();
  await expect(page.getByText("Epoch 150/150")).toBeVisible();
  await page
    .getByRole("button", { name: "Trace forward and backward" })
    .click();
  await expect(page.getByText("Inside update 900")).toBeVisible();
  const timeline = page.getByRole("slider", { name: "Timeline" }).last();
  await timeline.press("ArrowRight");
  await expect(page.getByText("Forward → H1")).toBeVisible();
  await page.getByText("Follow the operation in Python").click();
  await expect(page.locator(".py-line.marked")).toContainText("[forward]");
  await timeline.press("End");
  await expect(page.locator(".py-line.marked")).toContainText("[update]");
  await expect(page.getByText("Update the weights")).toBeVisible();
  await page.getByRole("button", { name: "Reset example" }).click();
  await expect(
    page.getByRole("button", { name: "Train network" }),
  ).toBeVisible();
  await expect(page.getByTitle("Add neuron to H3")).toHaveCount(0);
  expect(errors).toEqual([]);
});

test("steps through a grid world, checks the greedy policy and resets", async ({
  page,
}) => {
  await page.goto("/learn/q");
  const panel = page
    .locator("section.panel")
    .filter({ hasText: "Q-learning · grid world" });
  await panel.getByTitle("Next step").click();
  await expect(panel.locator(".np-update")).toHaveCount(1);
  await panel.getByTitle("Previous step").click();
  await expect(panel.locator(".np-update")).toHaveCount(0);
  await panel.getByRole("button", { name: "Finish training" }).click();
  await expect(panel.getByText("Episode 60 of 60")).toBeVisible();
  await expect(
    panel.locator('svg[aria-label="Reward per completed episode"] circle'),
  ).toHaveCount(60);
  await panel.getByText("Test the current greedy policy").click();
  await expect(panel.getByText("Goal reached", { exact: true })).toBeVisible();
  await panel.getByTitle("Inspect state 3", { exact: true }).click();
  await panel.getByRole("button", { name: "Follow agent" }).click();
  await panel.getByRole("button", { name: "Reset example" }).click();
  await expect(panel.getByText("Episode 1 of 60")).toBeVisible();
  await panel.getByText("Guided experiments").click();
  await panel.getByRole("button", { name: "Repeated routes" }).click();
  await panel.getByText("Follow the operation in Python").click();
  await expect(panel.locator(".py-line.marked")).toContainText("[update]");
  await expect(panel.locator(".py-workspace pre")).toContainText("0.05");
});

test("slides the CNN filter, updates the recurrent state and changes an activation on mobile", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/learn/cnn");
  const panel = page
    .locator("section.panel")
    .filter({ hasText: "Convolution · concept demo" });
  await expect(panel.locator(".np-calc code")).toContainText("= 3");
  await panel.getByRole("button", { name: "Row 1, column 3 · 1" }).click();
  await expect(panel.locator(".np-calc code")).toContainText("= 2");
  await panel.getByRole("slider", { name: "Timeline" }).press("End");
  await expect(panel.getByText("Pool window 4 of 4")).toBeVisible();
  expect(
    await page.evaluate(() => document.body.scrollWidth),
  ).toBeLessThanOrEqual(390);
  await page.goto("/learn/rnn");
  const rnn = page
    .locator("section.panel")
    .filter({ hasText: "Recurrent state · concept demo" });
  await rnn.getByTitle("Next step").click();
  await expect(rnn.locator(".np-calc code")).toContainText("0.664");
  await rnn.getByLabel("Input 1", { exact: true }).selectOption("0");
  await expect(rnn.locator(".np-calc")).toContainText("Start with h₀");
  await page.goto("/learn/activation");
  await page
    .locator("section.panel")
    .getByRole("button", { name: "Softmax" })
    .click();
  await expect(page.getByRole("slider", { name: /Logit 3/ })).toBeVisible();
});
