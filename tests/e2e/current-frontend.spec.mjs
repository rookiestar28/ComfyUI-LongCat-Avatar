import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { expect, test } from "@playwright/test";

const testDirectory = path.dirname(fileURLToPath(import.meta.url));
const workflow = JSON.parse(
  readFileSync(
    path.resolve(testDirectory, "..", "..", "example_workflows", "longcat-avatar1.5.json"),
    "utf8",
  ),
);

const workflowLongCatTypes = Object.freeze(
  workflow.nodes
    .map(({ type }) => type)
    .filter((type) => type.startsWith("LongCat_Video_"))
    .sort(),
);

async function loadPublicWorkflow(page) {
  await page.goto("/", { waitUntil: "domcontentloaded" });
  await page.waitForFunction(
    () => Boolean(window.app?.graph && window.app?.canvas),
    undefined,
    { timeout: 45_000 },
  );
  await page.evaluate(async () => {
    await window.app.ui.settings.setSettingValueAsync("Comfy.VueNodes.Enabled", false);
  });
  await page.waitForFunction(() => window.LiteGraph.vueNodesMode === false);
  await page.evaluate(async (workflowData) => {
    await window.app.loadGraphData(workflowData, true, true, null, {
      deferWarnings: true,
      silentAssetErrors: true,
      skipAssetScans: true,
    });
  }, workflow);
  await page.waitForFunction(
    (types) => {
      const present = new Set(
        window.app.graph._nodes.map((node) => node.comfyClass ?? node.type),
      );
      return types.every((type) => present.has(type));
    },
    workflowLongCatTypes,
  );
  const closeTemplateDialog = page.getByRole("button", { name: "Close dialog" });
  if (await closeTemplateDialog.isVisible()) {
    await closeTemplateDialog.click();
  }
  await expect(page.locator(".longcat-model-selector__display")).toHaveCount(1);
}

async function openRightSidePanel(page) {
  const parametersTab = page.getByTestId("panel-tab-parameters");
  if (!(await parametersTab.isVisible())) {
    await page.getByRole("button", { name: "Toggle properties panel" }).click();
  }
  await expect(parametersTab).toBeVisible();
}

test.describe("current ComfyUI frontend browser contract", () => {
  test.afterEach(async ({ page }) => {
    await page.evaluate(async () => {
      const api = window.app?.api;
      const socket = api?.socket;
      if (!api || !socket) return;

      // IMPORTANT: detach before closing so ComfyApi does not reconnect while
      // Playwright tears down the disposable page on Windows.
      api.socket = null;
      if (socket.readyState >= WebSocket.CLOSING) return;
      await new Promise((resolve) => {
        const timeout = setTimeout(resolve, 1_000);
        socket.addEventListener(
          "close",
          () => {
            clearTimeout(timeout);
            resolve();
          },
          { once: true },
        );
        socket.close(1000, "Playwright test complete");
      });
    });
  });

  test("loads the public workflow and captures a private comparable baseline", async ({
    page,
  }, testInfo) => {
    const runtimeErrors = [];
    page.on("pageerror", (error) => runtimeErrors.push(error.message));
    await loadPublicWorkflow(page);

    const state = await page.evaluate(() => {
      const nodes = window.app.graph._nodes;
      const presentTypes = nodes.map((node) => node.comfyClass ?? node.type);
      return {
        canvasVisible: Boolean(window.app.canvas?.canvas?.offsetParent),
        presentTypes,
        nodeCount: nodes.length,
      };
    });

    expect(state.canvasVisible).toBe(true);
    expect(state.presentTypes).toEqual(expect.arrayContaining(workflowLongCatTypes));
    expect(state.nodeCount).toBe(workflow.nodes.length);
    expect(runtimeErrors.filter((message) => /LongCat/iu.test(message))).toEqual([]);

    const screenshotPath = testInfo.outputPath(`${testInfo.project.name}-workflow.png`);
    await page.screenshot({ animations: "disabled", path: screenshotPath });
    await testInfo.attach(`${testInfo.project.name} workflow`, {
      contentType: "image/png",
      path: screenshotPath,
    });
  });

  test("keeps the model selector synchronized, dynamically sized, and serializable", async ({
    page,
  }) => {
    await loadPublicWorkflow(page);
    const selector = page.locator(".longcat-model-selector").first();
    const display = selector.locator(".longcat-model-selector__display");
    const beforeBox = await selector.boundingBox();
    expect(beforeBox).not.toBeNull();

    await display.click();
    await expect(selector.getByRole("listbox")).toBeVisible();
    const openBox = await selector.boundingBox();
    expect(openBox.height).toBeGreaterThan(beforeBox.height);
    await selector.getByRole("button", { name: /Official INT8/ }).click();
    await expect(selector.locator(".longcat-model-selector__label")).toHaveText("Official INT8");

    const serializedValue = await page.evaluate(() => {
      const node = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_Model",
      );
      const widget = node.widgets.find(
        (candidate) => candidate.name === "inference_weight_mode",
      );
      const serialized = window.app.graph.serialize();
      const serializedNode = serialized.nodes.find(
        (candidate) => String(candidate.id) === String(node.id),
      );
      return { serializedValue: serializedNode.widgets_values[0], widgetValue: widget.value };
    });
    expect(serializedValue).toEqual({
      serializedValue: "official_int8_sharded",
      widgetValue: "official_int8_sharded",
    });

    await page.evaluate(async () => {
      const serialized = window.app.graph.serialize();
      await window.app.loadGraphData(serialized, true, true, null, {
        deferWarnings: true,
        silentAssetErrors: true,
        skipAssetScans: true,
      });
    });
    await expect(page.locator(".longcat-model-selector__label")).toHaveText("Official INT8");
  });

  test("Crop Preview submits only its own partial output target", async ({ page }) => {
    await loadPublicWorkflow(page);
    let requestBody;
    await page.route("**/prompt", async (route) => {
      requestBody = route.request().postDataJSON();
      await route.fulfill({
        body: JSON.stringify({ node_errors: {}, number: 1, prompt_id: "e2e-intercepted" }),
        contentType: "application/json",
        status: 200,
      });
    });

    const cropNodeId = await page.evaluate(() => {
      const node = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_AudioCrop",
      );
      window.app.canvas.animateToBounds(node.boundingRect);
      return String(node.id);
    });
    await page.waitForTimeout(500);
    await page.waitForFunction(() => {
      const node = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_AudioCrop",
      );
      const widget = node.widgets.find(
        (candidate) => candidate.name === "longcat_audio_crop_execute",
      );
      return Number.isFinite(widget.last_y);
    });
    const clickPoint = await page.evaluate(() => {
      const node = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_AudioCrop",
      );
      const widget = node.widgets.find(
        (candidate) => candidate.name === "longcat_audio_crop_execute",
      );
      return window.app.canvasPosToClientPos([
        node.pos[0] + node.size[0] / 2,
        node.pos[1] + widget.last_y + 12,
      ]);
    });
    await page.mouse.click(clickPoint[0], clickPoint[1]);

    await expect.poll(() => requestBody).toBeTruthy();
    expect(requestBody).toBeTruthy();
    expect(requestBody.partial_execution_targets).toEqual([cropNodeId]);
  });

  test("switches between legacy canvas and Vue Nodes without losing the workflow", async ({
    page,
  }, testInfo) => {
    await loadPublicWorkflow(page);
    await page.evaluate(async () => {
      await window.app.ui.settings.setSettingValueAsync("Comfy.VueNodes.Enabled", false);
    });
    await expect.poll(() => page.evaluate(() => window.LiteGraph.vueNodesMode)).toBe(false);
    await expect(page.locator("[data-node-id]")).toHaveCount(0);
    const legacyPath = testInfo.outputPath(`${testInfo.project.name}-legacy.png`);
    await page.screenshot({ animations: "disabled", path: legacyPath });
    await testInfo.attach(`${testInfo.project.name} legacy renderer`, {
      contentType: "image/png",
      path: legacyPath,
    });

    await page.evaluate(async () => {
      await window.app.ui.settings.setSettingValueAsync("Comfy.VueNodes.Enabled", true);
    });
    await expect.poll(() => page.evaluate(() => window.LiteGraph.vueNodesMode)).toBe(true);
    await expect(page.locator("[data-node-id]")).toHaveCount(workflow.nodes.length);
    await expect(page.locator("canvas").first()).toBeVisible();
    const vuePath = testInfo.outputPath(`${testInfo.project.name}-vue-nodes.png`);
    await page.screenshot({ animations: "disabled", path: vuePath });
    await testInfo.attach(`${testInfo.project.name} Vue Nodes renderer`, {
      contentType: "image/png",
      path: vuePath,
    });
  });

  test("opens the selected LongCat model in the right-side properties panel", async ({
    page,
  }) => {
    await loadPublicWorkflow(page);
    await page.evaluate(() => {
      const node = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_Model",
      );
      window.app.canvas.selectNode(node);
    });
    await openRightSidePanel(page);
    await expect(page.getByText("(auto)Load LongCat Avatar Model", { exact: true })).toBeVisible();
    await expect(page.getByText("attention_mode", { exact: true })).toBeVisible();
    await expect(
      page.getByRole("button", { name: "Select LongCat model folder mode" }),
    ).toBeVisible();
    await page.getByTestId("panel-tab-info").click();
    await expect(page.getByText("inference_weight_mode", { exact: true })).toBeVisible();
    await expect(page.getByText("model", { exact: true }).last()).toBeVisible();
  });

  test("reports an injected missing node without misreporting LongCat nodes", async ({
    page,
  }, testInfo) => {
    await loadPublicWorkflow(page);
    const missingType = "LCA_E2E_Intentional_Missing_Node";
    await page.evaluate(
      async ({ missingType, workflowData }) => {
        const invalidWorkflow = structuredClone(workflowData);
        invalidWorkflow.last_node_id = 99001;
        invalidWorkflow.nodes.push({
          flags: {},
          id: 99001,
          inputs: [],
          mode: 0,
          order: invalidWorkflow.nodes.length,
          outputs: [],
          pos: [0, 0],
          properties: {},
          size: [240, 80],
          type: missingType,
          widgets_values: [],
        });
        await window.app.loadGraphData(invalidWorkflow, true, true, null, {
          deferWarnings: false,
          silentAssetErrors: false,
          skipAssetScans: true,
        });
      },
      { missingType, workflowData: workflow },
    );

    const missingState = await page.evaluate((longCatTypes) => {
      const nodes = window.app.graph._nodes;
      const missingNode = nodes.find((node) => node.has_errors);
      window.app.canvas.selectNode(missingNode);
      window.app.canvas.animateToBounds(missingNode.boundingRect);
      return {
        missingNodes: nodes
          .filter((node) => node.has_errors)
          .map((node) => node.type ?? node.comfyClass),
        presentLongCat: nodes
          .map((node) => node.comfyClass ?? node.type)
          .filter((type) => longCatTypes.includes(type)),
      };
    }, workflowLongCatTypes);
    expect(missingState.missingNodes).toContain(missingType);
    expect(missingState.presentLongCat.sort()).toEqual(workflowLongCatTypes);
    await openRightSidePanel(page);
    await expect(page.getByRole("heading", { name: missingType })).toBeVisible();
    const screenshotPath = testInfo.outputPath(`${testInfo.project.name}-missing-node.png`);
    await page.screenshot({ animations: "disabled", path: screenshotPath });
    await testInfo.attach(`${testInfo.project.name} missing-node report`, {
      contentType: "image/png",
      path: screenshotPath,
    });
  });

  test("converts a LongCat node to a subgraph and exposes widget promotion", async ({ page }) => {
    await loadPublicWorkflow(page);
    const conversion = await page.evaluate(() => {
      const modelNode = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_Model",
      );
      const result = window.app.graph.convertToSubgraph(new Set([modelNode]));
      const innerModel = result.subgraph.nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_Model",
      );
      window.app.canvas.selectNode(result.node);
      return {
        hostId: String(result.node.id),
        innerId: String(innerModel.id),
        subgraphId: String(result.subgraph.id),
      };
    });
    expect(conversion.hostId).toBeTruthy();
    expect(conversion.innerId).toBeTruthy();
    expect(conversion.subgraphId).toBeTruthy();

    await openRightSidePanel(page);
    await page.getByRole("button", { name: /ADVANCED INPUTS/ }).click();
    const widgetLabel = page.getByText("attention_mode", { exact: true });
    await expect(widgetLabel).toBeVisible();
    const widgetItem = widgetLabel.locator("xpath=ancestor::*[contains(@class, 'widget-item')]");
    await widgetItem.getByTestId("widget-actions-menu-button").click();
    await page.getByRole("button", { name: "Show input" }).click();

    const promotion = await page.evaluate(async ({ hostId }) => {
      const root = window.app.graph.rootGraph;
      const hostNode = root._nodes.find((node) => String(node.id) === hostId);
      const serialized = root.serialize();
      const beforeReload = {
        inputs: hostNode.inputs.map(({ name, widgetId }) => ({ name, widgetId })),
        serialized,
      };
      await window.app.loadGraphData(serialized, true, true, null, {
        deferWarnings: true,
        silentAssetErrors: true,
        skipAssetScans: true,
      });
      const reloadedHost = window.app.graph._nodes.find(
        (node) => String(node.id) === hostId,
      );
      return {
        beforeInputs: beforeReload.inputs,
        reloadedInputs: reloadedHost.inputs.map(({ name, widgetId }) => ({ name, widgetId })),
        hasSubgraphDefinition: (serialized.definitions?.subgraphs?.length ?? 0) > 0,
      };
    }, conversion);
    expect(promotion.hasSubgraphDefinition).toBe(true);
    expect(promotion.beforeInputs).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ name: "attention_mode" }),
      ]),
    );
    expect(promotion.reloadedInputs).toEqual(promotion.beforeInputs);
  });
});
