import { readFileSync } from "node:fs";
import { writeFile } from "node:fs/promises";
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

const legacyModelValues = workflow.nodes.find(({ type }) => type === "LongCat_Video_SM_Model")
  .widgets_values;

const workflowLongCatTypes = Object.freeze(
  workflow.nodes
    .map(({ type }) => type)
    .filter((type) => type.startsWith("LongCat_Video_"))
    .sort(),
);

async function attachJson(testInfo, name, value) {
  const file = testInfo.outputPath(`${name}.json`);
  await writeFile(file, JSON.stringify(value, null, 2), "utf8");
  await testInfo.attach(name, { contentType: "application/json", path: file });
}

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

async function clickCropPreview(page) {
  await page.waitForFunction(() => {
    const node = window.app.graph._nodes.find(
      (candidate) => candidate.comfyClass === "LongCat_Video_SM_AudioCrop",
    );
    const widget = node?.widgets?.find(
      (candidate) => candidate.name === "longcat_audio_crop_execute",
    );
    return Number.isFinite(widget?.last_y);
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

    const state = await page.evaluate(async () => {
      const nodes = window.app.graph._nodes;
      const presentTypes = nodes.map((node) => node.comfyClass ?? node.type);
      const serialized = window.app.graph.serialize();
      const sampler = serialized.nodes.find(
        (node) => node.type === "LongCat_Video_SM_Sampler",
      );
      const crop = serialized.nodes.find(
        (node) => node.type === "LongCat_Video_SM_AudioCrop",
      );
      const inputIndex = sampler.inputs.findIndex((input) => input.name === "mux_audio");
      const muxInput = sampler.inputs[inputIndex];
      const muxLink = serialized.links.find((link) => link[0] === muxInput.link);
      const prompt = await window.app.graphToPrompt();
      return {
        canvasVisible: Boolean(window.app.canvas?.canvas?.offsetParent),
        presentTypes,
        nodeCount: nodes.length,
        frontendVersion: prompt.workflow.extra.frontendVersion,
        nativeMux: {
          cropHasLink: crop.outputs[0].links.includes(muxInput.link),
          inputIndex,
          inputLink: muxInput.link,
          inputNames: sampler.inputs.map(({ name }) => name),
          link: muxLink,
        },
      };
    });

    const savedSampler = workflow.nodes.find(({ type }) => type === "LongCat_Video_SM_Sampler");
    const savedMux = workflow.links.find(([id]) => id === 63);
    const savedInputNames = savedSampler.inputs.map(({ name }) => name);
    const { frontendVersion, nativeMuxTargetSlot } = testInfo.project.metadata;
    await attachJson(testInfo, "mux-slots", {
      frontendVersion: state.frontendVersion,
      saved: { inputNames: savedInputNames, inputIndex: savedMux[4], link: savedMux },
      live: state.nativeMux,
    });

    expect(state.canvasVisible).toBe(true);
    expect(state.presentTypes).toEqual(expect.arrayContaining(workflowLongCatTypes));
    expect(state.nodeCount).toBe(workflow.nodes.length);
    expect(workflow.extra.frontendVersion).toBe("1.50.3");
    expect(state.frontendVersion).toBe(frontendVersion);
    expect(savedMux).toEqual([63, 42, 0, 2, 4, "AUDIO"]);
    expect(savedInputNames[4]).toBe("mux_audio");
    expect(state.nativeMux.cropHasLink).toBe(true);
    expect(state.nativeMux.inputLink).toBe(63);
    expect(state.nativeMux.inputIndex).toBe(nativeMuxTargetSlot);
    expect(state.nativeMux.link[4]).toBe(state.nativeMux.inputIndex);
    expect(state.nativeMux.link).toEqual([63, 42, 0, 2, nativeMuxTargetSlot, "AUDIO"]);
    expect(runtimeErrors.filter((message) => /LongCat/iu.test(message))).toEqual([]);

    const screenshotPath = testInfo.outputPath(`${testInfo.project.name}-workflow.png`);
    await page.screenshot({ animations: "disabled", path: screenshotPath });
    await testInfo.attach(`${testInfo.project.name} workflow`, {
      contentType: "image/png",
      path: screenshotPath,
    });

    await page.evaluate(() => {
      const crop = window.app.graph._nodes.find(
        (node) => node.comfyClass === "LongCat_Video_SM_AudioCrop",
      );
      const sampler = window.app.graph._nodes.find(
        (node) => node.comfyClass === "LongCat_Video_SM_Sampler",
      );
      const left = Math.min(crop.boundingRect[0], sampler.boundingRect[0]);
      const top = Math.min(crop.boundingRect[1], sampler.boundingRect[1]);
      const right = Math.max(
        crop.boundingRect[0] + crop.boundingRect[2],
        sampler.boundingRect[0] + sampler.boundingRect[2],
      );
      const bottom = Math.max(
        crop.boundingRect[1] + crop.boundingRect[3],
        sampler.boundingRect[1] + sampler.boundingRect[3],
      );
      window.app.canvas.animateToBounds(
        [left, top, right - left, bottom - top],
        { duration: 1, zoom: 0.7 },
      );
    });
    await page.waitForTimeout(100);
    const muxScreenshotPath = testInfo.outputPath(
      `${testInfo.project.name}-native-mux-link.png`,
    );
    await page.screenshot({ animations: "disabled", path: muxScreenshotPath });
    await testInfo.attach(`${testInfo.project.name} native mux link`, {
      contentType: "image/png",
      path: muxScreenshotPath,
    });
  });

  test("keeps the model selector synchronized, dynamically sized, and serializable", async ({
    page,
  }, testInfo) => {
    await loadPublicWorkflow(page);
    await page.evaluate(() => {
      const node = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_Model",
      );
      node.setSize([420, Math.max(node.size[1], 240)]);
      window.app.canvas.selectNode(node);
      window.app.canvas.animateToBounds(node.boundingRect, { duration: 1, zoom: 0.35 });
    });
    await page.waitForTimeout(100);
    const selector = page.locator(".longcat-model-selector").first();
    const display = selector.locator(".longcat-model-selector__display");
    const beforeBox = await selector.boundingBox();
    expect(beforeBox).not.toBeNull();

    const preChangeInventory = await page.evaluate(() => {
      const node = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_Model",
      );
      const sourceWidget = node.widgets.find(
        (candidate) => candidate.name === "inference_weight_mode",
      );
      const domWidget = node.widgets.find(
        (candidate) => candidate.name === "longcat_inference_weight_mode_selector",
      );
      node.__lca107NotificationCount = 0;
      node.__lca107VersionIncrementCount = 0;
      const originalOnWidgetChanged = node.onWidgetChanged;
      node.onWidgetChanged = function (...args) {
        this.__lca107NotificationCount += 1;
        return originalOnWidgetChanged?.apply(this, args);
      };
      const originalIncrementVersion = node.graph.incrementVersion;
      node.graph.incrementVersion = function (...args) {
        node.__lca107VersionIncrementCount += 1;
        return originalIncrementVersion.apply(this, args);
      };
      const serialized = window.app.graph.serialize();
      const serializedNode = serialized.nodes.find(
        (candidate) => String(candidate.id) === String(node.id),
      );
      return {
        domPromptSerialize: domWidget.options.serialize,
        domWorkflowSerialize: domWidget.serialize,
        namedValues: serializedNode.widgets_values_named,
        sourceValue: sourceWidget.value,
        widgetNames: node.widgets.map(({ name }) => name),
        workflowValues: serializedNode.widgets_values,
      };
    });

    await display.click();
    await expect(selector.getByRole("listbox")).toBeVisible();
    const openBox = await selector.boundingBox();
    expect(openBox.height).toBeGreaterThan(beforeBox.height);
    const baselinePath = testInfo.outputPath(
      `${testInfo.project.name}-model-selector-baseline.png`,
    );
    await page.screenshot({ animations: "disabled", path: baselinePath });
    await testInfo.attach(`${testInfo.project.name} model selector baseline`, {
      contentType: "image/png",
      path: baselinePath,
    });
    await display.click();
    await expect(selector.getByRole("listbox")).toHaveCount(0);
    await page.evaluate(() => {
      const node = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_Model",
      );
      const sourceWidget = node.widgets.find(
        (candidate) => candidate.name === "inference_weight_mode",
      );
      sourceWidget.options.values.push(
        "future_host_mode",
        "future_host_mode",
        "future_<b>mode</b>",
        null,
      );
    });
    await display.click();
    await expect(selector.getByRole("listbox")).toBeVisible();
    const liveOptionLabels = await selector
      .locator(".longcat-model-dropdown__title")
      .allTextContents();
    const expandedBox = await selector.boundingBox();
    const dropdownMetrics = await selector.getByRole("listbox").evaluate((element) => {
      const listBounds = element.getBoundingClientRect();
      const scaleY = listBounds.height / element.offsetHeight;
      // The list is sized to all built-in modes. Keep this count in the test: a count read from
      // the product would still pass after a built-in card was lost.
      const builtInCardCount = 6;
      const lastBuiltInCard = element.querySelectorAll(".longcat-model-dropdown__item")[builtInCardCount - 1];
      const clientTop = listBounds.top + element.clientTop * scaleY;
      const lastBuiltInCardBottom = (lastBuiltInCard.getBoundingClientRect().bottom - clientTop) / scaleY;
      const bottomPadding = Number.parseFloat(getComputedStyle(element).paddingBottom);
      return {
        clientHeight: element.clientHeight,
        scrollHeight: element.scrollHeight,
        builtInCardsHeight: lastBuiltInCardBottom + bottomPadding,
      };
    });
    expect(expandedBox.height).toBeLessThanOrEqual(openBox.height + 2);
    expect(Math.abs(dropdownMetrics.clientHeight - dropdownMetrics.builtInCardsHeight)).toBeLessThanOrEqual(1);
    expect(dropdownMetrics.scrollHeight).toBeGreaterThan(dropdownMetrics.clientHeight);
    await selector.getByRole("button", { name: /future_host_mode/ }).scrollIntoViewIfNeeded();
    const currentPath = testInfo.outputPath(
      `${testInfo.project.name}-model-selector-current.png`,
    );
    await page.screenshot({ animations: "disabled", path: currentPath });
    await testInfo.attach(`${testInfo.project.name} model selector current`, {
      contentType: "image/png",
      path: currentPath,
    });
    await selector.getByRole("button", { name: /future_host_mode/ }).click();
    await expect(selector.locator(".longcat-model-selector__label")).toHaveText(
      "future_host_mode",
    );
    const futureState = await page.evaluate(async () => {
      const node = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_Model",
      );
      const serializedNode = window.app.graph
        .serialize()
        .nodes.find((candidate) => String(candidate.id) === String(node.id));
      const prompt = await window.app.graphToPrompt();
      return {
        promptValue: prompt.output[String(node.id)].inputs.inference_weight_mode,
        sourceValue: node.widgets.find(({ name }) => name === "inference_weight_mode").value,
        workflowValue: serializedNode.widgets_values[0],
      };
    });
    expect(futureState).toEqual({
      promptValue: "future_host_mode",
      sourceValue: "future_host_mode",
      workflowValue: "future_host_mode",
    });
    await selector.getByRole("button", { name: "Select LongCat model folder mode" }).click();
    await expect(selector.getByText("No curated local path", { exact: true })).toHaveCount(2);
    await selector.getByRole("button", { name: "Select LongCat model folder mode" }).click();
    await display.click();
    await selector.getByRole("button", { name: /Official INT8/ }).click();
    await expect(selector.locator(".longcat-model-selector__label")).toHaveText("Official INT8");

    const notificationState = await page.evaluate(() => {
      const node = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_Model",
      );
      const sourceWidget = node.widgets.find(
        (candidate) => candidate.name === "inference_weight_mode",
      );
      sourceWidget.value = "official_sharded";
      sourceWidget.callback?.(
        sourceWidget.value,
        window.app.canvas,
        node,
        sourceWidget,
      );
      return {
        label: document.querySelector(".longcat-model-selector__label")?.textContent,
        notificationCount: node.__lca107NotificationCount,
        sourceValue: sourceWidget.value,
        versionIncrementCount: node.__lca107VersionIncrementCount,
      };
    });

    expect.soft(preChangeInventory.domPromptSerialize).toBe(false);
    expect.soft(preChangeInventory.domWorkflowSerialize).toBe(false);
    expect.soft(preChangeInventory.widgetNames).toContain("inference_weight_mode");
    expect.soft(preChangeInventory.namedValues ?? {}).not.toHaveProperty(
      "longcat_inference_weight_mode_selector",
    );
    expect.soft(preChangeInventory.workflowValues).toEqual([...legacyModelValues, "official", "auto"]);
    expect.soft(liveOptionLabels).toContain("future_host_mode");
    expect.soft(liveOptionLabels.filter((label) => label === "future_host_mode")).toHaveLength(1);
    expect.soft(selector.locator(".longcat-model-dropdown__title b")).toHaveCount(0);
    expect.soft(notificationState).toEqual({
      label: "Official Sharded",
      notificationCount: 2,
      sourceValue: "official_sharded",
      versionIncrementCount: 2,
    });

    await display.click();
    await selector.getByRole("button", { name: /Official INT8/ }).click();
    await expect
      .poll(() =>
        page.evaluate(() => {
          const node = window.app.graph._nodes.find(
            (candidate) => candidate.comfyClass === "LongCat_Video_SM_Model",
          );
          return {
            notificationCount: node.__lca107NotificationCount,
            versionIncrementCount: node.__lca107VersionIncrementCount,
          };
        }),
      )
      .toEqual({ notificationCount: 3, versionIncrementCount: 3 });

    const roundTripState = await page.evaluate(async () => {
      const node = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_Model",
      );
      const widget = node.widgets.find(
        (candidate) => candidate.name === "inference_weight_mode",
      );
      const domWidget = node.widgets.find(
        (candidate) => candidate.name === "longcat_inference_weight_mode_selector",
      );
      domWidget.options.setValue("not_a_host_option");
      const serialized = window.app.graph.serialize();
      const serializedNode = serialized.nodes.find(
        (candidate) => String(candidate.id) === String(node.id),
      );
      const prompt = await window.app.graphToPrompt();
      const clone = node.clone();
      clone.pos = [node.pos[0] + 460, node.pos[1]];
      window.app.graph.add(clone);
      const cloneWidget = clone.widgets.find(
        (candidate) => candidate.name === "inference_weight_mode",
      );
      const cloneDomWidgets = clone.widgets.filter(
        (candidate) => candidate.name === "longcat_inference_weight_mode_selector",
      );
      const cloneState = {
        domCount: cloneDomWidgets.length,
        label: cloneDomWidgets[0]?.element.querySelector(
          ".longcat-model-selector__label",
        )?.textContent,
        value: cloneWidget.value,
        workflowValues: clone.serialize().widgets_values,
      };
      window.app.graph.remove(clone);
      return {
        cloneState,
        namedValues: serializedNode.widgets_values_named,
        promptInputs: prompt.output[String(node.id)].inputs,
        serializedValue: serializedNode.widgets_values[0],
        widgetValue: widget.value,
        workflowValues: serializedNode.widgets_values,
      };
    });
    expect(roundTripState.serializedValue).toBe("official_int8_sharded");
    expect(roundTripState.widgetValue).toBe("official_int8_sharded");
    const expectedRoundTripValues = ["official_int8_sharded", ...legacyModelValues.slice(1), "official", "auto"];
    expect(roundTripState.workflowValues).toEqual(expectedRoundTripValues);
    expect(roundTripState.namedValues ?? {}).not.toHaveProperty(
      "longcat_inference_weight_mode_selector",
    );
    expect(roundTripState.promptInputs).toMatchObject({
      companion_asset_source: "official",
      comfyorg_dit_file: "auto",
      inference_weight_mode: "official_int8_sharded",
    });
    expect(roundTripState.promptInputs).not.toHaveProperty(
      "longcat_inference_weight_mode_selector",
    );
    expect(roundTripState.cloneState).toEqual({
      domCount: 1,
      label: "Official INT8",
      value: "official_int8_sharded",
      workflowValues: expect.any(Array),
    });
    expect(roundTripState.cloneState.workflowValues).toEqual(expectedRoundTripValues);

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

  test("migrates legacy selector values without shifting backend widgets", async ({ page }, testInfo) => {
    await loadPublicWorkflow(page);
    const namedValuesRestore = await page.evaluate(() =>
      window.app.ui.settings.getSettingValue("Comfy.Workflow.NamedValuesRestore"),
    );
    await attachJson(testInfo, "named-restore", { namedValuesRestore });
    expect(namedValuesRestore).toBe(testInfo.project.metadata.namedValuesRestore);
    const migration = await page.evaluate(async (workflowData) => {
      const load = async (values, namedValues) => {
        const legacy = structuredClone(workflowData);
        const serializedModel = legacy.nodes.find(
          (candidate) => candidate.type === "LongCat_Video_SM_Model",
        );
        serializedModel.widgets_values = values;
        if (namedValues) {
          serializedModel.widgets_values_named = namedValues;
        } else {
          delete serializedModel.widgets_values_named;
        }
        await window.app.loadGraphData(legacy, true, true, null, {
          deferWarnings: true,
          silentAssetErrors: true,
          skipAssetScans: true,
        });
        const node = window.app.graph._nodes.find(
          (candidate) => candidate.comfyClass === "LongCat_Video_SM_Model",
        );
        const serialized = window.app.graph.serialize();
        const roundTripped = serialized.nodes.find(
          (candidate) => String(candidate.id) === String(node.id),
        );
        const prompt = await window.app.graphToPrompt();
        return {
          domCount: node.widgets.filter(
            ({ name }) => name === "longcat_inference_weight_mode_selector",
          ).length,
          label: node.widgets
            .find(({ name }) => name === "longcat_inference_weight_mode_selector")
            .element.querySelector(".longcat-model-selector__label")?.textContent,
          namedValues: roundTripped.widgets_values_named,
          promptInputs: prompt.output[String(node.id)].inputs,
          values: Object.fromEntries(
            node.widgets
              .filter(({ name }) =>
                [
                  "inference_weight_mode",
                  "attention_mode",
                  "auto_download_missing_weights",
                  "vae",
                  "lora",
                ].includes(name),
              )
              .map(({ name, value }) => [name, value]),
          ),
          workflowValues: roundTripped.widgets_values,
        };
      };

      const oldMissingBoolean = await load([
        "official_sharded",
        "official_sharded",
        "sageattn",
        "LongCat-Video-Avatar-vae.safetensors",
        "LongCat-Video-Avatar-vae.safetensors",
        "longcat-avatar-dmd_lora.safetensors",
      ]);
      const oldExplicitBoolean = await load([
        "official_int8_sharded",
        "official_int8_sharded",
        "sdpa",
        false,
        "LongCat-Video-Avatar-vae.safetensors",
        "longcat-avatar-dmd_lora.safetensors",
      ]);
      const invalidCurrentValue = await load([
        "retired_host_mode",
        "sdpa",
        true,
        "LongCat-Video-Avatar-vae.safetensors",
        "longcat-avatar-dmd_lora.safetensors",
      ]);
      const namedAuthority = await load(
        [
          "official_sharded",
          "official_sharded",
          "sageattn",
          "LongCat-Video-Avatar-vae.safetensors",
          "LongCat-Video-Avatar-vae.safetensors",
          "longcat-avatar-dmd_lora.safetensors",
        ],
        {
          attention_mode: "sdpa",
          auto_download_missing_weights: false,
          inference_weight_mode: "official_int8_sharded",
          longcat_inference_weight_mode_selector: "official_sharded",
          lora: "longcat-avatar-dmd_lora.safetensors",
          vae: "LongCat-Video-Avatar-vae.safetensors",
        },
      );
      return { invalidCurrentValue, namedAuthority, oldExplicitBoolean, oldMissingBoolean };
    }, workflow);

    expect(migration.oldMissingBoolean.values).toEqual({
      attention_mode: "sageattn",
      auto_download_missing_weights: true,
      inference_weight_mode: "official_sharded",
      lora: "longcat-avatar-dmd_lora.safetensors",
      vae: "LongCat-Video-Avatar-vae.safetensors",
    });
    expect(migration.oldMissingBoolean.workflowValues).toEqual([
      "official_sharded",
      "sageattn",
      true,
      "LongCat-Video-Avatar-vae.safetensors",
      "longcat-avatar-dmd_lora.safetensors",
      "official",
      "auto",
    ]);
    expect(migration.oldMissingBoolean.promptInputs).toMatchObject(
      migration.oldMissingBoolean.values,
    );
    expect(migration.oldMissingBoolean.label).toBe("Official Sharded");

    expect(migration.oldExplicitBoolean.values).toEqual({
      attention_mode: "sdpa",
      auto_download_missing_weights: false,
      inference_weight_mode: "official_int8_sharded",
      lora: "longcat-avatar-dmd_lora.safetensors",
      vae: "LongCat-Video-Avatar-vae.safetensors",
    });
    expect(migration.oldExplicitBoolean.workflowValues).toEqual([
      "official_int8_sharded",
      "sdpa",
      false,
      "LongCat-Video-Avatar-vae.safetensors",
      "longcat-avatar-dmd_lora.safetensors",
      "official",
      "auto",
    ]);
    expect(migration.invalidCurrentValue.label).toBe("retired_host_mode");
    expect(migration.invalidCurrentValue.values.inference_weight_mode).toBe(
      "retired_host_mode",
    );
    expect(migration.invalidCurrentValue.workflowValues[0]).toBe("retired_host_mode");
    expect(migration.invalidCurrentValue.workflowValues).toEqual([
      "retired_host_mode",
      "sdpa",
      true,
      "LongCat-Video-Avatar-vae.safetensors",
      "longcat-avatar-dmd_lora.safetensors",
      "official",
      "auto",
    ]);
    expect(migration.namedAuthority.values).toEqual({
      attention_mode: "sdpa",
      auto_download_missing_weights: false,
      inference_weight_mode: "official_int8_sharded",
      lora: "longcat-avatar-dmd_lora.safetensors",
      vae: "LongCat-Video-Avatar-vae.safetensors",
    });
    expect(migration.namedAuthority.workflowValues).toEqual([
      "official_int8_sharded",
      "sdpa",
      false,
      "LongCat-Video-Avatar-vae.safetensors",
      "longcat-avatar-dmd_lora.safetensors",
      "official",
      "auto",
    ]);
    expect(migration.namedAuthority.label).toBe("Official INT8");
    for (const state of Object.values(migration)) {
      expect(state.domCount).toBe(1);
      expect(state.namedValues ?? {}).not.toHaveProperty(
        "longcat_inference_weight_mode_selector",
      );
      expect(state.promptInputs).not.toHaveProperty(
        "longcat_inference_weight_mode_selector",
      );
    }
  });

  test("keeps sampler controls truthful while switching the optional image contract", async ({
    page,
  }) => {
    await loadPublicWorkflow(page);
    await page.evaluate(async (workflowData) => {
      const legacy = structuredClone(workflowData);
      const sampler = legacy.nodes.find(
        (candidate) => candidate.type === "LongCat_Video_SM_Sampler",
      );
      sampler.widgets_values[4] = 37;
      sampler.widgets_values[5] = 7.5;
      sampler.widgets_values[6] = 6.5;
      await window.app.loadGraphData(legacy, true, true, null, {
        deferWarnings: true,
        silentAssetErrors: true,
        skipAssetScans: true,
      });
    }, workflow);
    let queuedBody;
    await page.route("**/prompt", async (route) => {
      queuedBody = route.request().postDataJSON();
      await route.fulfill({
        body: JSON.stringify({ node_errors: {}, number: 1, prompt_id: "sampler-at2v" }),
        contentType: "application/json",
        status: 200,
      });
    });

    const at2v = await page.evaluate(async () => {
      const node = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_Sampler",
      );
      const byName = Object.fromEntries(node.widgets.map((widget) => [widget.name, widget]));
      byName.steps.value = 37;
      byName.steps.callback?.(37, window.app.canvas, node, byName.steps);
      byName.text_guidance_scale.value = 7.5;
      byName.text_guidance_scale.callback?.(
        7.5,
        window.app.canvas,
        node,
        byName.text_guidance_scale,
      );
      byName.audio_guidance_scale.value = 6.5;
      byName.audio_guidance_scale.callback?.(
        6.5,
        window.app.canvas,
        node,
        byName.audio_guidance_scale,
      );
      byName.stage_1.value = "at2v";
      byName.stage_1.callback?.("at2v", window.app.canvas, node, byName.stage_1);
      const imageIndex = node.inputs.findIndex((input) => input.name === "image");
      node.disconnectInput(imageIndex);
      const prompt = await window.app.graphToPrompt();
      const serialized = window.app.graph.serialize();
      const serializedNode = serialized.nodes.find(
        (candidate) => String(candidate.id) === String(node.id),
      );
      const promptInputs = prompt.output[String(node.id)].inputs;
      await window.app.queuePrompt(0);
      return {
        id: String(node.id),
        imageLabel: node.inputs[imageIndex].label,
        imageLink: node.inputs[imageIndex].link,
        promptInputs,
        serialized,
        values: {
          steps: byName.steps.value,
          text: byName.text_guidance_scale.value,
          audio: byName.audio_guidance_scale.value,
        },
        widgetOptions: {
          steps: byName.steps.options,
          text: byName.text_guidance_scale.options,
          audio: byName.audio_guidance_scale.options,
        },
        workflowValues: serializedNode.widgets_values,
      };
    });

    await expect.poll(() => queuedBody).toBeTruthy();
    expect(at2v.imageLabel).toBe("image (optional for at2v)");
    expect(at2v.imageLink).toBeNull();
    expect(at2v.values).toEqual({ steps: 8, text: 1, audio: 1 });
    for (const options of Object.values(at2v.widgetOptions)) {
      expect(options.disabled).toBe(true);
      expect(options.min).toBe(options.max);
    }
    expect(at2v.workflowValues.slice(4, 7)).toEqual([8, 1, 1]);
    expect(at2v.promptInputs).toMatchObject({
      stage_1: "at2v",
      steps: 8,
      text_guidance_scale: 1,
      audio_guidance_scale: 1,
    });
    expect(at2v.promptInputs).not.toHaveProperty("image");
    expect(queuedBody.prompt[at2v.id].inputs).toMatchObject(at2v.promptInputs);

    const reloaded = await page.evaluate(async ({ serialized, id }) => {
      await window.app.loadGraphData(serialized, true, true, null, {
        deferWarnings: true,
        silentAssetErrors: true,
        skipAssetScans: true,
      });
      const node = window.app.graph._nodes.find((candidate) => String(candidate.id) === id);
      const stage = node.widgets.find((widget) => widget.name === "stage_1");
      const imageInput = node.inputs.find((input) => input.name === "image");
      const prompt = await window.app.graphToPrompt();
      window.app.canvas.selectNode(node);
      stage.value = "ai2v";
      stage.callback?.("ai2v", window.app.canvas, node, stage);
      return {
        ai2vLabel: imageInput.label,
        at2vPrompt: prompt.output[id].inputs,
        workflowValues: node.serialize().widgets_values,
      };
    }, at2v);
    expect(reloaded.at2vPrompt).toMatchObject({
      stage_1: "at2v",
      steps: 8,
      text_guidance_scale: 1,
      audio_guidance_scale: 1,
    });
    expect(reloaded.at2vPrompt).not.toHaveProperty("image");
    expect(reloaded.workflowValues.slice(4, 7)).toEqual([8, 1, 1]);
    expect(reloaded.ai2vLabel).toBe("image (required for ai2v)");

    await openRightSidePanel(page);
    await expect(page.getByText("steps (fixed Avatar 1.5 distill)", { exact: true })).toBeVisible();
    await page.evaluate(async () => {
      await window.app.ui.settings.setSettingValueAsync("Comfy.VueNodes.Enabled", true);
    });
    await expect.poll(() => page.evaluate(() => window.LiteGraph.vueNodesMode)).toBe(true);
    const vueNode = page.locator(`[data-node-id="${at2v.id}"]`);
    await expect(vueNode).toContainText("fixed Avatar 1.5 distill");

    await page.unroute("**/prompt");
    let rejectedBody;
    await page.route("**/prompt", async (route) => {
      rejectedBody = route.request().postDataJSON();
      const detail = "stage_1='ai2v' requires a connected image input.";
      await route.fulfill({
        body: JSON.stringify({
          error: {
            type: "prompt_outputs_failed_validation",
            message: "Prompt outputs failed validation",
            details: detail,
          },
          node_errors: {
            [at2v.id]: {
              class_type: "LongCat_Video_SM_Sampler",
              dependent_outputs: [],
              errors: [
                {
                  type: "custom_validation_failed",
                  message: "Custom validation failed for node",
                  details: `stage_1 - ${detail}`,
                  extra_info: { input_name: "stage_1" },
                },
              ],
            },
          },
          number: 2,
        }),
        contentType: "application/json",
        status: 200,
      });
    });
    await page.evaluate(async () => {
      await window.app.queuePrompt(0);
    });
    await expect.poll(() => rejectedBody).toBeTruthy();
    expect(rejectedBody.prompt[at2v.id].inputs).toMatchObject({
      stage_1: "ai2v",
      steps: 8,
      text_guidance_scale: 1,
      audio_guidance_scale: 1,
    });
    expect(rejectedBody.prompt[at2v.id].inputs).not.toHaveProperty("image");
    await expect(page.getByTestId("error-overlay")).toBeVisible();
    await expect(page.getByTestId("error-overlay-messages")).toHaveText(
      "LongCat Avatar Sampler rejected the value for stage_1.",
    );
    const viewDetails = page.getByTestId("error-overlay-see-errors");
    await expect(viewDetails).toHaveAccessibleName("View details");
    await viewDetails.click();
    const issuesTab = page.getByTestId("panel-tab-errors");
    await expect(issuesTab).toBeVisible();
    await expect(issuesTab).toHaveText("Issues");
    await expect(page.getByText("A node rejected one or more input values.", { exact: true })).toBeVisible();
    await expect(
      page.getByRole("button", { name: "LongCat Avatar Sampler - stage_1", exact: true }),
    ).toBeVisible();
  });

  test("preserves the sampler contract through subgraph conversion and reload", async ({ page }) => {
    await loadPublicWorkflow(page);
    const converted = await page.evaluate(async () => {
      const sampler = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_Sampler",
      );
      const result = window.app.graph.convertToSubgraph(new Set([sampler]));
      const inner = result.subgraph.nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_Sampler",
      );
      const byName = Object.fromEntries(inner.widgets.map((widget) => [widget.name, widget]));
      byName.steps.value = 42;
      byName.text_guidance_scale.value = 9;
      byName.audio_guidance_scale.value = 8;
      const serialized = window.app.graph.rootGraph.serialize();
      const definition = serialized.definitions.subgraphs.find(
        ({ id }) => String(id) === String(result.subgraph.id),
      );
      const serializedInner = definition.nodes.find(
        ({ id }) => String(id) === String(inner.id),
      );
      const before = {
        hostId: String(result.node.id),
        hostInputNames: result.node.inputs.map(({ name }) => name),
        imageLabel: inner.inputs.find(({ name }) => name === "image")?.label,
        subgraphId: String(result.subgraph.id),
        values: serializedInner.widgets_values,
      };
      const legacySerialized = structuredClone(serialized);
      const legacyDefinition = legacySerialized.definitions.subgraphs.find(
        ({ id }) => String(id) === before.subgraphId,
      );
      const legacyInner = legacyDefinition.nodes.find(
        ({ type }) => type === "LongCat_Video_SM_Sampler",
      );
      legacyInner.widgets_values[4] = 45;
      legacyInner.widgets_values[5] = 9.5;
      legacyInner.widgets_values[6] = 8.5;
      await window.app.loadGraphData(legacySerialized, true, true, null, {
        deferWarnings: true,
        silentAssetErrors: true,
        skipAssetScans: true,
      });
      const roundTripped = window.app.graph.rootGraph.serialize();
      const reloadedDefinition = roundTripped.definitions.subgraphs.find(
        ({ id }) => String(id) === before.subgraphId,
      );
      const reloadedInner = reloadedDefinition.nodes.find(
        ({ type }) => type === "LongCat_Video_SM_Sampler",
      );
      return {
        ...before,
        reloadedValues: reloadedInner.widgets_values,
        reloadedHostInputs: roundTripped.nodes
          .find(({ id }) => String(id) === before.hostId)
          .inputs.map(({ name }) => name),
      };
    });

    expect(converted.imageLabel).toBe("image (required for ai2v)");
    expect(converted.hostInputNames).toContain("image");
    expect(converted.reloadedHostInputs).toEqual(converted.hostInputNames);
    expect(converted.values.slice(4, 7)).toEqual([8, 1, 1]);
    expect(converted.reloadedValues.slice(4, 7)).toEqual([8, 1, 1]);
  });

  test("current Core sampler rejects an ai2v prompt without image during queue validation", async ({
    page,
  }) => {
    await loadPublicWorkflow(page);
    const response = await page.request.post("/prompt", {
      data: {
        client_id: "sampler-validation-only",
        prompt: {
          "109": {
            class_type: "LongCat_Video_SM_Sampler",
            inputs: {
              stage_1: "ai2v",
              resolution: "480p",
              seed: 0,
              steps: 8,
              text_guidance_scale: 1,
              audio_guidance_scale: 1,
              ref_img_index: 10,
              mask_frame_range: 3,
              block_num: 1,
              mux_audio_path: "",
              offload_device: "cpu",
              debug_mode: false,
            },
          },
          "110": {
            class_type: "PreviewImage",
            inputs: { images: ["109", 0] },
          },
        },
      },
    });
    expect(response.status()).toBe(400);
    const body = await response.json();
    const samplerErrors = body.node_errors?.["109"]?.errors ?? [];
    expect(samplerErrors.map(({ details }) => details).join("\n")).toContain(
      "requires a connected image",
    );
  });

  test("native AUDIO mux links and round-trips while ambiguous sources fail queue validation", async ({
    page,
  }) => {
    await loadPublicWorkflow(page);
    let queuedBody;
    await page.route("**/prompt", async (route) => {
      queuedBody = route.request().postDataJSON();
      await route.fulfill({
        body: JSON.stringify({ node_errors: {}, number: 1, prompt_id: "native-audio-mux" }),
        contentType: "application/json",
        status: 200,
      });
    });

    const connected = await page.evaluate(async () => {
      const sampler = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_Sampler",
      );
      const source = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LoadAudio",
      );
      const muxIndex = sampler.inputs.findIndex((input) => input.name === "mux_audio");
      const imageIndex = sampler.inputs.findIndex((input) => input.name === "image");
      const stage = sampler.widgets.find((widget) => widget.name === "stage_1");
      const legacy = sampler.widgets.find((widget) => widget.name === "mux_audio_path");
      stage.value = "at2v";
      stage.callback?.("at2v", window.app.canvas, sampler, stage);
      sampler.disconnectInput(imageIndex);
      source.connect(0, sampler, muxIndex);
      const prompt = await window.app.graphToPrompt();
      const serialized = window.app.graph.serialize();
      const serializedSampler = serialized.nodes.find(
        (candidate) => String(candidate.id) === String(sampler.id),
      );
      await window.app.queuePrompt(0);
      return {
        legacyName: legacy.name,
        muxIndex,
        muxLink: sampler.inputs[muxIndex].link,
        promptInputs: prompt.output[String(sampler.id)].inputs,
        samplerId: String(sampler.id),
        serialized,
        serializedInput: serializedSampler.inputs.find(({ name }) => name === "mux_audio"),
        sourceId: String(source.id),
      };
    });

    await expect.poll(() => queuedBody).toBeTruthy();
    expect(connected.muxIndex).toBeGreaterThanOrEqual(0);
    expect(connected.muxLink).not.toBeNull();
    expect(connected.legacyName).toBe("mux_audio_path");
    expect(connected.serializedInput.link).not.toBeNull();
    expect(connected.promptInputs.mux_audio.map(String)).toEqual([connected.sourceId, "0"]);
    expect(queuedBody.prompt[connected.samplerId].inputs.mux_audio.map(String)).toEqual([
      connected.sourceId,
      "0",
    ]);
    expect(connected.promptInputs.mux_audio_path).toBe("");

    const reloaded = await page.evaluate(async ({ serialized, samplerId }) => {
      await window.app.loadGraphData(serialized, true, true, null, {
        deferWarnings: true,
        silentAssetErrors: true,
        skipAssetScans: true,
      });
      const sampler = window.app.graph._nodes.find(
        (candidate) => String(candidate.id) === samplerId,
      );
      const muxInput = sampler.inputs.find((input) => input.name === "mux_audio");
      const prompt = await window.app.graphToPrompt();
      return {
        link: muxInput.link,
        promptMux: prompt.output[samplerId].inputs.mux_audio,
        legacyValue: sampler.widgets.find((widget) => widget.name === "mux_audio_path").value,
      };
    }, connected);
    expect(reloaded.link).not.toBeNull();
    expect(reloaded.promptMux.map(String)).toEqual([connected.sourceId, "0"]);
    expect(reloaded.legacyValue).toBe("");

    await page.unroute("**/prompt");
    const response = await page.request.post("/prompt", {
      data: {
        client_id: "native-audio-validation-only",
        prompt: {
          "209": {
            class_type: "LongCat_Video_SM_Sampler",
            inputs: {
              stage_1: "at2v",
              mux_audio_path: "input/synthetic.wav",
              mux_audio: ["210", 0],
            },
          },
          "210": {
            class_type: "EmptyAudio",
            inputs: { duration: 1, sample_rate: 16000, channels: 1 },
          },
          "211": {
            class_type: "PreviewImage",
            inputs: { images: ["209", 0] },
          },
        },
      },
    });
    expect(response.status()).toBe(400);
    const body = await response.json();
    const samplerErrors = body.node_errors?.["209"]?.errors ?? [];
    expect(
      samplerErrors.map(({ details }) => details).join("\n"),
      JSON.stringify(body),
    ).toContain("either native mux_audio or legacy mux_audio_path");
  });

  test("Crop Preview submits only its explicit Core preview sink", async ({ page }) => {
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

    const previewContract = await page.evaluate(() => {
      const node = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_AudioCrop",
      );
      const previewIds = (node.outputs?.[0]?.links ?? [])
        .map((linkId) => window.app.graph.links[linkId]?.target_id)
        .map((targetId) => window.app.graph.getNodeById(targetId))
        .filter((target) => target?.comfyClass === "PreviewAudio")
        .map((target) => String(target.id));
      window.app.canvas.animateToBounds(node.boundingRect);
      return { cropNodeId: String(node.id), previewIds };
    });
    expect(previewContract.previewIds).toHaveLength(1);
    await page.waitForTimeout(500);
    await clickCropPreview(page);

    await expect.poll(() => requestBody).toBeTruthy();
    expect(requestBody).toBeTruthy();
    expect(requestBody.partial_execution_targets).toEqual(previewContract.previewIds);
    expect(requestBody.partial_execution_targets).not.toContain(previewContract.cropNodeId);
    const cropPromptInputs = requestBody.prompt[previewContract.cropNodeId].inputs;
    expect(cropPromptInputs).not.toHaveProperty("longcat_audio_crop_preview");
    expect(cropPromptInputs).not.toHaveProperty("longcat_audio_crop_execute");
    const workflowValues = await page.evaluate((cropNodeId) => {
      const serialized = window.app.graph.serialize();
      return serialized.nodes.find((node) => String(node.id) === cropNodeId).widgets_values;
    }, previewContract.cropNodeId);
    expect(workflowValues).toEqual(["0:27", "0:53"]);
  });

  test("Audio Crop replaces preview URLs and fails closed without a direct sink", async ({
    page,
  }) => {
    const warnings = [];
    let requestCount = 0;
    page.on("console", (message) => {
      if (message.type() === "warning") warnings.push(message.text());
    });
    await page.route("**/prompt", async (route) => {
      requestCount += 1;
      await route.fulfill({
        body: JSON.stringify({ node_errors: {}, number: 1, prompt_id: "unexpected" }),
        contentType: "application/json",
        status: 200,
      });
    });
    await loadPublicWorkflow(page);

    const previewState = await page.evaluate(() => {
      const graph = window.app.graph;
      const node = graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_AudioCrop",
      );
      const widget = node.widgets.find(
        (candidate) => candidate.name === "longcat_audio_crop_preview",
      );
      const audio = widget.element;
      node.onExecuted({ audio: [{ filename: "synthetic-first.flac", subfolder: "", type: "temp" }] });
      const first = audio.src;
      node.onExecuted({ audio: [{ filename: "synthetic-second.flac", subfolder: "", type: "temp" }] });
      const second = audio.src;
      const previewLinkId = (node.outputs[0].links ?? []).find((linkId) => {
        const link = graph.links[linkId];
        return graph.getNodeById(link?.target_id)?.comfyClass === "PreviewAudio";
      });
      graph.removeLink(previewLinkId);
      window.app.canvas.animateToBounds(node.boundingRect);
      return {
        first,
        second,
        widgetType: widget.type,
        workflowSerialize: widget.serialize,
        promptSerialize: widget.options.serialize,
      };
    });
    expect(previewState.first).toContain("synthetic-first.flac");
    expect(previewState.second).toContain("synthetic-second.flac");
    expect(previewState.second).not.toEqual(previewState.first);
    expect(previewState.first).not.toMatch(/^blob:/u);
    expect(previewState.widgetType).toBe("audioUI");
    expect(previewState.workflowSerialize).toBe(false);
    expect(previewState.promptSerialize).toBe(false);

    await page.waitForTimeout(500);
    await clickCropPreview(page);
    await page.waitForTimeout(300);
    expect(requestCount).toBe(0);
    expect(warnings).toContain(
      "LongCat Audio Crop preview requires a directly connected Core PreviewAudio node. No prompt was queued.",
    );
    const clearedSource = await page.evaluate(() => {
      const node = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_AudioCrop",
      );
      return node.widgets
        .find((widget) => widget.name === "longcat_audio_crop_preview")
        .element
        .getAttribute("src");
    });
    expect(clearedSource).toBeNull();
  });

  test("Audio Crop keeps panel controls and promotes its audio preview through subgraphs", async ({
    page,
  }, testInfo) => {
    await loadPublicWorkflow(page);
    const cropId = await page.evaluate(() => {
      const crop = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_AudioCrop",
      );
      window.app.canvas.selectNode(crop);
      window.app.canvas.animateToBounds(crop.boundingRect);
      return String(crop.id);
    });
    await openRightSidePanel(page);
    await expect(page.getByText("start_time", { exact: true })).toBeVisible();
    await expect(page.getByText("end_time", { exact: true })).toBeVisible();
    await expect(page.getByText("Crop Preview", { exact: true })).toHaveCount(0);

    const startInput = page
      .locator(".widget-item")
      .filter({ hasText: "start_time" })
      .locator("input")
      .first();
    const endInput = page
      .locator(".widget-item")
      .filter({ hasText: "end_time" })
      .locator("input")
      .first();
    await startInput.fill("0:28");
    await startInput.press("Enter");
    await endInput.fill("0:52");
    await endInput.press("Enter");

    const roundTrip = await page.evaluate(async (selectedCropId) => {
      const crop = window.app.graph._nodes.find(
        (candidate) => String(candidate.id) === selectedCropId,
      );
      crop.setSize([420, Math.max(crop.size[1], 240)]);
      const serialized = window.app.graph.serialize();
      const serializedCrop = serialized.nodes.find(
        (node) => String(node.id) === selectedCropId,
      );
      const before = {
        size: [...serializedCrop.size],
        values: [...serializedCrop.widgets_values],
      };
      await window.app.loadGraphData(serialized, true, true, null, {
        deferWarnings: true,
        silentAssetErrors: true,
        skipAssetScans: true,
      });
      const reloaded = window.app.graph._nodes.find(
        (candidate) => String(candidate.id) === selectedCropId,
      );
      const reserialized = window.app.graph.serialize();
      const reserializedCrop = reserialized.nodes.find(
        (node) => String(node.id) === selectedCropId,
      );
      window.app.canvas.selectNode(reloaded);
      window.app.canvas.animateToBounds(reloaded.boundingRect);
      return {
        before,
        after: {
          size: [...reserializedCrop.size],
          values: [...reserializedCrop.widgets_values],
        },
      };
    }, cropId);
    expect(roundTrip.before.values).toEqual(["0:28", "0:52"]);
    expect(roundTrip.after).toEqual(roundTrip.before);
    expect(roundTrip.after.size[0]).toBe(420);

    await page.evaluate(async () => {
      const crop = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_AudioCrop",
      );
      crop.onExecuted({
        audio: [{ filename: "synthetic-component.flac", subfolder: "", type: "temp" }],
      });
      await window.app.ui.settings.setSettingValueAsync("Comfy.VueNodes.Enabled", true);
    });
    await expect.poll(() => page.evaluate(() => window.LiteGraph.vueNodesMode)).toBe(true);
    const vueAudio = page.locator(
      `[data-node-id="${cropId}"] audio[src*="synthetic-component.flac"]`,
    );
    await expect(vueAudio).toHaveCount(1);
    await expect(vueAudio.locator("xpath=..")).toBeVisible();
    const screenshotPath = testInfo.outputPath(`${testInfo.project.name}-audio-crop-component.png`);
    await page.screenshot({ animations: "disabled", path: screenshotPath });
    await testInfo.attach(`${testInfo.project.name} Audio Crop component`, {
      contentType: "image/png",
      path: screenshotPath,
    });

    const conversion = await page.evaluate(() => {
      const graph = window.app.graph;
      const crop = graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_AudioCrop",
      );
      const previewLinkId = crop.outputs[0].links.find((linkId) => {
        const link = graph.links[linkId];
        return graph.getNodeById(link?.target_id)?.comfyClass === "PreviewAudio";
      });
      const preview = graph.getNodeById(graph.links[previewLinkId].target_id);
      const result = graph.convertToSubgraph(new Set([crop, preview]));
      const innerCrop = result.subgraph.nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_AudioCrop",
      );
      window.app.canvas.selectNode(result.node);
      return {
        hostId: String(result.node.id),
        innerCropId: String(innerCrop.id),
      };
    });

    await openRightSidePanel(page);
    await page.getByTestId("subgraph-editor-toggle").click();
    const hidden = page.getByTestId("subgraph-editor-hidden-section");
    const shownPreview = page
      .getByTestId("subgraph-editor-shown-section")
      .getByTestId("subgraph-widget-item")
      .filter({ hasText: "longcat_audio_crop_preview" });
    await expect(shownPreview).toBeVisible();
    await expect(hidden.getByText("longcat_audio_crop_execute", { exact: true })).toHaveCount(0);

    const exposure = await page.evaluate(async ({ hostId, innerCropId }) => {
      const root = window.app.graph.rootGraph;
      const serialized = root.serialize();
      const serializedHost = serialized.nodes.find((node) => String(node.id) === hostId);
      const before = structuredClone(serializedHost.properties?.previewExposures ?? []);
      await window.app.loadGraphData(serialized, true, true, null, {
        deferWarnings: true,
        silentAssetErrors: true,
        skipAssetScans: true,
      });
      const reserialized = window.app.graph.rootGraph.serialize();
      const reloadedHost = reserialized.nodes.find((node) => String(node.id) === hostId);
      return {
        before,
        after: reloadedHost.properties?.previewExposures ?? [],
        innerCropId,
      };
    }, conversion);
    expect(JSON.stringify(exposure.before)).toContain("longcat_audio_crop_preview");
    expect(JSON.stringify(exposure.before)).toContain(exposure.innerCropId);
    expect(exposure.after).toEqual(exposure.before);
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

  test("keeps the 420px model selector usable in the panel and Vue Nodes", async ({
    page,
  }, testInfo) => {
    await loadPublicWorkflow(page);
    const modelId = await page.evaluate(() => {
      const node = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_Model",
      );
      node.setSize([420, Math.max(node.size[1], 240)]);
      window.app.canvas.selectNode(node);
      window.app.canvas.animateToBounds(node.boundingRect, { duration: 1, zoom: 0.4 });
      return String(node.id);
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

    await page.evaluate(async () => {
      await window.app.ui.settings.setSettingValueAsync("Comfy.VueNodes.Enabled", true);
    });
    await expect.poll(() => page.evaluate(() => window.LiteGraph.vueNodesMode)).toBe(true);
    const vueNode = page.locator(`[data-node-id="${modelId}"]`);
    const vueSelector = vueNode.locator(".longcat-model-selector").first();
    await expect(vueSelector).toBeVisible();
    const nodeBox = await vueNode.boundingBox();
    const selectorBox = await vueSelector.boundingBox();
    expect(nodeBox).not.toBeNull();
    expect(selectorBox).not.toBeNull();
    expect(selectorBox.width).toBeLessThanOrEqual(nodeBox.width);
    await vueSelector.locator(".longcat-model-selector__display").click();
    await expect(vueSelector.getByRole("listbox")).toBeVisible();
    const dropdownBox = await vueSelector.getByRole("listbox").boundingBox();
    expect(dropdownBox).not.toBeNull();
    expect(dropdownBox.x).toBeGreaterThanOrEqual(nodeBox.x);
    expect(dropdownBox.x + dropdownBox.width).toBeLessThanOrEqual(nodeBox.x + nodeBox.width + 1);
    const screenshotPath = testInfo.outputPath(
      `${testInfo.project.name}-model-selector-vue-420px.png`,
    );
    await page.screenshot({ animations: "disabled", path: screenshotPath });
    await testInfo.attach(`${testInfo.project.name} model selector Vue 420px`, {
      contentType: "image/png",
      path: screenshotPath,
    });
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

  test("converts a LongCat node to a subgraph and exposes widget promotion", async ({ page }, testInfo) => {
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
        domSelectorCount: innerModel.widgets.filter(
          ({ name }) => name === "longcat_inference_weight_mode_selector",
        ).length,
        hostId: String(result.node.id),
        innerId: String(innerModel.id),
        sourceComboCount: innerModel.widgets.filter(
          ({ name }) => name === "inference_weight_mode",
        ).length,
        subgraphId: String(result.subgraph.id),
      };
    });
    expect(conversion.domSelectorCount).toBe(1);
    expect(conversion.sourceComboCount).toBe(1);
    expect(conversion.hostId).toBeTruthy();
    expect(conversion.innerId).toBeTruthy();
    expect(conversion.subgraphId).toBeTruthy();

    await openRightSidePanel(page);
    await page.getByRole("button", { name: /ADVANCED INPUTS/ }).click();
    const widgetLabel = page.getByText("attention_mode", { exact: true });
    await expect(widgetLabel).toBeVisible();
    const widgetItem = widgetLabel.locator("xpath=ancestor::*[contains(@class, 'widget-item')]");
    await widgetItem.getByTestId("widget-actions-menu-button").click();
    const widgetActions = page.getByRole("menu");
    await expect(widgetActions).toBeVisible();
    await attachJson(testInfo, "widget-actions", await widgetActions.getByRole("menuitem").allTextContents());
    await page.keyboard.press("Escape");
    await expect(widgetActions).toBeHidden();

    await page.evaluate(async ({ hostId, innerId }) => {
      const { canvas, graph, ui } = window.app;
      await ui.settings.setSettingValueAsync("Comfy.VueNodes.Enabled", true);
      const host = graph.rootGraph._nodes.find((node) => String(node.id) === hostId);
      const inner = host.subgraph.nodes.find((node) => String(node.id) === innerId);
      canvas.openSubgraph(host.subgraph, host);
      canvas.selectNode(inner);
      canvas.animateToBounds(inner.boundingRect);
    }, conversion);
    await expect.poll(() => page.evaluate(() => window.LiteGraph.vueNodesMode)).toBe(true);
    const innerWidget = page.locator(`[data-node-id="${conversion.innerId}"]`)
      .getByLabel("attention_mode", { exact: true });
    await innerWidget.click({ button: "right" });
    await page.getByRole("menuitem", { name: "Promote Widget: attention_mode", exact: true }).click();

    const promotion = await page.evaluate(async ({ hostId, innerId, subgraphId }) => {
      const readPromotion = (root) => {
        const host = root._nodes.find(({ id }) => String(id) === hostId);
        const { subgraph } = host;
        const promotedInput = host.inputs.find(({ name }) => name === "attention_mode");
        const slot = promotedInput?._subgraphSlot;
        return {
          rootId: root.id,
          inputs: host.inputs.map(({ name, widgetId }) => ({ name, widgetId })),
          association: {
            slotName: slot?.name,
            ownsSlot: subgraph.inputNode.slots.includes(slot),
            links: (slot?.linkIds ?? []).map((id) => {
              const link = subgraph.getLink(id);
              const { inputNode, input } = link.resolve(subgraph);
              return {
                id: link.id,
                targetNodeId: String(inputNode?.id),
                targetSlot: link.target_slot,
                widgetName: input && inputNode.getWidgetFromSlot(input)?.name,
              };
            }),
          },
        };
      };
      const root = window.app.graph.rootGraph;
      const serialized = root.serialize();
      const definition = serialized.definitions?.subgraphs?.find(
        ({ id }) => String(id) === subgraphId,
      );
      const serializedInnerModel = definition?.nodes?.find(
        ({ id }) => String(id) === innerId,
      );
      const beforeReload = readPromotion(root);
      window.app.canvas.setGraph(root);
      await window.app.loadGraphData(serialized, true, true, null, {
        deferWarnings: true,
        silentAssetErrors: true,
        skipAssetScans: true,
      });
      return {
        beforeReload,
        innerNamedValues: serializedInnerModel?.widgets_values_named,
        innerWorkflowValues: serializedInnerModel?.widgets_values,
        afterReload: readPromotion(window.app.graph.rootGraph),
        hasSubgraphDefinition: (serialized.definitions?.subgraphs?.length ?? 0) > 0,
      };
    }, conversion);
    const { beforeReload, afterReload } = promotion;
    const { frontendVersion } = testInfo.project.metadata;
    await attachJson(testInfo, "promoted-reload", {
      frontendVersion,
      hostId: conversion.hostId,
      innerId: conversion.innerId,
      beforeReload,
      afterReload,
    });
    expect(promotion.hasSubgraphDefinition).toBe(true);
    expect(beforeReload.inputs).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ name: "attention_mode" }),
      ]),
    );
    expect(beforeReload.inputs).not.toEqual(
      expect.arrayContaining([
        expect.objectContaining({ name: "longcat_inference_weight_mode_selector" }),
      ]),
    );
    expect(promotion.innerWorkflowValues).toEqual([...legacyModelValues, "official", "auto"]);
    expect(promotion.innerNamedValues ?? {}).not.toHaveProperty(
      "longcat_inference_weight_mode_selector",
    );
    expect(beforeReload.association).toEqual({
      slotName: "attention_mode",
      ownsSlot: true,
      links: [{
        id: expect.any(Number),
        targetNodeId: conversion.innerId,
        targetSlot: expect.any(Number),
        widgetName: "attention_mode",
      }],
    });
    expect(afterReload.association).toEqual(beforeReload.association);
    if (frontendVersion === "1.61.8") {
      expect(afterReload.inputs.map(({ name }) => name)).toEqual(
        beforeReload.inputs.map(({ name }) => name),
      );
      for (const { rootId, inputs } of [beforeReload, afterReload]) {
        expect(rootId).toMatch(/^[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}$/iu);
        expect(rootId).not.toBe("00000000-0000-0000-0000-000000000000");
        for (const { name, widgetId } of inputs) {
          expect(widgetId).toBe(`${rootId}:${conversion.hostId}:${name}`);
        }
      }
    } else {
      expect(afterReload.inputs).toEqual(beforeReload.inputs);
    }
  });
});
