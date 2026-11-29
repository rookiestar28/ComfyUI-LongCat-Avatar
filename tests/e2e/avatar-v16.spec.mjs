import { expect, test } from "@playwright/test";

import {
  closeSocket,
  loadWorkflowPage,
  longCatTypes,
  readWorkflow,
} from "./support/workflow-page.mjs";

const workflow16 = readWorkflow("longcat-avatar1.6.json");
const workflow15 = readWorkflow("longcat-avatar1.5.json");

const MODEL = "LongCat_Video_SM_Model";
const AUDIO = "LongCat_Video_SM_Audio";
const SAMPLER = "LongCat_Video_SM_Sampler";
const CROP = "LongCat_Video_SM_AudioCrop";

function savedValues(workflow, type) {
  return workflow.nodes.find((node) => node.type === type).widgets_values;
}

/**
 * Reads, for the Model, Audio and Sampler nodes: the serialized positional values, the live widget values by
 * name, and the inputs `graphToPrompt` builds. The positional values are the saved-workflow contract, so they
 * are read from `graph.serialize()` and never from a host-specific named copy.
 */
async function readState(page) {
  return page.evaluate(
    async ({ model, audio, sampler }) => {
      const serialized = window.app.graph.serialize();
      const prompt = await window.app.graphToPrompt();
      const state = {};
      for (const [key, comfyClass] of Object.entries({ model, audio, sampler })) {
        const node = window.app.graph._nodes.find((candidate) => candidate.comfyClass === comfyClass);
        const saved = serialized.nodes.find((candidate) => String(candidate.id) === String(node.id));
        state[key] = {
          id: String(node.id),
          live: Object.fromEntries(
            node.widgets
              .filter((widget) => !widget.name.startsWith("longcat_"))
              .map((widget) => [widget.name, widget.value]),
          ),
          prompt: prompt.output[String(node.id)].inputs,
          saved: saved.widgets_values,
        };
      }
      return state;
    },
    { model: MODEL, audio: AUDIO, sampler: SAMPLER },
  );
}

/** Sets a widget the way a user edit does: the value, then the widget's own callback and the node notification. */
async function editWidget(page, comfyClass, name, value) {
  await page.evaluate(
    ({ comfyClass: targetClass, name: widgetName, value: nextValue }) => {
      const node = window.app.graph._nodes.find((candidate) => candidate.comfyClass === targetClass);
      const widget = node.widgets.find((candidate) => candidate.name === widgetName);
      const previous = widget.value;
      widget.value = nextValue;
      widget.callback?.(nextValue, window.app.canvas, node, widget);
      node.onWidgetChanged?.(widgetName, nextValue, previous, widget);
      node.graph?.incrementVersion?.();
    },
    { comfyClass, name, value },
  );
}

/** The same selector setup as the first spec: a wide Model node, selected and centered. */
async function focusModelNode(page) {
  await page.evaluate((comfyClass) => {
    const node = window.app.graph._nodes.find((candidate) => candidate.comfyClass === comfyClass);
    node.setSize([420, Math.max(node.size[1], 240)]);
    window.app.canvas.selectNode(node);
    window.app.canvas.animateToBounds(node.boundingRect, { duration: 1, zoom: 0.35 });
  }, MODEL);
  await page.waitForTimeout(100);
}

function modelCard(page, selector, title) {
  const exactTitle = new RegExp(`^${title.replace(/\./gu, "\\.")}$`, "u");
  return selector
    .locator(".longcat-model-dropdown__item")
    .filter({ has: page.locator(".longcat-model-dropdown__title", { hasText: exactTitle }) });
}

async function capture(page, testInfo, name) {
  const screenshotPath = testInfo.outputPath(`${testInfo.project.name}-${name}.png`);
  await page.screenshot({ animations: "disabled", path: screenshotPath });
  await testInfo.attach(`${testInfo.project.name} ${name}`, {
    contentType: "image/png",
    path: screenshotPath,
  });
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

test.describe("Avatar 1.6 browser contract", () => {
  test.afterEach(async ({ page }) => {
    await closeSocket(page);
  });

  test("loads the 1.6 workflow with its values and prompt payload", async ({ page }, testInfo) => {
    const runtimeErrors = [];
    page.on("pageerror", (error) => runtimeErrors.push(error.message));
    await loadWorkflowPage(page, workflow16);

    const presentTypes = await page.evaluate(() =>
      window.app.graph._nodes.map((node) => node.comfyClass ?? node.type),
    );
    const state = await readState(page);

    expect(presentTypes).toEqual(expect.arrayContaining(longCatTypes(workflow16)));
    expect(presentTypes).toHaveLength(workflow16.nodes.length);
    // Every saved value of the three nodes the 1.6 example changes is read back unchanged.
    expect(state.model.saved).toEqual([...savedValues(workflow16, MODEL), "official", "auto"]);
    expect(state.audio.saved).toEqual(savedValues(workflow16, AUDIO));
    expect(state.sampler.saved).toEqual(savedValues(workflow16, SAMPLER));
    expect(state.model.live).toMatchObject({
      inference_weight_mode: "official_v16_int8_sharded",
      lora: "none",
    });
    expect(state.audio.live.model_version).toBe("avatar-v1.6");
    expect(state.sampler.live).toMatchObject({
      lora_mix_alpha: 1,
      lora_mix_steps: 4,
      mask_frame_range: 0,
    });
    // The prompt payload carries the values the workflow shows.
    expect(state.model.prompt.inference_weight_mode).toBe("official_v16_int8_sharded");
    expect(state.model.prompt.lora).toBe("none");
    expect(state.audio.prompt.model_version).toBe("avatar-v1.6");
    expect(state.sampler.prompt).toMatchObject({
      lora_mix_alpha: 1,
      lora_mix_steps: 4,
      mask_frame_range: 0,
    });
    expect(runtimeErrors.filter((message) => /LongCat/iu.test(message))).toEqual([]);
    await capture(page, testInfo, "v16-workflow");
  });

  test("offers all model cards and writes their modes to the workflow and the prompt", async ({
    page,
  }, testInfo) => {
    const modes = [
      ["Single Safetensors", "single_file_safetensors", "Converted DiT file", "LOCAL"],
      ["Official Sharded", "official_sharded", "Avatar 1.5 BF16 sharded DiT", "AUTO"],
      ["Official INT8", "official_int8_sharded", "Avatar 1.5 INT8 sharded DiT", "LOW VRAM"],
      ["Official 1.6", "official_v16_sharded", "Avatar 1.6 BF16 sharded DiT", "AUTO"],
      ["Official 1.6 INT8", "official_v16_int8_sharded", "Avatar 1.6 INT8 sharded DiT", "LOW VRAM"],
      ["Comfy-Org 1.6 ConvRot", "comfyorg_v16_int8_convrot_single_file", "Avatar 1.6 INT8 weight-only DiT", "LOCAL"],
    ];
    await loadWorkflowPage(page, workflow16);
    await focusModelNode(page);
    const selector = page.locator(".longcat-model-selector").first();
    const display = selector.locator(".longcat-model-selector__display");
    const label = selector.locator(".longcat-model-selector__label");
    const listbox = selector.getByRole("listbox");
    const original = [...savedValues(workflow16, MODEL), "official", "auto"];
    await expect(label).toHaveText("Official 1.6 INT8");

    await display.click();
    await expect(listbox).toBeVisible();
    await expect(listbox.locator(".longcat-model-dropdown__title")).toHaveText(modes.map(([title]) => title));
    await expect(listbox.locator(".longcat-model-dropdown__detail")).toHaveText(modes.map((mode) => mode[2]));
    await expect(listbox.locator(".longcat-model-dropdown__badge")).toHaveText(modes.map((mode) => mode[3]));
    await expect(listbox.locator(".longcat-model-dropdown__item--active .longcat-model-dropdown__title"))
      .toHaveText("Official 1.6 INT8");
    await capture(page, testInfo, "v16-model-cards");

    const geometry = await listbox.evaluate((list) => {
      const bounds = list.getBoundingClientRect();
      const scaleX = bounds.width / list.offsetWidth;
      const scaleY = bounds.height / list.offsetHeight;
      const left = bounds.left + list.clientLeft * scaleX;
      const top = bounds.top + list.clientTop * scaleY;
      const right = left + list.clientWidth * scaleX;
      const bottom = top + list.clientHeight * scaleY;
      const tolerance = 1;
      const clipped = [...list.querySelectorAll(".longcat-model-dropdown__item")].filter((card) => {
        const box = card.getBoundingClientRect();
        return box.left < Math.max(left, 0) - tolerance
          || box.top < Math.max(top, 0) - tolerance
          || box.right > Math.min(right, window.innerWidth) + tolerance
          || box.bottom > Math.min(bottom, window.innerHeight) + tolerance;
      });
      return {
        scrollTop: list.scrollTop,
        scrollHeight: list.scrollHeight,
        clientHeight: list.clientHeight,
        overflow: list.scrollHeight > list.clientHeight + tolerance,
        clipped: clipped.map((card) => card.querySelector(".longcat-model-dropdown__title").textContent),
      };
    });
    expect(geometry, `All six model cards fit before any scrolling: ${JSON.stringify(geometry)}`).toMatchObject({
      scrollTop: 0,
      overflow: false,
      clipped: [],
    });

    for (const [index, [title, value]] of modes.entries()) {
      if (index > 0) await display.click();
      const card = modelCard(page, selector, title);
      await expect(card).toHaveCount(1);
      await card.click();
      await expect(listbox).toHaveCount(0);
      await expect(label).toHaveText(title);
      const state = await readState(page);
      expect(state.model.live.inference_weight_mode).toBe(value);
      expect(state.model.saved).toEqual([value, ...original.slice(1)]);
      expect(state.model.prompt.inference_weight_mode).toBe(value);
    }
  });

  test("exposes the two LoRA mix widgets with their schema bounds and sends edits to the prompt", async ({
    page,
  }) => {
    await loadWorkflowPage(page, workflow16);

    const widgets = await page.evaluate((comfyClass) => {
      const node = window.app.graph._nodes.find((candidate) => candidate.comfyClass === comfyClass);
      const describe = (name) => {
        const widget = node.widgets.find((candidate) => candidate.name === name);
        return {
          index: node.widgets.indexOf(widget),
          max: widget.options.max,
          min: widget.options.min,
          step: widget.options.step2,
          type: widget.type,
          value: widget.value,
        };
      };
      return {
        count: node.widgets.length,
        lora_mix_alpha: describe("lora_mix_alpha"),
        lora_mix_steps: describe("lora_mix_steps"),
      };
    }, SAMPLER);
    // The two inputs are appended after the last saved one: widget positions 13 and 14 of 15.
    expect(widgets.count).toBe(15);
    expect(widgets.lora_mix_steps).toEqual({ index: 13, max: 8, min: 1, step: 1, type: "number", value: 4 });
    expect(widgets.lora_mix_alpha).toEqual({ index: 14, max: 1, min: 0, step: 0.05, type: "number", value: 1 });

    await editWidget(page, SAMPLER, "lora_mix_steps", 6);
    await editWidget(page, SAMPLER, "lora_mix_alpha", 0.5);
    const state = await readState(page);
    expect(state.sampler.live).toMatchObject({ lora_mix_alpha: 0.5, lora_mix_steps: 6 });
    expect(state.sampler.saved.slice(13)).toEqual([6, 0.5]);
    expect(state.sampler.saved.slice(0, 13)).toEqual(savedValues(workflow16, SAMPLER).slice(0, 13));
    expect(state.sampler.prompt).toMatchObject({ lora_mix_alpha: 0.5, lora_mix_steps: 6 });
  });

  test("round-trips the 1.6 workflow through serialize and load", async ({ page }, testInfo) => {
    await loadWorkflowPage(page, workflow16);
    await editWidget(page, SAMPLER, "lora_mix_steps", 6);
    await editWidget(page, SAMPLER, "lora_mix_alpha", 0.5);
    const before = await readState(page);
    expect(before.audio.saved).toEqual(savedValues(workflow16, AUDIO));

    await page.evaluate(async () => {
      const serialized = JSON.parse(JSON.stringify(window.app.graph.serialize()));
      await window.app.loadGraphData(serialized, true, true, null, {
        deferWarnings: true,
        silentAssetErrors: true,
        skipAssetScans: true,
      });
    });
    await expect(page.locator(".longcat-model-selector__display")).toHaveCount(1);
    const after = await readState(page);

    expect(after).toEqual(before);
    expect(after.audio.live.model_version).toBe("avatar-v1.6");
    expect(after.model.live.inference_weight_mode).toBe("official_v16_int8_sharded");
    expect(after.sampler.saved.slice(13)).toEqual([6, 0.5]);
    await capture(page, testInfo, "v16-round-trip");
  });

  test("reads the saved 1.5 workflow on the new schema without shifting any value", async ({
    page,
  }, testInfo) => {
    await loadWorkflowPage(page, workflow15);
    const state = await readState(page);

    // Positions 0 to 12 of the Sampler keep the saved values; the two new widgets read their defaults.
    expect(state.sampler.saved.slice(0, 13)).toEqual(savedValues(workflow15, SAMPLER));
    expect(state.sampler.saved.slice(13)).toEqual([4, 1]);
    expect(state.sampler.live.mask_frame_range).toBe(5);
    expect(state.sampler.prompt).toMatchObject({ lora_mix_alpha: 1, lora_mix_steps: 4, mask_frame_range: 5 });
    // The Audio node keeps its three saved values and reads model_version as the 1.5 default.
    expect(state.audio.saved.slice(0, 3)).toEqual(savedValues(workflow15, AUDIO));
    expect(state.audio.saved).toEqual([...savedValues(workflow15, AUDIO), "avatar-v1.5"]);
    expect(state.audio.live.model_version).toBe("avatar-v1.5");
    expect(state.audio.prompt.model_version).toBe("avatar-v1.5");
    // The Model node keeps its five saved values, including the community LoRA the 1.5 example selects.
    expect(state.model.saved).toEqual([...savedValues(workflow15, MODEL), "official", "auto"]);
    expect(state.model.live.inference_weight_mode).toBe("official_sharded");
    await capture(page, testInfo, "v15-on-new-schema");
  });

  test("selects and round-trips comfy-kitchen INT8 attention", async ({ page }, testInfo) => {
    for (const workflow of [workflow15, workflow16]) {
      await loadWorkflowPage(page, workflow);
      const saved = await readState(page);
      expect(saved.model.saved).toEqual([...savedValues(workflow, MODEL), "official", "auto"]);
      expect(saved.model.prompt.attention_mode).toBe("sageattn");
    }

    const ck = "comfy_kitchen_int8";
    const modeOptions = await page.evaluate((type) => {
      const model = window.app.graph._nodes.find((node) => node.comfyClass === type);
      const widget = model.widgets.find(({ name }) => name === "attention_mode");
      return typeof widget.options.values === "function" ? widget.options.values.call(widget) : widget.options.values;
    }, MODEL);
    expect(modeOptions).toEqual([
      "auto", "sdpa", "flash_attn_2", "flash_attn_3", "xformers", "sageattn", "sageattn_3", ck,
    ]);

    await focusModelNode(page);
    await page.waitForFunction((type) => {
      const model = window.app.graph._nodes.find((node) => node.comfyClass === type);
      return Number.isFinite(model?.widgets.find(({ name }) => name === "attention_mode")?.last_y);
    }, MODEL);
    const point = await page.evaluate((type) => {
      const model = window.app.graph._nodes.find((node) => node.comfyClass === type);
      const widget = model.widgets.find(({ name }) => name === "attention_mode");
      return window.app.canvasPosToClientPos([model.pos[0] + model.size[0] / 2, model.pos[1] + widget.last_y + 10]);
    }, MODEL);
    await page.mouse.click(point[0], point[1]);
    await page.getByText(ck, { exact: true }).click();
    const modified = await readState(page);
    const expected = [...savedValues(workflow16, MODEL), "official", "auto"];
    expected[1] = ck;
    expect(modified.model.live.attention_mode).toBe(ck);
    expect(modified.model.saved).toEqual(expected);

    let submitted;
    await page.route("**/prompt", async (route) => {
      submitted = route.request().postDataJSON();
      await route.fulfill({ json: { node_errors: {}, number: 1, prompt_id: "e2e-ck-attention" } });
    });
    await page.evaluate(() => window.app.queuePrompt(0));
    await expect.poll(() => submitted?.prompt[modified.model.id]?.inputs.attention_mode).toBe(ck);

    await page.evaluate(async () => {
      const serialized = JSON.parse(JSON.stringify(window.app.graph.serialize()));
      await window.app.loadGraphData(serialized, true, true, null, {
        deferWarnings: true,
        silentAssetErrors: true,
        skipAssetScans: true,
      });
    });
    expect((await readState(page)).model).toEqual(modified.model);
    await capture(page, testInfo, "comfy-kitchen-int8-round-trip");
  });

  test("selects and round-trips the Avatar 1.6 companion asset source", async ({ page }, testInfo) => {
    await loadWorkflowPage(page, workflow16);
    const initial = await readState(page);
    expect(initial.model.saved).toEqual([...savedValues(workflow16, MODEL), "official", "auto"]);
    expect(initial.model.prompt.companion_asset_source).toBe("official");
    const options = await page.evaluate((type) => {
      const model = window.app.graph._nodes.find((node) => node.comfyClass === type);
      const widget = model.widgets.find(({ name }) => name === "companion_asset_source");
      return typeof widget.options.values === "function" ? widget.options.values.call(widget) : widget.options.values;
    }, MODEL);
    expect(options).toEqual(["official", "comfyorg"]);
    const source = "comfyorg";
    const pickSource = async (value) => {
      await focusModelNode(page);
      await page.waitForFunction((type) => {
        const model = window.app.graph._nodes.find((node) => node.comfyClass === type);
        return Number.isFinite(model?.widgets.find(({ name }) => name === "companion_asset_source")?.last_y);
      }, MODEL);
      const point = await page.evaluate((type) => {
        const model = window.app.graph._nodes.find((node) => node.comfyClass === type);
        const widget = model.widgets.find(({ name }) => name === "companion_asset_source");
        return window.app.canvasPosToClientPos([model.pos[0] + model.size[0] / 2, model.pos[1] + widget.last_y + 10]);
      }, MODEL);
      await page.mouse.click(point[0], point[1]);
      await page.getByText(value, { exact: true }).click();
    };
    await pickSource(source);
    const modified = await readState(page);
    const expected = [...savedValues(workflow16, MODEL), "official", "auto"];
    expected[5] = source;
    expect(modified.model.live.companion_asset_source).toBe(source);
    expect(modified.model.saved).toEqual(expected);

    let submitted;
    await page.route("**/prompt", async (route) => {
      submitted = route.request().postDataJSON();
      await route.fulfill({ json: { node_errors: {}, number: 1, prompt_id: "e2e-companion-source" } });
    });
    await page.evaluate(() => window.app.queuePrompt(0));
    await expect.poll(() => submitted?.prompt[modified.model.id]?.inputs.companion_asset_source).toBe(source);

    await page.evaluate(async () => {
      const serialized = JSON.parse(JSON.stringify(window.app.graph.serialize()));
      await window.app.loadGraphData(serialized, true, true, null, {
        deferWarnings: true,
        silentAssetErrors: true,
        skipAssetScans: true,
      });
    });
    expect((await readState(page)).model).toEqual(modified.model);
    await capture(page, testInfo, "companion-asset-source-round-trip");
    await pickSource("official");
    expect((await readState(page)).model).toEqual(initial.model);
  });

  test("selects and round-trips a nested ConvRot DiT file", async ({ page }, testInfo) => {
    await loadWorkflowPage(page, workflow16);
    await focusModelNode(page);
    const selector = page.locator(".longcat-model-selector").first();
    await selector.locator(".longcat-model-selector__display").click();
    await modelCard(page, selector, "Comfy-Org 1.6 ConvRot").click();
    const mode = "comfyorg_v16_int8_convrot_single_file";
    const widgetName = "comfyorg_dit_file";

    await page.waitForFunction(({ modelType, widgetName }) => {
      const node = window.app.graph._nodes.find((item) => item.comfyClass === modelType);
      return Number.isFinite(node?.widgets.find(({ name }) => name === widgetName)?.last_y);
    }, { modelType: MODEL, widgetName });
    const { options, point } = await page.evaluate(({ modelType, widgetName }) => {
      const node = window.app.graph._nodes.find((item) => item.comfyClass === modelType);
      const companion = node.widgets.find(({ name }) => name === "companion_asset_source");
      companion.value = "comfyorg";
      companion.callback?.("comfyorg");
      const field = node.widgets.find(({ name }) => name === widgetName);
      return {
        options: typeof field.options.values === "function" ? field.options.values.call(field) : field.options.values,
        point: window.app.canvasPosToClientPos([node.pos[0] + node.size[0] / 2, node.pos[1] + field.last_y + 10]),
      };
    }, { modelType: MODEL, widgetName });
    expect(options[0]).toBe("auto");
    const relativeName = options.find((value) => value.replaceAll("\\", "/")
      === "Longcat/longcat-avatar-1.6_int8_convrot.safetensors");
    expect(relativeName).toBeDefined();
    await page.mouse.click(...point);
    await page.getByText(relativeName, { exact: true }).click();
    const modified = await readState(page);
    expect(modified.model.saved).toEqual([mode, ...savedValues(workflow16, MODEL).slice(1), "comfyorg", relativeName]);
    expect(modified.model.prompt).toMatchObject({
      inference_weight_mode: mode,
      companion_asset_source: "comfyorg",
      comfyorg_dit_file: relativeName,
    });

    let submitted;
    await page.route("**/prompt", async (route) => {
      submitted = route.request().postDataJSON();
      await route.fulfill({ json: { node_errors: {}, number: 1, prompt_id: "e2e-convrot-file" } });
    });
    await page.evaluate(() => window.app.queuePrompt(0));
    await expect.poll(() => submitted?.prompt[modified.model.id]?.inputs.comfyorg_dit_file).toBe(relativeName);
    await page.evaluate(async () => {
      const workflow = JSON.parse(JSON.stringify(window.app.graph.serialize()));
      await window.app.loadGraphData(workflow, true, true, null, {
        deferWarnings: true,
        silentAssetErrors: true,
        skipAssetScans: true,
      });
    });
    expect((await readState(page)).model).toEqual(modified.model);
    await capture(page, testInfo, "convrot-file-round-trip");
  });

  test("Crop Preview on the 1.6 workflow submits only its Core preview sink", async ({ page }) => {
    await loadWorkflowPage(page, workflow16);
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
      const sampler = window.app.graph._nodes.find(
        (candidate) => candidate.comfyClass === "LongCat_Video_SM_Sampler",
      );
      const previewIds = (node.outputs?.[0]?.links ?? [])
        .map((linkId) => window.app.graph.links[linkId]?.target_id)
        .map((targetId) => window.app.graph.getNodeById(targetId))
        .filter((target) => target?.comfyClass === "PreviewAudio")
        .map((target) => String(target.id));
      window.app.canvas.animateToBounds(node.boundingRect);
      return { cropNodeId: String(node.id), previewIds, samplerNodeId: String(sampler.id) };
    });
    expect(previewContract.previewIds).toHaveLength(1);
    await page.waitForTimeout(500);
    await clickCropPreview(page);

    await expect.poll(() => requestBody).toBeTruthy();
    expect(requestBody.partial_execution_targets).toEqual(previewContract.previewIds);
    expect(requestBody.partial_execution_targets).not.toContain(previewContract.cropNodeId);
    expect(requestBody.partial_execution_targets).not.toContain(previewContract.samplerNodeId);
    const cropPromptInputs = requestBody.prompt[previewContract.cropNodeId].inputs;
    expect(cropPromptInputs).not.toHaveProperty("longcat_audio_crop_preview");
    expect(cropPromptInputs).not.toHaveProperty("longcat_audio_crop_execute");
    const workflowValues = await page.evaluate((cropNodeId) => {
      const serialized = window.app.graph.serialize();
      return serialized.nodes.find((node) => String(node.id) === cropNodeId).widgets_values;
    }, previewContract.cropNodeId);
    expect(workflowValues).toEqual(savedValues(workflow16, CROP));
  });
});
