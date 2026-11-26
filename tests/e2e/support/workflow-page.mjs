import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { expect } from "@playwright/test";

const supportDirectory = path.dirname(fileURLToPath(import.meta.url));
const exampleDirectory = path.resolve(supportDirectory, "..", "..", "..", "example_workflows");

/** Reads one public example workflow by file name. */
export function readWorkflow(fileName) {
  return JSON.parse(readFileSync(path.join(exampleDirectory, fileName), "utf8"));
}

/** The sorted LongCat node types a workflow uses, so a page load can wait for all of them. */
export function longCatTypes(workflow) {
  return Object.freeze(
    workflow.nodes
      .map(({ type }) => type)
      .filter((type) => type.startsWith("LongCat_Video_"))
      .sort(),
  );
}

/**
 * Opens the Core page, switches to the legacy canvas, loads `workflow`, and waits until every LongCat node of it
 * is on the graph and the model selector is built. The steps match the first spec's page load.
 */
export async function loadWorkflowPage(page, workflow) {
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
    longCatTypes(workflow),
  );
  const closeTemplateDialog = page.getByRole("button", { name: "Close dialog" });
  if (await closeTemplateDialog.isVisible()) {
    await closeTemplateDialog.click();
  }
  await expect(page.locator(".longcat-model-selector__display")).toHaveCount(1);
}

/** Closes the page's websocket the way the first spec does, so no reconnect races the page teardown. */
export async function closeSocket(page) {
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
}
