import { readFile, writeFile } from "node:fs/promises";
import { stripTypeScriptTypes } from "node:module";

for (const module of ["app", "chart", "clinical", "clinical-chat", "analysis-settings", "demo-agent", "provider", "provider-worker"]) {
  const input = new URL(`./${module}.ts`, import.meta.url);
  const output = new URL(`../src/eeg_agent/web_assets/${module}.js`, import.meta.url);
  const source = await readFile(input, "utf8");
  await writeFile(output, stripTypeScriptTypes(source), "utf8");
}
console.log("Built the Agent4EEG web interface.");
