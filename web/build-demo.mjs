import { execFileSync } from "node:child_process";
import { copyFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

const root = new URL("../", import.meta.url);
const assets = new URL("src/eeg_agent/web_assets/", root);
const output = new URL("dist/demo/", root);
await mkdir(new URL("assets/", output), { recursive: true });
for (const file of ["app.css", "app.js", "chart.js", "demo-agent.js", "provider.js"]) {
  await copyFile(new URL(file, assets), new URL(`assets/${file}`, output));
}

const html = await readFile(new URL("index.html", assets), "utf8");
await writeFile(new URL("index.html", output), html
  .replace('<html lang="zh-CN">', '<html lang="zh-CN" data-edition="demo">')
  .replaceAll('"/assets/', '"./assets/')
  .replace("<head>", "<head>\n  <meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'self'; connect-src 'self' https:; object-src 'none'; base-uri 'none'; form-action 'none'\">\n  <meta name=\"referrer\" content=\"no-referrer\">"), "utf8");

execFileSync("python", ["-m", "web.export_examples", "--output", fileURLToPath(new URL("examples/", output))], {
  cwd: fileURLToPath(root), stdio: "inherit",
});
console.log("Built the static workbench in dist/demo.");
