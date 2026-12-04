import { Chart, displayNumber } from "./chart.js";
import type { Visualization } from "./chart.js";
import { completionEndpoint, providerError, requestCompletion, requestModels } from "./provider.js";
import { runDemoAgent } from "./demo-agent.js";
import type { Example, RunEvent } from "./demo-agent.js";

type Mode = "spectrum" | "erp" | "agent";
type Preset = "deepseek" | "qianfan" | "qianfan-token-plan";
type Provider = Preset | "custom";
type ProviderConfig = { url: string; model: string };
type ModelRequest = { id: string; payload: object };
type Run = {
  id: string;
  mode: Mode;
  provider: Provider | null;
  demo?: boolean;
  recording: string;
  state: string;
  error: { message: string } | null;
  recording_info: { sfreq: number | null; duration: number | null; channels: string[] | null };
  events: RunEvent[];
  request?: ModelRequest;
};
type ShowCase = { run: Run; result: Visualization };

const pick = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;
const field = (id: string) => pick<HTMLInputElement>(id);
const form = pick<HTMLFormElement>("analysis-form");
const settings = pick<HTMLDialogElement>("settings");
const providerSelect = pick<HTMLSelectElement>("provider");
const runButton = pick<HTMLButtonElement>("run");
const demoButton = pick<HTMLButtonElement>("demo");
const canvas = pick<HTMLCanvasElement>("chart");
const chart = new Chart(canvas, pick("chart-legend"), pick<HTMLOutputElement>("chart-readout"));
const publicDemo = document.documentElement.dataset.edition === "demo";
const saved = new Map<string, string>();
const keys = new Map<string, string>();
const examples = new Map<Example, ShowCase>();
const providerNames: Record<Provider, string> = {
  custom: "自定义模型",
  deepseek: "DeepSeek", qianfan: "百度千帆", "qianfan-token-plan": "百度千帆 Token Plan",
};
const toolNames: Record<string, string> = {
  import_recording: "读取记录", inspect_recording: "检查元数据", select: "选择通道",
  crop: "裁剪", notch: "工频陷波", bandpass: "带通滤波", rereference: "重参考",
  resample: "重采样", welch: "Welch 功率谱", bandpower: "计算频段功率",
  stft: "短时傅里叶变换", epoch: "事件分段", erp: "计算 ERP", plot: "保存图表",
  example_spectrum: "读取频谱和频段功率", example_erp: "读取 ERP 结果",
  example_agent: "读取断点恢复回放", read_example: "示例请求校验",
};
const states: Record<string, string> = {
  pending: "等待执行", running: "分析中", success: "已完成", failed: "执行失败",
  clarification: "需澄清", interrupted: "已中断", idle: "就绪",
};

let providers: Record<Preset, ProviderConfig> | undefined;
let selectedProvider: Provider = "custom";
let source: File | "demo" = "demo";
let currentRun: Run | null = null;
let result: Visualization | null = null;
let graph: "line" | "power" = "line";
let busy = false;
let settingsRevision = 0;

function stored(name: string) {
  try { return sessionStorage.getItem(`agent4eeg:${name}`) ?? saved.get(name) ?? ""; }
  catch { return saved.get(name) ?? ""; }
}

function store(name: string, value: string) {
  if (value) saved.set(name, value);
  else saved.delete(name);
  try {
    if (value) sessionStorage.setItem(`agent4eeg:${name}`, value);
    else sessionStorage.removeItem(`agent4eeg:${name}`);
  } catch { /* The current page can use memory when storage is disabled. */ }
}

const endpointFor = (provider: Provider) => provider === "custom" ? stored("endpoint:custom") : providers?.[provider]?.url || "";
const keySlot = (provider: Provider, endpoint: string) => `${provider}:${endpoint}`;
const keyFor = (provider: Provider, endpoint = endpointFor(provider)) => keys.get(keySlot(provider, endpoint)) || "";
const modelFor = (provider: Provider) => stored(`model:${provider}`) || (provider === "custom" ? "" : providers?.[provider]?.model || "");
const mode = () => form.querySelector<HTMLInputElement>("input[name='mode']:checked")!.value as Mode;
const filename = (file: File | "demo") => file === "demo" ? "alpha256.bdf" : file.name;
const filePath = (run: Run, file: Visualization["files"][number]) =>
  publicDemo ? `./examples/${run.mode}/${encodeURIComponent(file.url || file.name)}`
    : `/api/runs/${run.id}/files/${file.artifact}/${encodeURIComponent(file.name)}`;

function showError(message = "") {
  const box = pick("form-error");
  box.textContent = message;
  box.hidden = !message;
}

function chooseSource(file: File | "demo") {
  if (file !== "demo" && !/\.(bdf|edf)$/i.test(file.name)) {
    showError("请选择 BDF 或 EDF 文件。");
    field("recording").value = "";
    return;
  }
  source = file;
  if (file === "demo") field("recording").value = "";
  pick("recording-label").textContent = filename(file);
  pick("recording-hint").textContent = file === "demo"
    ? "合成示例 · BDF"
    : `${displayNumber(file.size / (1024 * 1024))} MiB · 点击可更换`;
  showError();
}

function updateForm() {
  const current = mode();
  for (const value of ["spectrum", "erp", "agent"]) {
    const section = pick(`${value}-fields`);
    section.hidden = current !== value || (publicDemo && value !== "agent");
    for (const input of section.querySelectorAll<HTMLInputElement>("input, select, textarea")) {
      input.disabled = section.hidden;
    }
  }
  pick("baseline-fields").hidden = !field("baseline").checked;
  const model = modelFor(selectedProvider);
  const configured = model && endpointFor(selectedProvider) &&
    (selectedProvider === "custom" || keyFor(selectedProvider));
  pick("agent-provider").textContent = configured
    ? `${providerNames[selectedProvider]} · ${model}`
    : "请选择模型并配置连接。";
  pick("connection-label").textContent = configured ? model : "未配置模型";
  pick("connection-label").title = configured ? model : "";
  updateRunButton();
}

function showKeyField(provider: Provider, endpoint: string) {
  field("api-key").value = "";
  field("api-key").placeholder = keyFor(provider, endpoint) ? "已保存，输入可替换" : "服务需要鉴权时填写";
}

function showSettingsFor(provider: Provider) {
  clearModelDiscovery();
  field("model").value = modelFor(provider);
  pick("custom-address").hidden = provider !== "custom";
  field("endpoint").value = endpointFor(provider);
  showKeyField(provider, endpointFor(provider));
  pick("settings-error").hidden = true;
}

function openSettings() {
  providerSelect.value = selectedProvider;
  showSettingsFor(selectedProvider);
  settings.showModal();
}

function clearModelDiscovery() {
  settingsRevision++;
  pick("model-choices-wrap").hidden = true;
  pick("model-choices").replaceChildren();
  pick("settings-hint").textContent = "";
  pick<HTMLButtonElement>("fetch-models").disabled = false;
}

function draftConnection() {
  const provider = providerSelect.value as Provider;
  const endpoint = provider === "custom" ? completionEndpoint(field("endpoint").value).href : endpointFor(provider);
  if (!endpoint) throw new Error("模型服务预设不可用，请填写自定义 API 地址。");
  if (publicDemo && location.protocol === "https:" && new URL(endpoint).protocol !== "https:") throw new Error("在线版请使用 HTTPS 模型接口。");
  const model = field("model").value.trim();
  const input = field("api-key").value.trim();
  const key = input || keyFor(provider, endpoint);
  if (key && new URL(endpoint).protocol !== "https:") throw new Error("本机 HTTP 连接使用无密钥模式。");
  if (key && (endpoint.includes(key) || model.includes(key))) throw new Error("API Key 请只填在 Key 输入框。");
  return { provider, endpoint, input, key, model };
}

function agentOptions() {
  const provider = selectedProvider;
  const endpoint = endpointFor(provider);
  const key = keyFor(provider);
  const model = modelFor(provider);
  if (!endpoint || !model) throw new Error("请先在模型设置中填写 API 地址和模型 ID。");
  if (!key && provider !== "custom") throw new Error("请先在模型设置中添加 API Key。");
  const instruction = pick<HTMLTextAreaElement>("instruction").value.trim();
  if (!instruction) throw new Error("请输入分析指令。");
  if (key && (instruction.includes(key) || model.includes(key))) throw new Error("分析指令或模型 ID 中包含当前 API Key，请移除后重试。");
  return { provider, endpoint, key, model, instruction };
}

function optionsFor(current: Mode, demo: boolean) {
  const options = { mode: current, demo };
  const interval = (start: string, end: string) => {
    const from = field(start).valueAsNumber;
    const to = field(end).valueAsNumber;
    if (!Number.isFinite(from) || !Number.isFinite(to) || from >= to) throw new Error("请填写有效的起止区间。");
    return [from, to];
  };
  if (current === "spectrum") {
    const notch = pick<HTMLSelectElement>("notch").value;
    return {
      ...options, band: interval("band-start", "band-end"), notch: notch ? Number(notch) : null,
      channels: field("channels").value.trim().split(/[\s,，、]+/).filter(Boolean),
    };
  }
  if (current === "erp") {
    const first = field("condition-1").value.trim() || (demo ? "synthetic marker" : "");
    const second = field("condition-2").value.trim();
    if (!first) throw new Error("请输入事件标签。");
    return {
      ...options, conditions: [first, second].filter(Boolean), window: interval("epoch-start", "epoch-end"),
      baseline: field("baseline").checked ? interval("baseline-start", "baseline-end") : null,
      channel: field("erp-channel").value.trim() || null,
    };
  }
  const { provider, model, instruction } = agentOptions();
  return { ...options, provider, model, instruction };
}

async function json<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, { ...options, credentials: "same-origin" });
  if (!response.ok) {
    const details = await response.json().catch(() => null) as { error?: string } | null;
    throw new Error(details?.error || `本地工作台返回 HTTP ${response.status}。`);
  }
  return (response.status === 204 ? null : await response.json()) as T;
}

function customRequest<T extends object>(endpoint: string, key: string, payload?: object) {
  const address = new URL("/assets/provider-worker.js", location.href);
  address.searchParams.set("model-origin", completionEndpoint(endpoint).origin);
  return new Promise<T | { error: string }>((resolve) => {
    let worker: Worker;
    try { worker = new Worker(address, { type: "module" }); }
    catch { resolve({ error: "connection" }); return; }
    const finish = (reply: T | { error: string }) => {
      clearTimeout(timeout);
      worker.terminate();
      resolve(reply);
    };
    const timeout = setTimeout(() => finish({ error: "connection" }), 45_000);
    worker.onmessage = (event) => finish(event.data);
    worker.onerror = (event) => {
      event.preventDefault();
      finish({ error: "connection" });
    };
    worker.postMessage({ endpoint, key, payload });
  });
}

async function completeInBrowser(run: Run, request: ModelRequest) {
  const path = `/api/runs/${run.id}/model/${request.id}`;
  const provider = run.provider;
  const key = provider ? keyFor(provider) : "";
  const endpoint = provider ? endpointFor(provider) : "";
  let reply: object = { error: "missing_connection" };
  if (endpoint && provider === "custom") reply = await customRequest(endpoint, key, request.payload);
  else if (endpoint) reply = key ? await requestCompletion(endpoint, key, request.payload) : { error: "missing_key" };
  await json(path, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(reply),
  });
}

function setBusy(value: boolean) {
  busy = value;
  runButton.disabled = value;
  demoButton.disabled = value;
  pick<HTMLButtonElement>("settings-open").disabled = value;
  pick<HTMLButtonElement>("agent-settings").disabled = value;
  pick<HTMLButtonElement>("replay").disabled = value;
  pick<HTMLButtonElement>("resume").disabled = value;
  updateRunButton();
}

function updateRunButton() {
  const sample = publicDemo && mode() !== "agent";
  runButton.textContent = busy ? (sample ? "载入中…" : "分析中…") : sample ? "查看示例" : "开始分析";
}

function renderState(state: string) {
  const badge = pick("run-state");
  badge.textContent = states[state] || state;
  badge.dataset.state = state;
}

function emptyText(message: string, tag: "li" | "p") {
  const node = document.createElement(tag);
  node.className = "empty-events";
  node.textContent = message;
  return node;
}

function renderRun(run: Run) {
  const meta = run.recording_info;
  pick("record-name").textContent = run.recording;
  pick("record-kind").textContent = publicDemo && run.mode === "agent" ? "合成记录 · 恢复回放"
    : publicDemo || run.demo ? "合成记录" : "本地记录";
  pick("sample-rate").textContent = meta.sfreq === null ? "–" : displayNumber(meta.sfreq);
  pick("channel-count").textContent = meta.channels ? String(meta.channels.length) : "–";
  pick("duration").textContent = meta.duration === null ? "–" : displayNumber(meta.duration, 1);
  renderState(run.state);
  renderEvents(run.events);
  const report = pick<HTMLAnchorElement>("report");
  report.href = publicDemo ? `./examples/${run.mode}/report.md` : `/api/runs/${run.id}/report`;
  if (publicDemo) report.download = "report.md";
  report.hidden = ["pending", "running", "interrupted"].includes(run.state);
  pick("resume").hidden = publicDemo || run.state !== "interrupted";
}

function renderEvents(events: RunEvent[]) {
  const steps = events.filter((event, index) => event.event !== "attempt" || index === events.length - 1);
  const nodes = steps.map((event) => {
    const item = document.createElement("li");
    const dot = document.createElement("span");
    const problem = event.event === "error" || event.event === "fault";
    dot.className = problem ? "event-dot error-dot" : "event-dot";
    dot.textContent = problem ? "!" : event.event === "commit" ? "✓" : "·";
    const label = document.createElement("span");
    const labelByEvent: Record<string, string> = { fault: "注入一次中断", resume: "从检查点恢复", model_request: "模型请求", reuse: "复用已验证产物" };
    label.textContent = labelByEvent[event.event] || (event.tool ? toolNames[event.tool] || event.tool : event.event);
    if (event.error?.message) label.title = event.error.message;
    const time = document.createElement("span");
    time.className = "event-time";
    time.textContent = event.elapsed_ms === undefined ? "" : `${displayNumber(event.elapsed_ms, 1)} ms`;
    item.append(dot, label, time);
    return item;
  });
  const list = pick("events");
  const atBottom = list.scrollTop + list.clientHeight >= list.scrollHeight - 6;
  list.replaceChildren(...(nodes.length ? nodes : [emptyText("等待执行器启动。", "li")]));
  if (atBottom) list.scrollTop = list.scrollHeight;
}

function renderTable(data: Visualization | null) {
  const container = pick("result-table");
  let headers: string[] = [];
  let rows: string[][] = [];
  if (data?.power.length) {
    headers = ["通道", "频段（Hz）", "功率", "单位"];
    rows = data.power.map((row) => [row.channel, row.band.join("–"), displayNumber(row.power, 5), row.unit === "fraction" ? "比例" : row.unit]);
  } else if (data?.line?.kind === "erp") {
    const { labels, trial_counts } = data.line;
    headers = ["事件条件", "保留试次"];
    rows = (trial_counts || []).map((count, index) => [labels[index], String(count)]);
  }
  if (!rows.length) {
    container.replaceChildren(emptyText(data ? "本次分析的执行详情见方法报告。" : "等待分析结果。", "p"));
    return;
  }
  const table = document.createElement("table");
  const heading = table.createTHead().insertRow();
  for (const name of headers) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = name;
    heading.append(cell);
  }
  const body = table.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    for (const value of row) tr.insertCell().textContent = value;
  }
  container.replaceChildren(table);
}

function renderChart() {
  const data = result;
  const line = data?.line;
  if (graph === "line" && !line && data?.power.length) graph = "power";
  const title = graph === "power" ? "频段功率" : line?.kind === "erp" ? "ERP 波形" : "Welch 功率谱";
  const power = graph === "power" && Boolean(data?.power.length);
  const figure = data?.files.find((file) => file.name.endsWith(".png"));
  const canPlot = power || Boolean(line);
  const image = pick<HTMLImageElement>("figure-preview");
  image.hidden = canPlot || !figure || !currentRun;
  if (!image.hidden && figure && currentRun) image.src = filePath(currentRun, figure);
  else image.removeAttribute("src");
  pick("chart-title").textContent = !canPlot && figure ? "分析图表" : title;
  const note = power && data ? (data.power.length > 16 ? " · 显示前 16 个通道" : "")
    : line?.kind === "erp" ? ` · ${line.channel} · 事件锁定平均`
    : line?.kind === "spectrum" ? ` · Welch · ${line.labels.length}/${line.channel_count} 个通道`
    : "";
  pick("chart-caption").textContent = currentRun ? `${currentRun.recording}${note}` : "运行分析后显示当前记录的结果。";
  const band = data?.power[0]?.band;
  pick("band-highlight").hidden = !(band && line?.kind === "spectrum" && !power);
  if (band) pick("band-highlight").textContent = `${band.join("–")} Hz 功率区间`;
  pick("chart-tabs").hidden = !(line && data?.power.length);
  pick("show-line").textContent = line?.kind === "erp" ? "ERP" : "频谱";
  pick("show-line").setAttribute("aria-pressed", String(graph === "line"));
  pick("show-power").setAttribute("aria-pressed", String(graph === "power"));
  canvas.hidden = !canPlot;
  canvas.setAttribute("aria-label", `${title}图表`);
  pick("chart-empty").hidden = canPlot || !image.hidden;
  chart.show(data, graph);

  const items = data?.files.map((file) => {
    const link = document.createElement("a");
    link.className = "button secondary";
    link.textContent = file.name;
    link.href = filePath(currentRun!, file);
    link.download = file.name;
    return link;
  }) || [];
  const downloads = pick("downloads");
  downloads.replaceChildren(...items);
  downloads.hidden = !items.length;
}

async function watch(id: string) {
  for (;;) {
    const run = await json<Run>(`/api/runs/${id}`);
    currentRun = run;
    renderRun(run);
    if (run.request) await completeInBrowser(run, run.request);
    if (run.state === "success") {
      result = await json<Visualization>(`/api/runs/${id}/visualization`);
      graph = "line";
      renderChart();
      renderTable(result);
      return;
    }
    if (run.state !== "pending" && run.state !== "running") {
      showError(run.error?.message || states[run.state]);
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
}

async function loadExample(current: Example) {
  const previous = examples.get(current);
  if (previous) return previous;
  const sample = await json<ShowCase>(`./examples/${current}/data.json`);
  examples.set(current, sample);
  return sample;
}

function presentSample(sample: ShowCase) {
  currentRun = sample.run;
  result = sample.result;
  graph = "line";
  renderRun(sample.run);
  renderChart();
  renderTable(result);
}

async function showExample(example: Example) {
  if (busy) return;
  showError();
  pick("model-result").hidden = true;
  setBusy(true);
  try { presentSample(await loadExample(example)); }
  catch { showError("无法载入示例，请刷新后重试。"); }
  finally { setBusy(false); }
}

async function runExampleAnalysis() {
  const { instruction, ...connection } = agentOptions();
  setBusy(true);
  renderState("running");
  pick("model-result").hidden = true;
  const events: RunEvent[] = [];
  const answer = await runDemoAgent(connection, instruction, loadExample, (event) => {
    events.push(event);
    renderEvents(events);
  });
  presentSample(await loadExample(answer.examples.at(-1)!));
  renderEvents(events);
  pick("model-output").textContent = answer.content;
  const choices = pick("model-sources");
  choices.replaceChildren(...answer.examples.map((example) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "button secondary";
    button.textContent = ({ spectrum: "功率谱与频段功率", erp: "ERP 波形", agent: "断点恢复回放" })[example];
    button.addEventListener("click", async () => {
      if (busy) return;
      presentSample(await loadExample(example));
      renderEvents(events);
    });
    return button;
  }));
  pick("model-result").hidden = false;
}

async function startAnalysis(current = mode()) {
  if (busy) return;
  if (publicDemo && current !== "agent") { await showExample(current); return; }
  const file = source;
  showError();
  try {
    if (publicDemo) {
      await runExampleAnalysis();
      return;
    }
    const options = optionsFor(current, file === "demo");
    setBusy(true);
    renderState("pending");
    result = null;
    currentRun = null;
    renderChart();
    renderTable(null);
    pick("report").hidden = true;
    pick("resume").hidden = true;
    pick("record-name").textContent = filename(file);
    pick("record-kind").textContent = file === "demo" ? "合成记录" : "本地记录";
    for (const id of ["sample-rate", "channel-count", "duration"]) pick(id).textContent = "–";
    renderEvents([]);
    const data = new FormData();
    data.set("options", JSON.stringify(options));
    if (file !== "demo") data.set("recording", file);
    const response = await json<{ id: string }>("/api/runs", { method: "POST", body: data });
    store("last-run", response.id);
    await watch(response.id);
  } catch (error) {
    const message = error instanceof Error ? error.message : "无法开始分析。";
    showError(message);
    if (busy) renderState("failed");
  } finally { setBusy(false); }
}

form.addEventListener("submit", (event) => { event.preventDefault(); void startAnalysis(); });
form.addEventListener("change", updateForm);
field("recording").addEventListener("change", () => {
  const file = field("recording").files?.[0];
  if (file) chooseSource(file);
});
const upload = pick("file-target");
upload.addEventListener("dragover", (event) => { event.preventDefault(); upload.classList.add("dragging"); });
upload.addEventListener("dragleave", () => upload.classList.remove("dragging"));
upload.addEventListener("drop", (event) => {
  event.preventDefault();
  upload.classList.remove("dragging");
  const file = event.dataTransfer?.files[0];
  if (file) chooseSource(file);
});
demoButton.addEventListener("click", () => { chooseSource("demo"); if (mode() !== "agent") void startAnalysis(); });
pick("replay").addEventListener("click", () => void showExample("agent"));
pick("resume").addEventListener("click", async () => {
  if (busy || !currentRun || currentRun.state !== "interrupted") return;
  if (currentRun.provider && (!endpointFor(currentRun.provider) ||
      (currentRun.provider !== "custom" && !keyFor(currentRun.provider)))) {
    selectedProvider = currentRun.provider;
    openSettings();
    return;
  }
  const id = currentRun.id;
  setBusy(true);
  showError();
  try {
    await json(`/api/runs/${id}/resume`, { method: "POST" });
    await watch(id);
  } catch (error) { showError(error instanceof Error ? error.message : "无法恢复分析。"); }
  finally { setBusy(false); }
});
pick("show-line").addEventListener("click", () => { graph = "line"; renderChart(); });
pick("show-power").addEventListener("click", () => { graph = "power"; renderChart(); });
pick("settings-open").addEventListener("click", openSettings);
pick("agent-settings").addEventListener("click", openSettings);
pick("settings-close").addEventListener("click", () => settings.close());
settings.addEventListener("close", () => { field("api-key").value = ""; clearModelDiscovery(); });
providerSelect.addEventListener("change", () => showSettingsFor(providerSelect.value as Provider));
field("endpoint").addEventListener("change", () => {
  clearModelDiscovery();
  try { showKeyField("custom", completionEndpoint(field("endpoint").value).href); }
  catch { showKeyField("custom", ""); }
});
pick("forget-key").addEventListener("click", () => {
  const provider = providerSelect.value as Provider;
  try {
    const endpoint = provider === "custom" ? completionEndpoint(field("endpoint").value).href : endpointFor(provider);
    keys.delete(keySlot(provider, endpoint));
    showKeyField(provider, endpoint);
    updateForm();
  } catch { showKeyField(provider, ""); }
});
field("api-key").addEventListener("input", clearModelDiscovery);
pick<HTMLSelectElement>("model-choices").addEventListener("change", (event) => {
  const model = (event.target as HTMLSelectElement).value;
  if (model) field("model").value = model;
});
pick("fetch-models").addEventListener("click", async () => {
  const status = pick("settings-hint");
  pick("settings-error").hidden = true;
  clearModelDiscovery();
  const revision = settingsRevision;
  try {
    const { provider, endpoint, key } = draftConnection();
    const button = pick<HTMLButtonElement>("fetch-models");
    button.disabled = true;
    status.textContent = "正在读取模型列表…";
    const reply = !publicDemo && provider === "custom"
      ? await customRequest<Awaited<ReturnType<typeof requestModels>>>(endpoint, key)
      : await requestModels(endpoint, key);
    if (revision !== settingsRevision) return;
    const models = "models" in reply ? reply.models || [] : [];
    if (!models.length) {
      status.textContent = "error" in reply && reply.error
        ? `${providerError(reply)} 你也可以手动填写模型 ID。`
        : "没有找到可选模型。你可以手动填写模型 ID。";
      return;
    }
    const select = pick<HTMLSelectElement>("model-choices");
    select.add(new Option("选择模型", ""));
    for (const model of models) select.add(new Option(model, model));
    if (models.includes(field("model").value)) select.value = field("model").value;
    pick("model-choices-wrap").hidden = false;
    status.textContent = `读取到 ${models.length} 个模型。`;
  } catch (error) {
    status.textContent = error instanceof Error ? error.message : "无法读取模型列表。";
  } finally {
    if (revision === settingsRevision) pick<HTMLButtonElement>("fetch-models").disabled = false;
  }
});
pick("settings-form").addEventListener("submit", (event) => {
  event.preventDefault();
  try {
    const { provider, endpoint, model, input } = draftConnection();
    if (provider === "custom" && !model) throw new Error("请输入模型服务商提供的模型 ID。");
    selectedProvider = provider;
    store("provider", provider);
    store(`model:${provider}`, model);
    if (provider === "custom") store("endpoint:custom", endpoint);
    if (input) keys.set(keySlot(provider, endpoint), input);
    settings.close();
    updateForm();
    showError();
  } catch (error) {
    const message = pick("settings-error");
    message.textContent = error instanceof Error ? error.message : "无法保存模型配置。";
    message.hidden = false;
  }
});

for (const button of document.querySelectorAll<HTMLButtonElement>("[data-task-mode]")) {
  button.addEventListener("click", () => {
    if (busy) return;
    const modes = form.querySelectorAll<HTMLInputElement>("input[name='mode']");
    const target = Array.from(modes).find((input) => input.value === button.dataset.taskMode);
    if (!target) return;
    target.checked = true;
    if (button.dataset.prompt) pick<HTMLTextAreaElement>("instruction").value = button.dataset.prompt;
    updateForm();
    if (publicDemo && target.value !== "agent") { void showExample(target.value as Example); return; }
    pick("setup-title").scrollIntoView({ block: "start" });
    target.focus({ preventScroll: true });
  });
}

async function initialize() {
  const preferred = stored("provider") as Provider;
  if (Object.hasOwn(providerNames, preferred)) selectedProvider = preferred;
  try {
    for (const key of Object.keys(sessionStorage)) {
      if (key.startsWith("agent4eeg:key:")) sessionStorage.removeItem(key);
    }
  } catch { /* Storage can be disabled by the browser. */ }
  if (publicDemo) {
    for (const id of ["file-target", "demo", "local-task-copy"]) pick(id).hidden = true;
    for (const id of ["project-link", "public-case", "replay", "online-note"]) pick(id).hidden = false;
    for (const node of document.querySelectorAll<HTMLElement>("[data-local-only]")) node.hidden = true;
    for (const node of document.querySelectorAll<HTMLElement>("[data-online-only]")) node.hidden = false;
    pick("page-intro").textContent = "浏览合成记录的分析结果，或连接模型解读示例。";
    pick("workspace-status").textContent = "在线工作区";
    pick("workspace-detail").textContent = "合成数据";
    pick<HTMLTextAreaElement>("instruction").placeholder = "例如：比较 Cz 和 Oz 的 8–13 Hz 功率。";
    try { providers = await json<Record<Preset, ProviderConfig>>("./examples/providers.json"); }
    catch { providerSelect.querySelectorAll("option:not([value=custom])").forEach((option) => option.remove()); selectedProvider = "custom"; }
    updateForm();
    await showExample("spectrum");
    return;
  }
  chooseSource("demo");
  updateForm();
  try { providers = await json<Record<Preset, ProviderConfig>>("/api/providers"); }
  catch { showError("无法加载模型服务商，请刷新页面后重试。"); }
  updateForm();
  const prior = stored("last-run");
  if (prior && /^[a-f0-9-]{36}$/.test(prior)) {
    setBusy(true);
    try { await watch(prior); return; }
    catch { store("last-run", ""); }
    finally { setBusy(false); }
  }
  await startAnalysis("spectrum");
}

void initialize();
