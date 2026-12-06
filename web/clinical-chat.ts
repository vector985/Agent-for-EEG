import { displayResult, renderTrace, resetResult } from "./clinical.js";
import type { Output, Step } from "./clinical.js";
import { fillAnalysisSettings, readAnalysisSettings } from "./analysis-settings.js";

type Source = string;
type Workspace = {id: Source; name:string; path:string|null};
type Skill = {id:string; name:string; input:string; time:string; space:string; mode:"answer"|"read"|"compute"};
type Pane = "chart" | "qc" | "report" | "trace";
type Recording = { id: string; subject_id: string|null; session_id: string|null; condition: string|null; group: string|null; format?: string; acq_date?: string|null };
type Protocol = { mode: string; baseline_window?: number[]|null; analysis_window: number[]; event_labels: string[]; alignment: string;
  window_seconds: number; step_seconds: number; min_valid_trials: number; recording_window_s?:number[]|null };
type Configuration = {
  features: string[]; protocol: Protocol; qc: { artifact_peak_to_peak_uv: number|null; eog_peak_to_peak_uv: number|null; reference: string; artifact_scope?:string };
  statistics?: { levels: string[]; band?: string; extra_bands?: string[]; channels: string[] };
  psd: { channels: string[]; bands: string[] }; erp: { channels: string[]; bands: string[] };
  timefreq: { channels: string[]; bands: string[] }; connectivity: {pairs: string[][]}; lateralization: {pairs: string[][]};
};
type Blocker = { field: string; message: string; options: string[] };
type WorkflowStep = {id:string; label:string; check:string; status?:string; checked?:number; findings?:string[]};
type Plan = { id: string; records: Recording[]; blockers: Blocker[]; config: Configuration; protocol: string; features: string[];
  notes: string[]; routing?: string; run_id?: string; parent_run_id?: string; purpose?:string; report_templates?:string[];
  task?: {mode:"quick"|"planned"; reasons:string[]}; steps?:WorkflowStep[] };
type Message = { id: string; kind: "user"|"assistant"|"plan"|"recipe"|"running"|"result"|"status"; text: string; plan?: Plan;
  workspace_action?: boolean;
  pane?: Pane; run_id?: string; catalog?: boolean; origin?: "local"|"model"; skill?:string; notice?: string; facts?: {label:string;value:string|number}[];
  workflow?:WorkflowStep[]; steps?:TurnStep[]; run_stages?:string[]; turn_id?:string; agent?:boolean; auto_open?:boolean };
type TurnStep = {stage:string; label:string; elapsed_ms:number};
type TurnEvent = ({type:"stage"} & TurnStep) | {type:"complete";state:Session} | {type:"error";status:number;error:string};
type TokenCounts = { calls: number; counted_calls: number; input_tokens: number; output_tokens: number };
type ModelUsage = { last: (TokenCounts & {cached_tokens: number|null; tokens_per_second: number|null})|null; total: TokenCounts };
type Session = { id: string; revision: number; title: string; source: Source|null; record_ids: string[]; config?: Configuration; model_usage?: ModelUsage;
  patient_ids: string[]; analysis_settings?: object|null; draft?: Plan; last_run_id?: string; active_run?: { id: string; plan_id: string }; messages: Message[] };
type History = { id: string; title: string; source: Source|null; has_messages: boolean }[];
type Patient = {id:string; name:string|null; registered_id:string|null; name_conflict:boolean;
  records:{id:string; visit:string|null; date:string|null; format:string; condition:string|null}[]};
type Catalog = { records: Recording[]; notes: string[]; patients?:Patient[] };
type Preset = { api_url:string; model:string };
type Preference = { enabled:boolean; api_url:string; model:string; offline:boolean; key_source:"none"|"env"|"input";
  presets:{ qwen:Preset; baidu?:Preset } };
const byId = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const prompt = byId<HTMLTextAreaElement>("prompt");
const picker = byId<HTMLDialogElement>("case-picker");
const settings = byId<HTMLDialogElement>("model-settings");
const workspaceDialog = byId<HTMLDialogElement>("workspace-dialog");
const skillsDialog = byId<HTMLDialogElement>("skills-dialog");
const root = "/api/clinical";
const visits: Record<string,string> = {pre:"治疗前",post:"治疗后"};
const encodingNames = new Map([["edf","EDF"],["bdf","BDF"],["vhdr","VHDR"],["brainvision","VHDR"]]);
const fields: Record<string,string> = {compute_psd:"psd",compute_erp:"erp",compute_timefreq_erd_ers:"timefreq"};
const stages: Record<string,string> = {ingestion:"读取记录",plan:"准备计划",protocol:"切窗",qc:"执行质控",
  validate_contract:"核对工具条件",compute_feature:"计算指标",aggregate_subjects:"核对患者统计",review_step:"审查本项结果",report:"写入分析报告"};
const example = {
  catalog: "盘点本地数据，按访视和组别汇总可用记录。",
  coverage: "检查全部记录的访视覆盖，列出缺失情况。",
  followup: "回顾当前所选患者的康复随访，比较治疗前后 C3/C4 的 EEG 指标变化。",
  research: "对当前纳入的患者做科研分析，比较治疗前后的 Alpha、Beta 频段功率，同时查看功能连接和侧化，列出有效患者数。",
};
let session: Session | undefined;
let history: History = [];
let mutation = false;
let initializing = true;
let stoppingRun: string | undefined;
let pendingTurn: Message | undefined;
let pendingAgent: (Message & {steps:TurnStep[]}) | undefined;
let failedTurn: {id:string; sessionId:string; text:string; action?:string; planId?:string} | undefined;
let copying = false;
let poll: ReturnType<typeof setTimeout> | undefined;
let currentCatalog: Catalog | undefined;
let patientPicks = new Set<string>();
let patientFocus: string | undefined;
let patientRequest = 0;
let patientLoading = false;
let picked = new Set<string>();
let catalogRevision = 0;
let inspector: { id: string; pane: Pane; revision: number } | undefined;
let inspectRevision = 0;
let loadedResult = "";
let loadedReport = "";
let reportCache: {id: string;text: string} | undefined;
let lastControl: HTMLElement | null = null;
let modelPreference: Preference | undefined;
let clearTemporaryKey = false;
let settingsBusy = false;
let analysisSettingsFor: string | undefined;
let workspaces: Workspace[] = [];
let workspaceBusy = false;

function el<K extends keyof HTMLElementTagNameMap>(tag:K, text="", cls="") {
  const item = document.createElement(tag);
  if (text) item.textContent = text;
  if (cls) item.className = cls;
  return item;
}
function button(title:string, onClick:()=>void, cls="") {
  const item = el("button",title,cls);
  item.type = "button";
  item.addEventListener("click",onClick);
  return item;
}
function messageAt(id:string, value="") {
  const box = byId(id);
  box.textContent = value;
  box.hidden = !value;
}
const err = (e:unknown) => e instanceof Error ? e.message : "本地请求失败。";
const displayRecord = (item: Recording) => (item.subject_id || "记录 " + item.id.slice(0,6)) +
  (item.session_id ? " · " + (visits[item.session_id] || item.session_id) : "");
class RequestError extends Error {
  readonly status: number;
  constructor(message:string, status:number) { super(message); this.status = status; }
}
async function response(path:string, data?:object) {
  const reply = await fetch(root + path, data === undefined ? undefined : {
    method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data),
  });
  if (!reply.ok) {
    const body = await reply.json().catch(() => null);
    throw new RequestError(body?.error || "本地服务返回 HTTP " + reply.status,reply.status);
  }
  return reply;
}
async function json<T>(path:string,data?:object) { return await (await response(path,data)).json() as T; }
const sessionPath = (id:string) => "/conversations/" + id;
const runPath = (id:string) => "/runs/" + id;

async function streamMessage(id:string,data:object,onStep:(step:TurnStep)=>void) {
  const reply = await response(sessionPath(id) + "/messages?stream=1",data);
  if (!reply.body || !reply.headers.get("content-type")?.includes("application/x-ndjson")) {
    throw new Error("本地服务未提供逐步进度，请打开新版工作台。");
  }
  const reader = reply.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    for (;;) {
      const {done,value} = await reader.read();
      if (done) throw new Error("连接结束前未收到最终答复。");
      buffer += value;
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      for (const line of lines) {
        if (!line.trim()) continue;
        const event = JSON.parse(line) as TurnEvent;
        if (event.type === "stage") onStep(event);
        if (event.type === "complete") return event.state;
        if (event.type === "error") throw new RequestError(event.error,event.status);
      }
    }
  } finally { await reader.cancel().catch(()=>{}); }
}

function remember(id:string) {
  try { localStorage.setItem("agent4eeg-active-conversation",id); } catch { /* Storage can be unavailable. */ }
}
function recalled() {
  try { return localStorage.getItem("agent4eeg-active-conversation"); } catch { return null; }
}
function compact(historyItems: Recording[]) {
  return historyItems.length > 3
    ? historyItems.slice(0,2).map(displayRecord).join("、") + " 等 " + historyItems.length + " 份"
    : historyItems.map(displayRecord).join("、");
}
function currentRecords() {
  if (!session) return [];
  if (session.draft?.records.length) return session.draft.records;
  const ids = new Set(session.record_ids);
  return (currentCatalog?.records || []).filter((item) => ids.has(item.id));
}
function patientName(patient:Patient) { return patient.name || patient.registered_id || "目录患者"; }
function patientActions() {
  const locked = mutation || Boolean(session?.active_run);
  byId<HTMLButtonElement>("patient-refresh").disabled = !session?.source || patientLoading || locked;
  byId<HTMLButtonElement>("patient-records").disabled = !session?.source || locked;
  byId<HTMLButtonElement>("patient-inventory-report").disabled = !session?.source || locked;
  byId<HTMLButtonElement>("patient-attach").disabled = !patientPicks.size || locked || patientLoading;
  byId("patient-selected").textContent = patientPicks.size ? `已选 ${patientPicks.size} 位` : "";
  const clear = document.getElementById("clear-patient-context") as HTMLButtonElement|null;
  if (clear) clear.disabled = locked;
}
function drawPatientContext() {
  const target = byId("patient-context");
  const active = session?.patient_ids || [];
  const patientsById = new Map((currentCatalog?.patients || []).map(row=>[row.id,row]));
  target.hidden = !active.length;
  const names = active.slice(0,3).map(id=> {
    const patient = patientsById.get(id);
    const label = patient?.name && patient.registered_id ? `${patient.name} · ${patient.registered_id}`
      : patient ? patientName(patient) : id.startsWith("sub-local-") ? "目录患者" : id;
    return el("span",label,"patient-chip");
  });
  if (active.length > 3) names.push(el("span",`另有 ${active.length - 3} 位`,"patient-chip"));
  const clear = button("清除",()=>void update("/patients",{patient_ids:[]},"chat-error"));
  clear.id = "clear-patient-context";
  clear.setAttribute("aria-label","清除对话患者范围");
  target.replaceChildren(...(active.length ? [el("span","患者范围","note"), ...names, clear] : []));
  patientActions();
}
function drawPatientDetail() {
  const target = byId("patient-detail");
  const patient = currentCatalog?.patients?.find(row=>row.id === patientFocus);
  if (!patient) {
    target.replaceChildren(el("p","点选患者查看采集记录。","note"));
    return;
  }
  const name = el("h3",patientName(patient));
  const details = el("p",[patient.name && patient.registered_id,`${patient.records.length} 份采集记录`].filter(Boolean).join(" · "),"note");
  const rows = el("ul","","patient-visits");
  for (const record of patient.records) {
    const visit = record.visit && (visits[record.visit] || record.visit);
    const item = el("li");
    item.append(el("strong",record.date || "日期未登记"),el("p",[visit || "访视未标注", record.format, record.condition].filter(Boolean).join(" · "),"note"));
    rows.append(item);
  }
  target.replaceChildren(name, details, ...(patient.name_conflict ? [el("p","姓名登记有冲突，当前按编号显示。","note")] : []), rows);
}
function drawPatientList() {
  const target = byId("patient-list");
  const entries = currentCatalog?.patients || [];
  const search = byId<HTMLInputElement>("patient-search");
  const filter = search.value.trim().toLocaleLowerCase();
  search.disabled = !entries.length;
  byId("patient-count").textContent = entries.length ? `${entries.length} 位` : "";
  const visible = entries.filter(row=>[row.name,row.registered_id].some(value=>value?.toLocaleLowerCase().includes(filter)) || !filter);
  const rows = visible.map(patient=> {
    const item = el("li","","patient-row");
    const name = patientName(patient);
    const check = document.createElement("input");
    check.type = "checkbox";
    check.checked = patientPicks.has(patient.id);
    check.setAttribute("aria-label",[`选择 ${name}`,patient.name && patient.registered_id].filter(Boolean).join(" · "));
    check.addEventListener("change",()=> {
      if (check.checked) patientPicks.add(patient.id); else patientPicks.delete(patient.id);
      patientActions();
    });
    const visit = button("",()=> {
      patientFocus = patient.id;
      target.querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed","false");
      visit.setAttribute("aria-pressed","true");
      drawPatientDetail();
    });
    visit.append(el("strong",name),el("small",[patient.name && patient.registered_id,`${patient.records.length} 份记录`].filter(Boolean).join(" · ")));
    visit.setAttribute("aria-pressed",String(patient.id === patientFocus));
    item.append(check,visit);
    return item;
  });
  const empty = !session?.source ? "绑定工作区后显示患者。" : patientLoading && !currentCatalog ? "正在读取工作区…" : entries.length ? "没有匹配的患者。" : "当前工作区暂无可识别患者。";
  target.replaceChildren(...(rows.length ? rows : [el("li",empty,"note")]));
  patientActions();
}
function presentPatientCatalog() {
  const entries = currentCatalog?.patients || [];
  const ids = new Set(entries.map(row=>row.id));
  patientPicks = new Set([...patientPicks].filter(id=>ids.has(id)));
  if (!patientFocus || !ids.has(patientFocus)) {
    patientFocus = entries.find(row=>patientPicks.has(row.id))?.id || entries[0]?.id;
  }
  drawPatientList();
  drawPatientDetail();
  drawPatientContext();
}
async function loadPatients(refresh=false) {
  const current = session;
  if (!current?.source || patientLoading) return;
  const requestId = ++patientRequest;
  patientLoading = true;
  messageAt("patient-error");
  drawPatientList();
  try {
    const data = await json<Catalog>(sessionPath(current.id) + "/catalog?revision=" + current.revision + (refresh ? "&refresh=1" : ""));
    if (requestId !== patientRequest) return;
    currentCatalog = data;
    presentPatientCatalog();
    renderScope();
  } catch(error) {
    if (requestId === patientRequest) messageAt("patient-error",err(error));
  } finally {
    if (requestId === patientRequest) { patientLoading = false; drawPatientList(); }
  }
}
function renderScope() {
  if (!session) return;
  const workspace = workspaces.find(item=>item.id === session?.source);
  const source = workspace?.name || (session.source === "demo" ? "合成演示" : "本地记录");
  const contents = currentRecords();
  const text = session.record_ids.length ? session.record_ids.length + " 份记录"
    : session.patient_ids?.length ? "所选患者的全部记录" : "全部记录";
  byId("composer-context").textContent = session.source
    ? source + " · " + text
    : "为此对话选择工作区";
  byId("patient-records").title = contents.length ? compact(contents) : source + " · " + text;
  byId("conversation-title").textContent = session.title === "新分析" ? "新对话" : session.title;
}
function renderUsage(usage?: ModelUsage) {
  const target = byId("composer-usage");
  const last = usage?.last;
  const total = usage?.total;
  const number = new Intl.NumberFormat("zh-CN", {maximumFractionDigits: 1});
  const count = (value:number) => number.format(value);
  const items: string[] = [];
  if (last && !last.calls) items.push("本轮未调用模型");
  if (last?.counted_calls) {
    items.push(`输入 ${count(last.input_tokens)} · 输出 ${count(last.output_tokens)} token`);
    if (last.counted_calls < last.calls) items.push("本轮用量不完整");
  } else if (last?.calls) items.push("模型未返回用量");
  if (last?.tokens_per_second != null) items.push(`${count(last.tokens_per_second)} token/s`);
  if (last?.cached_tokens != null) items.push(`KV 命中 ${count(last.cached_tokens)}`);
  if (total?.counted_calls) {
    const partial = total.counted_calls < total.calls ? "已计" : "";
    items.push(`会话${partial}累计 ${count(total.input_tokens + total.output_tokens)} token`);
  }
  target.hidden = items.length === 0;
  target.textContent = items.join(" · ");
}
function renderHistory() {
  const target = byId("history");
  const filter = byId<HTMLInputElement>("history-search").value.trim().toLocaleLowerCase();
  target.replaceChildren(...history.filter((item) => {
    const workspace = workspaces.find(row=>row.id === item.source)?.name || "";
    return (item.has_messages || item.source || item.id === session?.id)
      && (item.title + " " + workspace).toLocaleLowerCase().includes(filter);
  }).map((item) => {
    const workspace = workspaces.find(row=>row.id === item.source)?.name;
    const title = item.title === "新分析" ? "新对话" : item.title;
    const label = workspace && title === "新对话" ? title + " · " + workspace : title;
    const control = button(label, () => void openSession(item.id));
    control.title = workspace ? title + " · " + workspace : title;
    if (item.id === session?.id) control.setAttribute("aria-current","true");
    return control;
  }));
}
function status() {
  const executing = Boolean(session?.active_run);
  const locked = mutation || !session;
  byId<HTMLButtonElement>("send").disabled = locked || executing;
  byId<HTMLButtonElement>("composer-context").disabled = locked || executing;
  byId<HTMLButtonElement>("open-workspace").disabled = locked || executing;
  byId<HTMLButtonElement>("new-chat").disabled = initializing || mutation;
  for (const action of document.querySelectorAll<HTMLButtonElement|HTMLSelectElement>("#messages [data-plan-action]")) {
    const eventMissing = action instanceof HTMLButtonElement && action.type === "submit"
      && !action.form?.querySelector("select")?.value;
    action.disabled = locked || executing || eventMissing;
  }
  byId("chat-status").textContent = mutation ? "正在处理…" : executing ? "执行中…" : "";
  patientActions();
}
function detail(title:string, body:Node) {
  const item = el("details");
  item.append(el("summary",title),body);
  return item;
}
function fieldsFor(plan:Plan): [string,string][] {
  const param = plan.config;
  const channelNames = [...new Set(param.features.flatMap((feature) => {
    const name = fields[feature] as "psd"|"erp"|"timefreq"|undefined;
    if (name) return param[name].channels;
    if (feature === "compute_connectivity") return param.connectivity.pairs.map((pair) => pair.join("–"));
    if (feature === "compute_lateralization") return param.lateralization.pairs.map((pair) => pair.join("–"));
    return [];
  }))];
  const bands = [...new Set(param.features.flatMap((feature) => {
    const name = fields[feature] as "psd"|"erp"|"timefreq"|undefined;
    return name && name !== "erp" ? param[name].bands : [];
  }))];
  const result: [string,string][] = [
    ["范围",plan.records.length + " 份记录 · " + compact(plan.records)],["分析",plan.features.join("、")],["导联",channelNames.join("、") || "有效 EEG 导联"],
    ...(plan.report_templates?.length ? [["复核报告",plan.report_templates.join(" / ")]] : []),
    ["协议",plan.protocol],["质控","EEG 峰峰阈值 " + (param.qc.artifact_peak_to_peak_uv == null ? "关闭" : param.qc.artifact_peak_to_peak_uv + " µV")
      + (param.qc.artifact_scope === "all_eeg" || !channelNames.length ? "，检查全部有效 EEG 导联" : "，检查分析导联与广泛污染")],
  ];
  if (bands.length) result.push(["频段",bands.join("、")]);
  if (param.protocol.recording_window_s) result.push(["记录时段",param.protocol.recording_window_s.join("–") + " s"]);
  if (param.protocol.mode === "event_locked") {
    const labels = param.protocol.event_labels.join("、") || (param.protocol.alignment === "custom" ? "待选择" : param.protocol.alignment);
    result.push(["事件",labels],["基准窗",param.protocol.baseline_window ? "[" + param.protocol.baseline_window.join(", ") + "] s" : "待确认"],
      ["分析窗","[" + param.protocol.analysis_window.join(", ") + "] s"]);
  }
  if (param.statistics) result.push(["比较",param.statistics.levels.map((x)=>visits[x] || x).join(" / ")]);
  if (plan.routing === "provider_model_with_schema") result.push(["规划","模型理解任务 · 本地校验"]);
  return result;
}
function promptWith(text:string) { prompt.value = text; prompt.focus(); }
function planAction(label:string, onClick:()=>void, cls="") {
  const action = button(label,onClick,cls);
  action.dataset.planAction = "";
  action.disabled = mutation || Boolean(session?.active_run);
  return action;
}
const workflowStatus:Record<string,string> = {waiting:"待执行",checked:"已核对",review:"需复核",blocked:"跳过",not_run:"未执行"};
function workflowTable(steps:WorkflowStep[], results=false) {
  const wrap = el("div","","table-scroll workflow-table");
  const table = el("table");
  const head = table.createTHead().insertRow();
  for (const name of results ? ["步骤","审查状态","本次依据"] : ["步骤","执行后核对"]) {
    const cell = el("th",name);
    cell.scope = "col";
    head.append(cell);
  }
  const body = table.createTBody();
  steps.forEach((step,index)=>{
    const row = body.insertRow();
    row.insertCell().textContent = `${index+1}. ${step.label}`;
    if (results) row.insertCell().textContent = workflowStatus[step.status || "waiting"];
    row.insertCell().textContent = results ? step.findings?.join(" ") || "—" : step.check;
  });
  wrap.append(table);
  return wrap;
}
function planCard(plan:Plan, live:boolean, title?:string) {
  const box = el("section","","plan-card");
  box.append(el("h3",title || (plan.purpose === "followup" ? "患者随访计划" : plan.purpose === "research" ? "科研分析计划" : "分析计划")));
  const list = el("dl","","plan-fields");
  for (const [label,value] of fieldsFor(plan)) list.append(el("dt",label),el("dd",value));
  box.append(list);
  if (plan.steps?.length) {
    if (plan.task?.reasons.length) box.append(el("p",plan.task.reasons.join(" "),"note"));
    box.append(workflowTable(plan.steps));
  }
  for (const item of plan.blockers) {
    const block = el("div","","clarification");
    block.append(el("p",item.message));
    if (live && item.options.length && item.field === "event_label") {
      // This action sits inside the transcript, separate from the message composer.
      const form = el("form");
      const list = el("select");
      list.setAttribute("aria-label","选择对齐事件");
      list.dataset.planAction = "";
      list.disabled = mutation;
      list.add(new Option("请选择事件",""));
      for (const value of item.options) list.add(new Option(value,value));
      const use = el("button","使用此事件");
      use.type = "submit";
      use.dataset.planAction = "";
      use.disabled = true;
      list.addEventListener("change",()=> { use.disabled = !list.value; });
      form.append(list,use);
      form.addEventListener("submit",(event)=> {
        event.preventDefault();
        if (list.value) void send(list.value,{action:"choose_event",plan_id:plan.id});
      });
      block.append(form);
    }
    if (live && item.field === "baseline_window") {
      const actions = el("div","","row");
      actions.append(planAction("填写基准窗",()=>promptWith("基准窗 [-0.5, 0]")));
      block.append(actions);
    }
    if (live && item.field === "recording_window") {
      block.append(planAction("填写记录时段",()=>promptWith("从 0 到 8 秒")));
    }
    box.append(block);
  }
  if (plan.notes.length) {
    const notes = el("div");
    for (const item of plan.notes) notes.append(el("p",item,"note"));
    box.append(detail("计划说明",notes));
  }
  box.append(detail("查看完整参数",el("pre",JSON.stringify(plan.config,null,2))));
  if (live) {
    const row = el("div","","row");
    if (!plan.blockers.length) row.append(planAction("确认并运行",()=>void execute(plan.id),"primary"));
    else if (plan.config.features.some((name)=> name==="compute_erp" || name==="compute_timefreq_erd_ers")) {
      row.append(planAction("改为频段功率",()=>void send("改为频段功率",{action:"use_psd",plan_id:plan.id})));
    }
    if (row.children.length) box.append(row);
  }
  return box;
}
function drawMessages() {
  if (!session) return;
  const root = byId("messages");
  const messages = pendingTurn ? [...session.messages,pendingTurn,...(pendingAgent ? [pendingAgent] : [])] : session.messages;
  byId("welcome").hidden = messages.length > 0;
  byId("examples").hidden = messages.length > 0;
  document.body.classList.toggle("empty-conversation",messages.length === 0);
  if (messages.length === 0) updateGreeting();
  const outputs: HTMLLIElement[] = [];
  for (const item of messages) {
    const node = el("li","", "message " + item.kind);
    const author = item.kind === "user" ? "用户" : item.kind !== "status" || item.agent ? "Agent" : "本地工作区";
    node.append(el("div",author,"message-author"));
    if (item.kind !== "user" && item.steps?.length) {
      if (item === pendingAgent) {
        const current = el("p",item.steps.at(-1)?.label || "正在处理请求", "live-activity");
        current.id = "pending-steps";
        current.setAttribute("role","status");
        node.append(current);
      } else {
        node.append(detail("查看处理步骤",stepList(item.steps.map(step=>step.label))));
      }
    }
    if (item.text) node.append(el("p",item.text,"turn-body"));
    if (item.facts?.length) {
      const facts = el("dl","","plan-fields reply-facts");
      for (const row of item.facts) facts.append(el("dt", row.label),el("dd",String(row.value)));
      node.append(facts);
    }
    if (item.notice) node.append(el("p",item.notice,"note"));
    if (item.kind === "plan" && item.plan) {
      const live = item.plan.id === session.draft?.id && !session.draft?.run_id && !session.active_run;
      const card = planCard(item.plan,live);
      node.append(live ? card : detail("查看该版计划",card));
    }
    if (item.kind === "recipe" && item.plan) {
      const recipe = item.plan;
      const bar = el("div","","row");
      const live = recipe.id === session.draft?.id && !session.draft?.run_id && !session.active_run;
      node.append(el("p","频段功率 · " + compact(recipe.records)));
      if (live) bar.append(planAction("运行频段功率",()=>void execute(recipe.id),"primary"));
      if (live) bar.append(detail("查看参数",planCard(recipe,false,"频段功率参数")));
      node.append(bar);
    }
    if (item.kind === "running" && item.run_id === session.active_run?.id) {
      const row = el("div","","row");
      row.append(button("查看运行轨迹",()=>void openPane(item.run_id!,"trace")));
      const stop = button(stoppingRun === item.run_id ? "正在停止…" : "停止分析",()=>void stopRun());
      stop.disabled = stoppingRun === item.run_id;
      row.append(stop);
      node.append(row);
      const activity = el("p","正在等待执行…","live-activity");
      activity.id = "run-activity";
      activity.setAttribute("aria-live","polite");
      node.append(activity);
      if (session.draft?.steps?.length) {
        const monitor = el("section","","workflow-live");
        monitor.id = "workflow-live";
        monitor.setAttribute("aria-label","逐项执行与审查");
        monitor.append(workflowTable(session.draft.steps,true));
        node.append(monitor);
      }
    }
    if (item.catalog) {
      const row = el("div","","row");
      row.append(button("查看患者",openPatients));
      node.append(row);
    }
    if (item.workspace_action) node.append(button(session.source ? "本对话工作区" : "选择工作区",()=>void openWorkspaces()));
    if (item.run_id && (item.kind === "result" || item.pane)) {
      const bar = el("div","","row");
      if (item.kind === "result") {
        for (const [label,pane] of [["图表","chart"],["质控","qc"],["报告","report"],["轨迹","trace"]] as [string,Pane][]) {
          bar.append(button(label,()=>void openPane(item.run_id!,pane)));
        }
        if (item.run_stages?.length) node.append(detail("查看运行步骤",stepList(runLabels(item.run_stages))));
        if (item.workflow?.length) node.append(detail("查看逐项复核",workflowTable(item.workflow,true)));
      } else if (item.pane) {
        bar.append(button("查看依据",()=>void openPane(item.run_id!,item.pane!)));
      }
      node.append(bar);
    }
    outputs.push(node);
  }
  root.replaceChildren(...outputs);
  const flow = byId("conversation-scroll");
  flow.scrollTop = flow.scrollHeight;
}
function runLabels(codes:string[]) {
  return [...new Set(codes)].flatMap(code=>stages[code] ? [stages[code]] : []);
}
function stepList(labels:string[]) {
  const list = el("ol","","activity-steps");
  list.setAttribute("aria-label","处理步骤");
  list.append(...labels.map(label=>el("li",label)));
  return list;
}
function closePane(restore = true) {
  inspector = undefined;
  byId("inspector").hidden = true;
  document.body.classList.remove("inspector-open");
  if (restore && lastControl?.isConnected) lastControl.focus({preventScroll:true});
}
function renderState(updated:Session) {
  const prior = session;
  const workspaceChanged = prior?.id !== updated.id || prior?.source !== updated.source;
  const contextChanged = workspaceChanged || (prior?.patient_ids || []).join() !== (updated.patient_ids || []).join();
  if (workspaceChanged) {
    closePane(false);
    if (picker.open) picker.close();
    currentCatalog = undefined;
    catalogRevision += 1;
    patientFocus = undefined;
    patientRequest += 1;
    patientLoading = false;
    byId<HTMLInputElement>("patient-search").value = "";
    messageAt("patient-error");
  }
  session = updated;
  if (contextChanged) {
    patientPicks = new Set(updated.patient_ids || []);
    drawPatientList();
    drawPatientDetail();
    drawPatientContext();
  }
  if (workspaceChanged && updated.source) void loadPatients();
  remember(updated.id);
  renderScope();
  renderUsage(updated.model_usage);
  if (prior?.revision !== updated.revision || prior?.id !== updated.id) drawMessages();
  byId("last-results").hidden = !updated.last_run_id;
  status();
  if (inspector?.id && prior?.active_run?.id === inspector.id && !updated.active_run) void openPane(inspector.id,inspector.pane,false);
  schedule();
}
async function refreshHistory() {
  const body = await json<{conversations:History}>("/conversations");
  history = body.conversations;
  renderHistory();
}
async function openSession(id:string) {
  if (mutation || session?.id === id) return;
  mutation = true;
  status();
  messageAt("chat-error");
  try {
    const next = await json<Session>(sessionPath(id));
    renderState(next);
    renderHistory();
    prompt.value = "";
  } catch(error) { messageAt("chat-error",err(error)); }
  finally { mutation = false; status(); }
}
async function createSession() {
  if (mutation) return;
  mutation = true;
  status();
  messageAt("chat-error");
  try {
    renderState(await json<Session>("/conversations",{source:null}));
    prompt.value = "";
    await refreshHistory();
    prompt.focus();
  } catch(error) { messageAt("chat-error",err(error)); }
  finally { mutation = false; status(); }
}
async function update(path:string,data:object,errorId="chat-error") {
  if (mutation || !session) return false;
  const id = session.id, revision = session.revision;
  mutation = true;
  status();
  messageAt(errorId);
  try {
    renderState(await json<Session>(sessionPath(id) + path,{revision,...data}));
    updateHistory();
    return true;
  } catch(error) {
    messageAt(errorId,err(error));
    if (error instanceof RequestError && error.status === 409) {
      try { renderState(await json<Session>(sessionPath(id))); } catch { /* Show original error. */ }
    }
    return false;
  } finally { mutation = false; status(); }
}
function updateHistory() {
  if (!session) return;
  const {id,title,source,messages} = session;
  history = [{id,title,source,has_messages:Boolean(messages.length)},...history.filter(row=>row.id !== id)];
  renderHistory();
}
async function send(text:string,extra?:{action:string;plan_id:string}) {
  text = text.trim();
  if (!text || mutation || !session || session.active_run) return;
  const {id,revision} = session;
  const retry = failedTurn;
  const sameTurn = retry && retry.sessionId === id && retry.text === text &&
    retry.action === extra?.action && retry.planId === extra?.plan_id;
  const turnId = sameTurn ? retry.id : crypto.randomUUID();
  failedTurn = undefined;
  mutation = true;
  pendingTurn = {id:turnId,kind:"user",text};
  if (!extra) prompt.value = "";
  messageAt("chat-error");
  drawMessages();
  status();
  function acceptTurn(result:Session) {
    renderState(result);
    updateHistory();
    const reply = result.messages.at(-1);
    if (reply?.auto_open && reply.run_id && reply.pane) void openPane(reply.run_id,reply.pane,false);
  }
  try {
    const result = await streamMessage(id,{revision,text,turn_id:turnId,...extra},(step)=> {
      const current = document.getElementById("pending-steps");
      pendingAgent ??= {id:turnId + "-agent",kind:"assistant",text:"",steps:[]};
      pendingAgent.steps.push(step);
      if (current) current.textContent = step.label;
      else drawMessages();
      const flow = byId("conversation-scroll");
      flow.scrollTop = flow.scrollHeight;
    });
    pendingTurn = undefined;
    pendingAgent = undefined;
    acceptTurn(result);
  } catch(error) {
    pendingTurn = undefined;
    pendingAgent = undefined;
    try {
      const actual = await json<Session>(sessionPath(id));
      if (actual.messages.some(item=>item.turn_id === turnId)) {
        acceptTurn(actual);
        return;
      }
      renderState(actual);
    } catch { /* Display the message error and keep the draft available. */ }
    if (!(error instanceof RequestError) || error.status >= 500) {
      failedTurn = {id:turnId,sessionId:id,text,action:extra?.action,planId:extra?.plan_id};
    }
    if (!extra && !prompt.value) prompt.value = text;
    messageAt("chat-error",err(error));
  } finally {
    mutation = false;
    drawMessages();
    status();
    prompt.focus();
  }
}
async function execute(id:string) { await update("/execute",{plan_id:id}); }
async function stopRun() {
  const current = session;
  if (!current?.active_run || stoppingRun === current.active_run.id) return;
  stoppingRun = current.active_run.id;
  drawMessages();
  try {
    await json(sessionPath(current.id) + "/cancel",{revision:current.revision});
    await progress();
  } catch (error) {
    stoppingRun = undefined;
    if (session?.id === current.id) {
      drawMessages();
      messageAt("chat-error",err(error));
    }
  }
}
function schedule() {
  if (poll) clearTimeout(poll);
  if (session?.active_run) poll = setTimeout(()=>void progress(),430);
}
async function progress() {
  const id = session?.id, run = session?.active_run?.id;
  if (!id || !run) return;
  try {
    const [current,state] = await Promise.all([json<Session>(sessionPath(id)),json<{state:string;trace:Step[];workflow?:WorkflowStep[];cancel_requested?:boolean}>(runPath(run))]);
    if (session?.id !== id || session?.active_run?.id !== run) return;
    if (state.cancel_requested) stoppingRun = run;
    if (!current.active_run && stoppingRun === run) stoppingRun = undefined;
    renderState(current);
    if (current.active_run) {
      const stage = state.trace.at(-1)?.stage;
      byId("chat-status").textContent = stage ? stages[stage] || "执行中…" : "正在等待执行…";
      const activity = document.getElementById("run-activity");
      if (activity) activity.textContent = stoppingRun === run ? "正在停止，已开始的记录处理完成后退出。"
        : stage ? stages[stage] || "执行中…" : "正在等待执行…";
      const review = document.getElementById("workflow-live");
      if (review && state.workflow?.length) review.replaceChildren(workflowTable(state.workflow,true));
      if (inspector?.id === run && inspector.pane === "trace") renderTrace(state.trace);
    }
  } catch(error) {
    if (session?.id === id) { messageAt("chat-error",err(error)); schedule(); }
  }
}

const resultPanes:Pane[] = ["chart","qc","report","trace"];
function changePane(pane:Pane) {
  for (const choice of resultPanes) {
    byId(choice + "-pane").hidden = choice !== pane;
    document.querySelector("[data-pane=" + choice + "]")?.setAttribute("aria-pressed",String(choice===pane));
  }
  const ready = loadedResult === inspector?.id;
  byId("result-content").hidden = !ready || pane === "trace" || pane === "report";
  byId("result-record-row").hidden = pane !== "chart" && pane !== "qc";
  byId("result-empty").hidden = ready || pane !== "chart";
}
function buildReport(content:string,runId:string) {
  const target = byId("report-preview");
  target.replaceChildren();
  const lines = content.trim().split("\n"), end = Math.min(lines.length,420);
  let index = 0;
  while (index < end) {
    const text = lines[index++].trim();
    if (!text) continue;
    if (/^#{1,4}\s/.test(text)) {
      target.append(el("h3",text.replace(/^#+\s+/,"")));
      continue;
    }
    const figure = text.match(/^!\[(.+)\]\((statistics(?:-[2-5])?\.png)\)$/);
    if (figure) {
      const img = document.createElement("img");
      img.alt = figure[1];
      img.src = root + runPath(runId) + "/files/" + figure[2];
      img.loading = "lazy";
      target.append(img);
      continue;
    }
    if (text.startsWith("|")) {
      const rows = [text];
      while (index < end && lines[index].trimStart().startsWith("|")) rows.push(lines[index++].trim());
      const scroll = el("div","","table-scroll");
      const reportTable = el("table");
      const header = reportTable.createTHead().insertRow();
      const cells = (line:string)=>line.split("|").slice(1,-1).map(s=>s.trim());
      for (const label of cells(rows[0])) {
        const th = el("th",label);
        th.scope = "col";
        header.append(th);
      }
      const body = reportTable.createTBody();
      for (const row of rows.slice(2)) {
        const current = body.insertRow();
        for (const value of cells(row)) current.insertCell().textContent = value;
      }
      scroll.append(reportTable);
      target.append(scroll);
      continue;
    }
    target.append(el("p",text.replace(/^>\s/,"").replace(/^-\s/,"• ").replace(/\[([^\]]+)\]\([^)]+\)/g,"$1")));
  }
  if (end < lines.length) target.append(el("p","可下载方法报告查看其余内容。","note"));
}
async function openPane(id:string,pane:Pane,recordFocus=true) {
  if (recordFocus && byId("inspector").hidden) lastControl = document.activeElement as HTMLElement;
  const prior = inspector?.id;
  const revision = ++inspectRevision;
  inspector = {id,pane,revision};
  document.body.classList.add("inspector-open");
  byId("inspector").hidden = false;
  messageAt("inspect-error");
  if (prior !== id && loadedResult !== id) {
    resetResult();
    loadedResult = "";
    loadedReport = "";
    byId("report-preview").replaceChildren(el("p","正在读取方法报告。","note"));
  }
  changePane(pane);
  try {
    const state = await json<{state:string;trace:Step[]}>(runPath(id));
    if (inspector?.revision !== revision) return;
    if (state.state === "pending" || state.state === "running") {
      renderTrace(state.trace);
      byId("report-preview").replaceChildren(el("p","完成运行后可打开报告。","note"));
      return;
    }
    if (!["complete","needs_review"].includes(state.state)) {
      renderTrace(state.trace);
      messageAt("inspect-error","本次运行没有产生结果，可检查执行轨迹。");
      return;
    }
    if (loadedResult !== id) {
      const data = await json<Output>(runPath(id) + "/files/results.json");
      if (inspector?.revision !== revision) return;
      displayResult(id,data);
      loadedResult = id;
    }
    changePane(pane);
    if (pane === "report" && loadedReport !== id) {
      const content = reportCache?.id === id ? reportCache.text : await (await response(runPath(id) + "/files/report.md")).text();
      if (inspector?.revision !== revision) return;
      reportCache = {id,text:content};
      buildReport(content,id);
      loadedReport = id;
    }
  } catch(error) {
    if (inspector?.revision === revision) messageAt("inspect-error",err(error));
  }
}
function pickerRecords() {
  const records = currentCatalog?.records || [];
  const patients = new Set(session?.patient_ids || []);
  return patients.size ? records.filter(item=>item.subject_id && patients.has(item.subject_id)) : records;
}
function matchingRecords(records:Recording[], query:string) {
  const format = encodingNames.get(query);
  return records.filter(record => format ? record.format === format :
    [record.id,record.subject_id,record.acq_date,record.session_id,visits[record.session_id || ""],record.condition,record.group,record.format].some(value=>value?.toLocaleLowerCase().includes(query)));
}
function drawPicker(records:Recording[]) {
  const target = byId("case-list");
  target.replaceChildren();
  const query = byId<HTMLInputElement>("case-filter").value.trim().toLocaleLowerCase();
  const matches = matchingRecords(records,query);
  byId<HTMLButtonElement>("matched-records").disabled = !query || !matches.length || matches.length > 100;
  const visible = matches.slice(0,150);
  byId("case-count").textContent = records.length ? records.length + " 份可用记录" + (query ? `，匹配 ${matches.length} 份` : "") + (visible.length < matches.length ? `，显示前 ${visible.length} 份。可用筛选缩小范围。` : "") : "当前范围没有可用记录。";
  if (visible.length) {
    const table = el("table");
    const head = table.createTHead().insertRow();
    for (const name of ["选择","受试者","采集日","访视","条件","组别","格式","记录编号"]) {
      const th = el("th",name);
      th.scope = "col";
      head.append(th);
    }
    const body = table.createTBody();
    for (const item of visible) {
      const row = body.insertRow();
      const check = el("input");
      check.type = "checkbox";
      check.checked = picked.has(item.id);
      check.setAttribute("aria-label","选择 " + displayRecord(item) + " " + item.id.slice(0,8));
      check.addEventListener("change",()=> {
        if (check.checked && picked.size >= 100) {
          check.checked = false;
          messageAt("case-error","每次分析最多选择 100 份记录。");
          return;
        }
        if (check.checked) picked.add(item.id); else picked.delete(item.id);
        pickerCount();
      });
      row.insertCell().append(check);
      for (const value of [item.subject_id || item.id.slice(0,6),item.acq_date,item.session_id && (visits[item.session_id] || item.session_id),item.condition,item.group,item.format,item.id.slice(0,8)]) {
        row.insertCell().textContent = value || "未标注";
      }
    }
    target.append(table);
  }
  pickerCount();
}
function pickerCount() {
  const shown = byId("case-list").querySelectorAll('input:checked').length;
  const hidden = picked.size - shown;
  byId("case-selected").textContent = picked.size ? "已选 " + picked.size + " 份" + (hidden > 0 ? "（" + hidden + " 份未显示）" : "")
    : session?.patient_ids?.length ? "所选患者的全部记录" : "全部记录";
  byId<HTMLButtonElement>("copy-records").disabled = copying || !picked.size;
}
async function pickerCatalog(refresh=false) {
  const current = session;
  if (!current?.source) return;
  const token = ++catalogRevision;
  messageAt("case-error");
  byId("case-count").textContent = "正在读取本地目录…";
  byId("case-list").replaceChildren();
  byId<HTMLButtonElement>("apply-selection").disabled = true;
  byId<HTMLButtonElement>("matched-records").disabled = true;
  try {
    const data = await json<Catalog>(sessionPath(current.id) + "/catalog?revision=" + current.revision + (refresh ? "&refresh=1" : ""));
    if (token !== catalogRevision) return;
    currentCatalog = data;
    presentPatientCatalog();
    const available = pickerRecords();
    const exists = new Set(available.map((item)=>item.id));
    picked = new Set([...picked].filter((id)=>exists.has(id)));
    drawPicker(available);
    renderScope();
    byId<HTMLButtonElement>("apply-selection").disabled = false;
  } catch(error) {
    if (token !== catalogRevision) return;
    messageAt("case-error",err(error));
    if (error instanceof RequestError && error.status === 409) {
      try {
        const latest = await json<Session>(sessionPath(current.id));
        if (token === catalogRevision && session?.id === current.id) renderState(latest);
      } catch { /* Keep the catalog error visible. */ }
    }
  }
}
function chooseCases() {
  if (!session || mutation || session.active_run) return;
  if (!session.source) { void openWorkspaces(); return; }
  picked = new Set(session.record_ids);
  byId<HTMLInputElement>("case-filter").value = "";
  const name = workspaces.find(row=>row.id === session?.source)?.name || "当前工作区";
  byId("case-workspace").textContent = session.patient_ids?.length ? `${name} · 已加入的患者` : name;
  byId("case-copy-status").textContent = "";
  pickerCount();
  picker.showModal();
  void pickerCatalog();
}
async function refreshWorkspaces() {
  const {workspaces: rows} = await json<{workspaces:Workspace[]}>("/workspaces");
  workspaces = rows;
  renderScope();
  renderHistory();
}
const workspaceChoice = byId<HTMLSelectElement>("workspace-choice");
const workspaceDirectory = byId<HTMLInputElement>("workspace-directory");
function renderWorkspaceChoice() {
  const row = workspaces.find(item=>item.id===workspaceChoice.value);
  byId("workspace-new").hidden = Boolean(row);
  workspaceDirectory.required = !row;
  byId("workspace-path").textContent = row ? row.path || "合成数据" : "目录在本机读取，添加后可随时切换。";
}
function workspaceLock(value:boolean) {
  workspaceBusy = value;
  byId<HTMLButtonElement>("workspace-open").disabled = value;
}
async function openWorkspaces() {
  if (workspaceDialog.open || mutation || !session || session.active_run) return;
  workspaceDialog.showModal();
  messageAt("workspace-error");
  workspaceLock(true);
  try {
    await refreshWorkspaces();
    workspaceChoice.replaceChildren(...workspaces.map(row=>new Option(row.name,row.id)),new Option("加载本地目录","new"));
    workspaceChoice.value = session.source || workspaces[0]?.id || "new";
    renderWorkspaceChoice();
  } catch(error) { messageAt("workspace-error",err(error)); }
  finally { workspaceLock(false); }
}
byId("workspace-form").addEventListener("submit",async (event)=> {
  event.preventDefault();
  if (workspaceBusy) return;
  workspaceLock(true);
  messageAt("workspace-error");
  try {
    let id = workspaceChoice.value;
    if (id === "new") {
      id = (await json<Workspace>("/workspaces",{path:workspaceDirectory.value,name:byId<HTMLInputElement>("workspace-name").value})).id;
      await refreshWorkspaces();
    }
    if ((session?.source === id || await update("/selection",{source:id,record_ids:[]},"workspace-error"))) {
      workspaceDialog.close();
      prompt.focus();
    }
  } catch(error) { messageAt("workspace-error",err(error)); }
  finally { workspaceLock(false); }
});
workspaceChoice.addEventListener("change",renderWorkspaceChoice);
byId("open-workspace").addEventListener("click",()=>void openWorkspaces());
byId("composer-context").addEventListener("click",()=>void openWorkspaces());
byId("close-workspace").addEventListener("click",()=>workspaceDialog.close());
byId("open-skills").addEventListener("click",async()=> {
  skillsDialog.showModal();
  messageAt("skills-error");
  try {
    const {skills} = await json<{skills:Skill[]}>("/skills");
    const list = byId("skills-list");
    list.replaceChildren(...skills.map(skill=> {
      const section = el("section","","plan-card");
      const fields = el("dl","","plan-fields");
      for (const [name,value] of [["输入",skill.input],["时间粒度",skill.time],["空间粒度",skill.space]]) fields.append(el("dt",name),el("dd",value));
      section.append(el("h3",skill.name),fields);
      return section;
    }));
  } catch(error) { messageAt("skills-error",err(error)); }
});
byId("close-skills").addEventListener("click",()=>skillsDialog.close());
function updateGreeting() {
  const hour = Number(new Intl.DateTimeFormat("en-GB", {timeZone:"Asia/Shanghai", hour:"2-digit", hourCycle:"h23"}).format(new Date()));
  const period = hour < 5 || hour >= 18 ? "晚上好" : hour < 11 ? "上午好" : hour < 14 ? "中午好" : "下午好";
  byId("greeting").textContent = "Hi，" + period;
}

function renderModel(preference:Preference) {
  modelPreference = preference;
  const control = byId("composer-model");
  control.textContent = preference.enabled ? preference.model || "模型设置" : "本地规则";
  control.setAttribute("aria-label", "模型设置，当前 " + control.textContent);
  control.title = preference.enabled && preference.key_source === "none" ? "打开模型设置检查 API 连接" : "打开模型设置";
}
const settingsInput = (name:string) => byId<HTMLInputElement>(name);
function fillSettings(data:Preference) {
  settingsInput("model-enabled").checked = data.enabled;
  settingsInput("model-url").value = data.api_url;
  settingsInput("model-id").value = data.model;
  settingsInput("model-key").value = "";
  clearTemporaryKey = false;
  byId("model-scope-note").textContent = data.offline ? "离线模式。工作台只连接本机模型，EEG 处理与报告保存在本机。" :
    "模型处理经本地提取的任务意图。病例信息、事件、波形、计算和报告留在本机。";
  byId("baidu-preset").hidden = !data.presets.baidu;
  byId("model-key-state").textContent = data.key_source === "env" ? "使用本机 .env 中的百度千帆 Key。" :
    data.key_source === "input" ? "本次服务进程已加载临时 Key。" : "可填写 API Key。无需鉴权的本机服务可留空。";
  byId("model-choice").hidden = true;
  byId("model-choice-label").hidden = true;
  byId("model-options").replaceChildren();
}
function modelForm() {
  return {enabled:settingsInput("model-enabled").checked, api_url:settingsInput("model-url").value,
    model:settingsInput("model-id").value, api_key:settingsInput("model-key").value, clear_key:clearTemporaryKey};
}
async function showSettings(tab:"model"|"analysis") {
  byId("model-form").hidden = tab !== "model";
  byId("analysis-settings-form").hidden = tab !== "analysis";
  byId("settings-model-tab").setAttribute("aria-pressed",String(tab === "model"));
  byId("settings-analysis-tab").setAttribute("aria-pressed",String(tab === "analysis"));
  const current = session;
  if (tab !== "analysis" || !current || analysisSettingsFor === current.id) return;
  const save = byId<HTMLButtonElement>("save-analysis");
  save.disabled = true;
  messageAt("analysis-error");
  try {
    const config = current.analysis_settings || await json<object>("/analysis/defaults");
    if (!settings.open || session?.id !== current.id) return;
    fillAnalysisSettings(config);
    analysisSettingsFor = current.id;
  } catch(error) { messageAt("analysis-error",err(error)); }
  finally { save.disabled = false; }
}
async function openSettings(tab:"model"|"analysis"="model") {
  if (settings.open) return;
  settings.showModal();
  void showSettings(tab);
  messageAt("model-error");
  byId("model-status").textContent = "正在读取本地设置…";
  modelBusy(true);
  try {
    const data = await json<Preference>("/planner");
    renderModel(data);
    fillSettings(data);
    byId("model-status").textContent = "";
  } catch(error) { messageAt("model-error",err(error)); }
  finally { modelBusy(false); }
}
function modelBusy(busy:boolean) {
  settingsBusy = busy;
  for (const id of ["save-model","discover-models","qwen-preset","baidu-preset","clear-model-key"]) byId<HTMLButtonElement>(id).disabled = busy;
}
byId("model-form").addEventListener("submit",async (event)=> {
  event.preventDefault();
  if (settingsBusy) return;
  modelBusy(true);
  messageAt("model-error");
  try {
    renderModel(await json<Preference>("/planner",modelForm()));
    settings.close();
  } catch(error) { messageAt("model-error",err(error)); }
  finally { modelBusy(false); }
});
byId("discover-models").addEventListener("click",async()=> {
  if (settingsBusy || !settingsInput("model-url").reportValidity()) return;
  modelBusy(true);
  messageAt("model-error");
  const status = byId("model-status");
  status.textContent = "正在获取模型…";
  try {
    const {models} = await json<{models:string[]}>("/planner/models",modelForm());
    const list = byId<HTMLSelectElement>("model-choice");
    list.replaceChildren(new Option("选择一个模型",""),...models.map(name=>new Option(name,name)));
    list.value = models.includes(settingsInput("model-id").value) ? settingsInput("model-id").value : "";
    byId("model-options").replaceChildren(...models.map(name=>new Option(name,name)));
    list.hidden = false;
    byId("model-choice-label").hidden = false;
    status.textContent = "找到 " + models.length + " 个可用模型";
  } catch(error) { status.textContent = ""; messageAt("model-error",err(error)); }
  finally { modelBusy(false); }
});
byId("model-choice").addEventListener("change",(event)=> {
  const value = (event.target as HTMLSelectElement).value;
  if (value) settingsInput("model-id").value = value;
});
byId("baidu-preset").addEventListener("click",()=> {
  if (!modelPreference?.presets.baidu) return;
  fillSettings({...modelPreference,...modelPreference.presets.baidu,key_source:"none",enabled:true});
  byId("model-key-state").textContent = "百度预设会从本机 .env 读取 Key。";
});
byId("qwen-preset").addEventListener("click",()=> {
  if (!modelPreference) return;
  fillSettings({...modelPreference,...modelPreference.presets.qwen,key_source:"none",enabled:true});
  byId("model-key-state").textContent = "本机 Qwen 服务通常无需 API Key。";
});
byId("clear-model-key").addEventListener("click",()=> {
  clearTemporaryKey = true;
  settingsInput("model-key").value = "";
  byId("model-key-state").textContent = "保存后清除当前地址的临时 Key。预设的 .env 文件继续可用。";
});
async function saveAnalysis(config:object|null) {
  if (await update("/analysis-settings",{config},"analysis-error")) settings.close();
}
byId("analysis-settings-form").addEventListener("submit",(event)=> {
  event.preventDefault();
  try { void saveAnalysis(readAnalysisSettings()); }
  catch(error) { messageAt("analysis-error",err(error)); }
});
byId("analysis-reset").addEventListener("click",()=>void saveAnalysis(null));
byId("settings-model-tab").addEventListener("click",()=>void showSettings("model"));
byId("settings-analysis-tab").addEventListener("click",()=>void showSettings("analysis"));
settings.addEventListener("close",()=> {settingsInput("model-key").value = ""; analysisSettingsFor = undefined;});
byId("settings-close").addEventListener("click",()=>settings.close());
byId("open-settings").addEventListener("click",()=>void openSettings());
byId("composer-model").addEventListener("click",()=>void openSettings());

const narrow = matchMedia("(max-width: 760px)");
const patientsDrawer = matchMedia("(max-width: 1040px)");
function togglePatients(open:boolean) {
  document.body.classList.toggle("patients-open",open);
  byId("toggle-patients").setAttribute("aria-expanded",String(open || !patientsDrawer.matches));
}
function sidebar(open:boolean) {
  document.body.classList.toggle("sidebar-closed",!open);
  byId("toggle-sidebar").setAttribute("aria-expanded",String(open));
}
sidebar(!narrow.matches);
togglePatients(false);
narrow.addEventListener("change",()=>sidebar(!narrow.matches));
patientsDrawer.addEventListener("change",()=>togglePatients(false));
byId("toggle-sidebar").addEventListener("click",()=> { togglePatients(false); sidebar(document.body.classList.contains("sidebar-closed")); });
function openPatients() {
  if (!session?.source) {
    if (patientsDrawer.matches) togglePatients(true);
    void openWorkspaces();
    return;
  }
  if (!patientsDrawer.matches) {
    const search = byId<HTMLInputElement>("patient-search");
    (search.disabled ? byId("patient-records") : search).focus();
    return;
  }
  if (narrow.matches) sidebar(false);
  togglePatients(true);
}
byId("toggle-patients").addEventListener("click",()=> {
  if (!patientsDrawer.matches || !session?.source) { openPatients(); return; }
  const open = !document.body.classList.contains("patients-open");
  if (open) openPatients(); else togglePatients(false);
});
byId("close-patients").addEventListener("click",()=> {
  togglePatients(false);
  byId("toggle-patients").focus();
});
byId("patient-search").addEventListener("input",drawPatientList);
byId("patient-refresh").addEventListener("click",()=>void loadPatients(true));
byId("patient-workspace").addEventListener("click",()=>void openWorkspaces());
byId("patient-attach").addEventListener("click",async()=> {
  if (await update("/patients",{patient_ids:[...patientPicks]},"patient-error")) {
    togglePatients(false);
    prompt.focus();
  }
});
byId("history-search").addEventListener("input",renderHistory);
for (const control of document.querySelectorAll<HTMLButtonElement>("[data-pane]")) {
  control.addEventListener("click",()=> { if (inspector) void openPane(inspector.id,control.dataset.pane as Pane,false); });
}
byId("last-results").addEventListener("click",()=> { if (session?.last_run_id) void openPane(session.last_run_id,"chart"); });
byId("close-inspector").addEventListener("click",()=>closePane());
document.addEventListener("keydown",(event)=> {
  if (event.key !== "Escape" || picker.open || settings.open || workspaceDialog.open || skillsDialog.open) return;
  if (document.body.classList.contains("patients-open")) {
    togglePatients(false);
    byId("toggle-patients").focus();
  } else if (inspector) closePane();
});
byId("new-chat").addEventListener("click",()=>void createSession());
byId("patient-records").addEventListener("click",chooseCases);
byId("patient-inventory-report").addEventListener("click",async()=> {
  if (!session?.source) return;
  messageAt("patient-error");
  try {
    const result = await response(sessionPath(session.id) + "/inventory-report?revision=" + session.revision);
    const url = URL.createObjectURL(await result.blob());
    const link = document.createElement("a");
    link.href = url;
    const encoded = /filename\*=UTF-8''([^;]+)/i.exec(result.headers.get("Content-Disposition") || "");
    link.download = encoded ? decodeURIComponent(encoded[1]) : "患者采集资料统计复核报告.docx";
    link.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  } catch (error) { messageAt("patient-error",err(error)); }
});
byId("cases-close").addEventListener("click",()=>picker.close());
byId("case-refresh").addEventListener("click",()=>void pickerCatalog(true));
byId("case-filter").addEventListener("input",()=>drawPicker(pickerRecords()));
byId("matched-records").addEventListener("click",()=> {
  const records = pickerRecords();
  const query = byId<HTMLInputElement>("case-filter").value.trim().toLocaleLowerCase();
  const matches = matchingRecords(records,query);
  if (!query || !matches.length || matches.length > 100) return;
  picked = new Set(matches.map(record=>record.id));
  messageAt("case-error");
  drawPicker(records);
});
byId("all-records").addEventListener("click",()=> {
  picked.clear();
  byId<HTMLInputElement>("case-filter").value = "";
  drawPicker(pickerRecords());
});
byId("case-form").addEventListener("submit",async (event)=> {
  event.preventDefault();
  if (copying) return;
  const submit = byId<HTMLButtonElement>("apply-selection");
  submit.disabled = true;
  try {
    if (await update("/selection",{record_ids:[...picked]},"case-error")) {
      picker.close();
      prompt.focus();
    }
  } finally { submit.disabled = false; }
});
byId("copy-records").addEventListener("click",async()=> {
  if (copying || !session?.source || !picked.size) return;
  copying = true;
  pickerCount();
  messageAt("case-error");
  const progress = byId("case-copy-status");
  progress.textContent = "正在复制所选记录…";
  try {
    const result = await json<{files:number;folder:string}>(sessionPath(session.id) + "/copies",{revision:session.revision,record_ids:[...picked]});
    progress.textContent = `${result.files} 个文件已复制到 ${result.folder}`;
  } catch(error) { progress.textContent = ""; messageAt("case-error",err(error)); }
  finally { copying = false; pickerCount(); }
});
byId("composer").addEventListener("submit",(event)=> { event.preventDefault(); void send(prompt.value); });
prompt.addEventListener("keydown",(event)=> {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.keyCode === 229) return;
  event.preventDefault();
  if (!byId<HTMLButtonElement>("send").disabled) void send(prompt.value);
});
for (const control of document.querySelectorAll<HTMLButtonElement>("[data-example]")) {
  control.addEventListener("click",()=> {
    promptWith(example[control.dataset.example as keyof typeof example]);
  });
}
async function initialize() {
  status();
  updateGreeting();
  void json<Preference>("/planner").then(renderModel).catch(()=>{});
  void refreshWorkspaces().catch(()=>{});
  try {
    await refreshHistory();
    const previous = recalled();
    const known = history.find((item)=>item.id===previous) || history[0];
    if (known) await openSession(known.id); else await createSession();
    if (new URLSearchParams(location.search).get("settings") === "analysis") void openSettings("analysis");
  } catch(error) { messageAt("chat-error",err(error)); }
  finally { initializing = false; status(); }
}
void initialize();
