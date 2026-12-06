type Item = { id: string; subject_id: string | null; session_id: string | null; condition: string | null;
  group: string | null; source: string; format: string; side: string | null };
export type Step = { stage: string; status: string; time: string; subject_id?: string; session_id?: string; detail: { tool?: string; step?:string; finding?:string } };
type Plot = { kind: "line" | "heatmap"; title: string; x: number[]; x_unit: string; y_unit: string;
  y?: number[]; series?: { label: string; values: number[] }[]; values?: (number | null)[][] };
type Feature = { rows: { condition: string; channel: string; metric: string; band: string | null; value: number; unit: string }[];
  charts: Plot[]; warnings: string[] };
type Audit = { raw_channels: number; retained_channels: number; interpolated_channels: number; raw_duration_s: number;
  retained_duration_s: number; raw_trials: number; retained_trials: number; min_valid_trials: number; reference: string;
  warnings: string[]; channel_actions: {channel: string; action: string; reason: string}[];
  raw_signal_quality?: {channel:string; rms_uv:number|null; flat_ratio:number|null; extrema_ratio:number|null}[];
  line_noise?: {frequency_hz:number; threshold:number|null; notch_applied:boolean;
    channels: {channel:string; flagged:boolean; before_ratio:number; residual_ratio:number|null}[]};
  artifact_audit?: {scope:"analysis_channels"|"all_eeg"; tested_eeg_channels:string[]; eog_channels:string[];
    threshold_uv:number|null; widespread_fraction:number|null;
    retained_with_off_target_artifact:{trial:number;start_s:number;end_s:number;channels:{channel:string;peak_to_peak_uv:number}[]}[]};
  trial_exclusions: {trial: number; label?: string; condition?: string; reason: string; start_s?:number; end_s?:number; refinement?: {
    channel: string; start_s: number; end_s: number; peak_to_peak_uv: number; over_threshold: boolean;
  }}[] };
type Case = Item & { features: Record<string, Feature>; qc?: Audit; error?: string; skipped?: Record<string, string>;
  waveform?: {channels:string[];duration_s:number};
  fallback?: { description: string; unavailable_alternatives: Record<string, string> }; fallback_run?: { qc: Audit } };
type Bounds = [number|null,number|null][];
type Waveform = {channel:string; start_s:number; end_s:number; time_s:number[]; raw:Bounds; processed:Bounds|null };
type Stats = { comparison: [string,string]; effective_counts: Record<string,number>; available_counts: Record<string,number>;
  effective_subjects: number; metric: string|null; band: string|null; unit: string|null; test: string; effect: string;
  effect_value: number|null; effect_ci95: number[]|null; mean_difference: number|null; difference_ci95: number[]|null;
  p_value: number|null; p_adjusted?: number; multiplicity?: string; chart?: string; warning: string|null; aggregation: string; channels: string[];
  excluded_subjects: {subject_id: string; reason: string}[]; excluded_recordings: {subject_id: string; level: string; reason: string}[] };
export type Output = { records: Case[]; record_dates?: Record<string,string>; trace: Step[]; statistics?: Stats; other_statistics?: Stats[]; notes: string[]; has_statistics_chart: boolean };
const get = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const v = (id:string) => get<HTMLSelectElement>(id).value;
const toggle = (id: string, hidden: boolean) => { get(id).hidden = hidden; };
const text = (id: string, value: string) => { get(id).textContent = value; };
const url = "/api/clinical";
const visits: Record<string,string> = { pre: "治疗前", post: "治疗后", baseline:"基线", followup:"随访", admission:"入院" };
const toolNames: Record<string,string> = {
  compute_psd: "频段功率", compute_erp: "ERP", compute_timefreq_erd_ers: "ERD/ERS",
  compute_connectivity: "功能连接", compute_lateralization: "空间侧化", ingest_recording: "标准化接入",
  preprocess: "连续预处理", epoch_recording: "协议切窗", audit_epochs: "试次质控", clinical_statistics: "受试者级统计",
};
const metricNames: Record<string,string> = {
  absolute_power: "绝对功率", relative_power: "相对功率", peak_amplitude_uv: "峰值波幅",
  peak_latency_ms: "峰值潜伏期", erd_ers_percent: "ERD/ERS",
};
const stageNames: Record<string,string> = {
  ingestion: "标准化接入", plan: "指令路由", protocol: "协议解析与切窗", qc: "预处理与质控",
  validate_contract: "契约校验", compute_feature: "指标计算", fallback_protocol: "替代协议",
  fallback: "替代分析决策", aggregate_subjects: "受试者级统计聚合", review_step: "结果审查",
};
const states: Record<string,string> = { complete: "完成", checking: "检查", skipped: "跳过", warning: "需复核" };
let runId = "";
let output: Output | undefined;
let traceCount = 0;
let chart: Plot | undefined;
let waveformObserver: ResizeObserver | undefined;
let waveformRequest: AbortController | undefined;

function element(tag: string, content = "", name = "") {
  const el = document.createElement(tag);
  el.textContent = content;
  el.className = name;
  return el;
}
function note(el: HTMLElement, message: string, warning = false) {
  el.append(element("p", message, warning ? "warning" : "note"));
}
function table(headers: string[], values: (string|Node)[][]) {
  const t = document.createElement("table");
  const top = t.createTHead().insertRow();
  for (const title of headers) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = title;
    top.append(th);
  }
  const tbody = t.createTBody();
  for (const row of values) {
    const line = tbody.insertRow();
    for (const value of row) {
      const cell = line.insertCell();
      if (typeof value === "string") cell.textContent = value;
      else cell.append(value);
    }
  }
  return t;
}
function disclosure(label: string, body: Node, open = false) {
  const box = document.createElement("details");
  box.open = open;
  box.append(element("summary", label), body);
  return box;
}
function metrics(items: [string,string][]) {
  const container = element("div", "", "doc-summary");
  for (const [key, value] of items) {
    const block = element("div");
    block.append(element("span", key), element("strong", value));
    container.append(block);
  }
  return container;
}
const identity = (record: Item) => record.subject_id || ("未登记 · " + record.id.slice(0, 5));
const visit = (item: string|null, day?:string) => {
  const tag = item && day && item.endsWith("-" + day) ? item.slice(0,-day.length-1) : item;
  return tag ? visits[tag] || tag : "未标注";
};
function f(number: number|null|undefined, digits = 4) {
  if (number == null || !Number.isFinite(number)) return "未计算";
  if (number !== 0 && Math.abs(number) < 10 ** -digits) return number.toExponential(2);
  return new Intl.NumberFormat("zh-CN", {maximumFractionDigits: digits, useGrouping: false}).format(number);
}
const ci = (interval: number[]|null) => interval ? "[" + interval.map((n) => f(n)).join(", ") + "]" : "未计算";
const errorText = (error: unknown) => error instanceof Error ? error.message : "本地分析发生错误";
function choices(id: string, rows: [string,string][]) {
  get(id).replaceChildren(...rows.map(([label, key]) => new Option(label,key)));
}
async function request<T>(path: string, options?: RequestInit) {
  const response = await fetch(url + path, { ...options, credentials: "same-origin" });
  if (!response.ok) {
    const data = await response.json().catch(() => null) as { error?: string; details?: {loc: string[]; msg: string}[] }|null;
    const first = data?.details?.[0];
    throw new Error(first ? first.loc.join(".") + " · " + first.msg : data?.error || ("本地服务返回 HTTP " + response.status));
  }
  return await response.json() as T;
}
function fileUrl(name: string) { return url + "/runs/" + runId + "/files/" + name; }
export function renderTrace(steps: Step[]) {
  const root = get("trace");
  if (!traceCount) root.replaceChildren();
  if (!steps.length) root.replaceChildren(element("p","等待分析步骤。","note"));
  for (const step of steps.slice(traceCount)) {
    const time = new Date(step.time).toLocaleTimeString("zh-CN",{hour12:false});
    const key = step.detail.tool || step.detail.step;
    const tool = key ? toolNames[key] || stageNames[key] || key : "";
    const label = [time,stageNames[step.stage] || step.stage,tool,step.subject_id,step.session_id,states[step.status] || step.status]
      .filter(Boolean).join(" · ");
    root.append(disclosure(label,step.detail.finding ? element("p",step.detail.finding,"note") : element("pre",JSON.stringify(step.detail,null,2))));
  }
  traceCount = steps.length;
  text("trace-count",String(traceCount) + " 步");
}
function waveformFigure(data: Waveform, audit: Audit, width: number) {
  const frame = shape("svg", {viewBox:`0 0 ${width} 274`, role:"img", "aria-label":`${data.channel} 原始与处理后波形，横轴秒，纵轴微伏`});
  const levels = [...data.raw.flat(), ...(data.processed?.flat() || [])].filter((n): n is number=>n !== null);
  if (!levels.length) return frame;
  const min = Math.min(...levels), max = Math.max(...levels);
  const low = min === max ? min - 1 : min, high = min === max ? max + 1 : max;
  const left = 58, right = width - 22;
  const x = (time:number)=>left + (time-data.start_s) / (data.end_s-data.start_s) * (right-left);
  function trace(bounds:Bounds|null, caption:string, color:string, top:number) {
    const bottom = top + 87;
    const y = (value:number)=>bottom - (value-low) / (high-low) * (bottom-top);
    frame.append(shape("text",{x:left,y:top-8},caption));
    for (const row of audit.trial_exclusions) {
      const start = Math.max(data.start_s,row.start_s ?? Infinity), end = Math.min(data.end_s,row.end_s ?? -Infinity);
      if (end <= start) continue;
      const band = shape("rect",{x:x(start),y:top,width:x(end)-x(start),height:bottom-top,fill:"#EEDFD2"});
      band.append(shape("title",{},row.reason));
      frame.append(band);
    }
    for (const limit of [low,high]) {
      frame.append(shape("line",{x1:left,x2:right,y1:y(limit),y2:y(limit),stroke:"#D1D5DB"}),
        shape("text",{x:left-5,y:y(limit)+4,"text-anchor":"end"},f(limit,1)));
    }
    if (!bounds) {
      frame.append(shape("text",{x:(left+right)/2,y:(top+bottom)/2,"text-anchor":"middle"},"处理后未保留该导联"));
      return;
    }
    let spikes = "", midpoint = "", connected = false;
    bounds.forEach(([lo,hi],i) => {
      if (lo === null || hi === null) { connected = false; return; }
      const at = x(data.time_s[i]).toFixed(2);
      if (lo !== hi) spikes += `M${at} ${y(lo).toFixed(2)}V${y(hi).toFixed(2)}`;
      midpoint += `${connected ? "L" : "M"}${at} ${y((lo+hi)/2).toFixed(2)}`;
      connected = true;
    });
    frame.append(shape("path",{d:spikes,fill:"none",stroke:color,"stroke-opacity":0.58}),
      shape("path",{d:midpoint,fill:"none",stroke:color,"stroke-width":1.15}));
  }
  trace(data.raw,"原始波形 · µV","#424A53",25);
  trace(data.processed,"处理后波形 · µV","#1E5C70",153);
  frame.append(shape("text",{x:left,y:264},f(data.start_s,2) + " s"),
    shape("text",{x:right,y:264,"text-anchor":"end"},f(data.end_s,2) + " s"));
  return frame;
}

function waveformViewer(row: Case, audit: Audit) {
  const metadata = row.waveform;
  if (!metadata) return;
  const box = element("section","","waveform-review");
  const controls = element("div","","filter-row waveform-controls");
  const channel = document.createElement("select");
  channel.setAttribute("aria-label","波形导联");
  channel.append(...metadata.channels.map(label=>new Option(label,label)));
  channel.value = audit.line_noise?.channels.find(item=>item.flagged)?.channel || (metadata.channels.includes("C3") ? "C3" : metadata.channels[0]);
  const start = document.createElement("input");
  start.setAttribute("aria-label","波形起点（秒）");
  start.type = "number";
  start.min = "0";
  start.max = String(Math.max(0,metadata.duration_s - 0.001));
  start.step = "any";
  start.value = "0";
  const span = Math.min(10,metadata.duration_s);
  const channelLabel = element("label","导联"), timeLabel = element("label","起点（秒）");
  channelLabel.append(channel);
  timeLabel.append(start);
  const navigation = (label:string, action:()=>void)=>{
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.addEventListener("click",action);
    return button;
  };
  const plot = element("div","","waveform-plot"), status = element("p","","note waveform-status");
  status.setAttribute("aria-live","polite");
  let data: Waveform|undefined;
  let selectedReason = "";
  const draw = () => {
    if (!data || !plot.clientWidth) return;
    plot.replaceChildren(waveformFigure(data,audit,Math.max(270,plot.clientWidth)));
  };
  waveformObserver = new ResizeObserver(draw);
  waveformObserver.observe(plot);
  async function load() {
    waveformRequest?.abort();
    const controller = new AbortController();
    waveformRequest = controller;
    const position = Math.min(Math.max(0,Number(start.value) || 0),Math.max(0,metadata.duration_s - span));
    start.value = String(Number(position.toFixed(3)));
    const query = new URLSearchParams({channel:channel.value,start_s:String(position),span_s:String(Math.max(0.25,span))});
    status.textContent = "正在读取波形。";
    data = undefined;
    plot.replaceChildren();
    try {
      const result = await request<Waveform>(`/runs/${runId}/waveform/${encodeURIComponent(row.id)}?${query}`,{signal:controller.signal});
      if (controller.signal.aborted || !plot.isConnected) return;
      data = result;
      const reason = audit.channel_actions.find(item=>item.channel === channel.value)?.reason;
      status.textContent = [reason, selectedReason, "两图共用时间和振幅刻度，阴影标出剔除窗，缩小后显示峰值范围。"].filter(Boolean).join(" ");
      draw();
    } catch(error) {
      if (!controller.signal.aborted && plot.isConnected) status.textContent = errorText(error);
    }
  }
  function move(position:number) { selectedReason = ""; start.value = String(position); void load(); }
  controls.append(channelLabel,timeLabel,navigation("定位",()=>move(Number(start.value))),
    navigation("前一窗",()=>move(Number(start.value)-span)),navigation("后一窗",()=>move(Number(start.value)+span)));
  channel.addEventListener("change",()=>move(Number(start.value)));
  start.addEventListener("keydown",event=>{ if (event.key === "Enter") { event.preventDefault(); move(Number(start.value)); } });
  box.append(element("h3","波形对照"),controls,status,plot);
  return {box, load, inspect(time:number, reason:string, lead?:string) {
    if (lead && metadata.channels.includes(lead)) channel.value = lead;
    selectedReason = reason;
    start.value = String(Math.max(0,time-2));
    void load();
    controls.scrollIntoView({block:"nearest"});
  }};
}

function renderQC(row: Case) {
  const root = get("qc");
  waveformObserver?.disconnect();
  waveformRequest?.abort();
  root.replaceChildren();
  if (!row.qc) { note(root,row.error || "无法生成质控摘要。",true); return; }
  const viewer = waveformViewer(row,row.qc);
  function block(a: Audit, primary = false) {
    const box = element("div");
    box.append(metrics([
      ["有效 EEG 通道",a.retained_channels + " / " + a.raw_channels],
      ["有效试次／片段",a.retained_trials + " / " + a.raw_trials],
      ["有效／原始时长",f(a.retained_duration_s,2) + " / " + f(a.raw_duration_s,2) + " s"],
      ["插值通道",String(a.interpolated_channels)],
    ]));
    note(box,"参考 " + a.reference + "；最低有效试次 " + a.min_valid_trials + "。");
    if (primary && viewer) box.append(viewer.box);
    if (primary && !viewer) note(box,"本次结果没有波形预览，可重新运行分析生成。");
    for (const message of a.warnings) note(box,message,true);
    if (a.raw_signal_quality?.length) {
      const percent = (value:number|null) => value === null ? "—" : f(100 * value, 2) + "%";
      box.append(disclosure("原始导联幅值与平直度", table(
        ["导联","均方根（µV）","相邻变化 < 0.1 µV","处于观测极值的样本"],
        a.raw_signal_quality.map(c=>[c.channel, f(c.rms_uv, 2), percent(c.flat_ratio), percent(c.extrema_ratio)]))));
    }
    const line = a.line_noise;
    if (line?.channels.length) {
      const channelCount = line.channels.filter(c=>c.flagged).length;
      box.append(disclosure(`${f(line.frequency_hz)} Hz 工频 · ${channelCount} 条原始导联超阈`,table(
        ["导联","原始工频比","陷波后残余比","处理"],line.channels.map(c=>[
          c.channel,f(c.before_ratio,2),f(c.residual_ratio,2),a.channel_actions.find(item=>item.channel === c.channel)?.reason ||
            (c.flagged ? (c.residual_ratio === null ? "已标记" : "已标记并保留") : "保留"),
        ])),true));
    }
    if (a.channel_actions.length) box.append(disclosure("坏道明细（" + a.channel_actions.length + "）",table(
      ["导联","处理","原因"],a.channel_actions.map((c) => [c.channel,c.action === "excluded" ? "排除" : "插值",c.reason]))));
    const artifact = a.artifact_audit;
    if (artifact) {
      const threshold = artifact.threshold_uv == null ? "关闭" : artifact.threshold_uv + " µV";
      note(box, artifact.scope === "analysis_channels"
        ? `峰峰阈值 ${threshold}。分析导联 ${artifact.tested_eeg_channels.join("、")} 超阈，或至少一半有效 EEG 导联超阈时剔除。`
        : `峰峰阈值 ${threshold}。任一有效 EEG 导联超阈时剔除。`);
      if (!artifact.eog_channels.length) note(box,"本记录没有可独立核查的 EOG 导联。");
      const other = artifact.retained_with_off_target_artifact;
      if (other.length) box.append(disclosure(`保留但有非分析导联超阈（${other.length} 窗）`,table(
        ["窗","超阈导联及峰峰值","波形定位"],other.map(row=>{
          const channel = row.channels[0];
          const time = `${f(row.start_s,2)}–${f(row.end_s,2)} s`;
          const detail = row.channels.map(c=>`${c.channel} ${f(c.peak_to_peak_uv,1)} µV`).join("、");
          if (!primary || !viewer) return [String(row.trial),detail,time];
          const jump = document.createElement("button");
          jump.type = "button";
          jump.textContent = time;
          jump.addEventListener("click",()=>viewer.inspect(row.start_s,detail,channel.channel));
          return [String(row.trial),detail,jump];
        }))));
    }
    if (a.trial_exclusions.length) box.append(disclosure("试次排除明细（" + a.trial_exclusions.length + "）",table(
      ["试次","条件／标签","原因","波形定位"],a.trial_exclusions.map((r) => {
        const q = r.refinement;
        const start = q?.start_s ?? r.start_s, end = q?.end_s ?? r.end_s;
        const detail = start === undefined || end === undefined ? "—" : `${f(start,2)}–${f(end,2)} s${q ? ` · ${q.channel} ${f(q.peak_to_peak_uv,1)} µV` : ""}`;
        if (primary && viewer && start !== undefined && end !== undefined) {
          const link = document.createElement("button");
          link.type = "button";
          link.textContent = detail;
          link.addEventListener("click",()=>viewer.inspect(start,r.reason,q?.channel));
          return [String(r.trial),r.condition || r.label || "—",r.reason,link];
        }
        return [String(r.trial),r.condition || r.label || "—",r.reason,detail];
      }))));
    return box;
  }
  root.append(block(row.qc,true));
  if (viewer) void viewer.load();
  if (row.fallback_run) root.append(disclosure("替代协议质控",block(row.fallback_run.qc),true));
}
function renderStats(stats: Stats|undefined, secondary: Stats[] = []) {
  const root = get("stats-result");
  root.replaceChildren();
  if (!stats) return;
  for (const entry of [stats,...secondary]) root.append(statsBlock(entry));
}
function statsBlock(stats: Stats) {
  const root = element("section");
  const [a,b] = stats.comparison;
  root.append(element("h3","受试者级统计" + (stats.band ? " · " + stats.band : "")));
  root.append(metrics([
    ["统计单位","受试者 · n = " + stats.effective_subjects],["比较对象",b + " − " + a],
    ["有效分母",a + " " + stats.effective_counts[a] + " / " + b + " " + stats.effective_counts[b]],
  ]));
  note(root,"可测分母 " + a + " " + stats.available_counts[a] + " / " + b + " " + stats.available_counts[b]
    + "。指标 " + (metricNames[stats.metric || ""] || stats.metric || "—") + " · " + (stats.band || "—")
    + " · " + (stats.channels.join("、") || "—") + "。");
  root.append(table(["估计","值","95% CI"],[
    ["均值差 (" + (stats.unit || "—") + ")",f(stats.mean_difference),ci(stats.difference_ci95)],
    [stats.effect,f(stats.effect_value),ci(stats.effect_ci95)],["p 值 · " + stats.test,f(stats.p_value,5),"—"],
    ...(stats.multiplicity ? [[stats.multiplicity,f(stats.p_adjusted,5),"—"]] : []),
  ]));
  if (stats.warning) note(root,stats.warning,true);
  note(root,stats.aggregation);
  if (stats.chart) {
    const img = document.createElement("img");
    img.src = fileUrl(stats.chart);
    img.alt = "受试者级比较图，每个数据点代表一位受试者";
    root.append(img);
    const link = document.createElement("a");
    link.href = fileUrl(stats.chart.replace(/\.png$/, ".svg"));
    link.textContent = "下载统计图 SVG";
    root.append(link);
  }
  if (stats.excluded_subjects.length) root.append(disclosure("受试者排除明细",table(
    ["受试者","原因"],stats.excluded_subjects.map((item) => [item.subject_id,item.reason]))));
  if (stats.excluded_recordings.length) root.append(disclosure("记录排除明细",table(
    ["受试者","水平","原因"],stats.excluded_recordings.map((item) => [item.subject_id,item.level,item.reason]))));
  return root;
}
function changeChart() {
  const row = output?.records[Number(v("result-record"))];
  chart = row?.features[v("result-feature")]?.charts[Number(v("chart-choice"))];
  toggle("plot",!chart);
  if (chart) text("plot-title",chart.title);
  drawChart();
}
function changeRecord(updateRecord = true) {
  const row = output?.records[Number(v("result-record"))];
  if (!row) return;
  if (updateRecord) {
    const ordered = Object.keys(toolNames).filter((name) => Object.hasOwn(row.features,name));
    choices("result-feature",ordered.map((name) => [toolNames[name] || name,name]));
    get<HTMLSelectElement>("result-feature").disabled = !Object.keys(row.features).length;
    renderQC(row);
  }
  const feature = row.features[v("result-feature")];
  const root = get("result-notes");
  root.replaceChildren();
  for (const message of output?.notes || []) note(root,message);
  if (row.error) note(root,row.error,true);
  if (row.fallback) note(root,row.fallback.description);
  for (const [name,reason] of Object.entries(row.skipped || {})) note(root,"首选协议 · " + toolNames[name] + "：" + reason,true);
  for (const [name,reason] of Object.entries(row.fallback?.unavailable_alternatives || {})) {
    note(root,"替代协议 · " + toolNames[name] + "：" + reason,true);
  }
  for (const message of feature?.warnings || []) note(root,message,true);
  const results = get("result-table");
  results.replaceChildren();
  if (feature?.rows.length) results.append(table(["条件","导联","指标","频段","数值","单位"],feature.rows.map((r) => [
    r.condition,r.channel,metricNames[r.metric] || r.metric,r.band || "—",f(r.value),r.unit,
  ])));
  choices("chart-choice",(feature?.charts || []).map((item,i) => [item.title,String(i)]));
  toggle("chart-choice-wrap",(feature?.charts.length || 0) < 2);
  changeChart();
}
function showResult(data: Output) {
  output = data;
  choices("result-record",data.records.map((r,i) => [
    [identity(r),data.record_dates?.[r.id],visit(r.session_id,data.record_dates?.[r.id]),r.id.slice(0,8)].filter(Boolean).join(" · "),
    String(i),
  ]));
  const items = [["report.docx","下载 Word 报告"],["report.md","方法报告"],["pipeline-config.json","流程配置"],["results.json","结果 JSON"],["trace.json","执行轨迹"]];
  if (data.has_statistics_chart) items.push(["statistics.svg","统计图 SVG"]);
  get("downloads").replaceChildren(...items.map(([name,label]) => {
    const a = document.createElement("a");
    a.href = fileUrl(name);
    if (name !== "report.docx") a.download = name;
    a.textContent = label;
    return a;
  }));
  toggle("result-empty",true);
  toggle("result-content",false);
  renderTrace(data.trace);
  changeRecord();
  renderStats(data.statistics,data.other_statistics);
}

export function displayResult(id: string, data: Output) {
  runId = id;
  traceCount = 0;
  showResult(data);
}

export function resetResult() {
  waveformObserver?.disconnect();
  waveformRequest?.abort();
  output = undefined;
  chart = undefined;
  traceCount = 0;
  get("downloads").replaceChildren();
  get("qc").replaceChildren(element("p", "完成运行后可查看质控。", "note"));
  toggle("result-content", true);
  toggle("result-empty", false);
  renderTrace([]);
}
const SVG = "http://www.w3.org/2000/svg";
function shape(tag: string, attrs: Record<string,number|string>, value = "") {
  const item = document.createElementNS(SVG,tag);
  for (const [name,x] of Object.entries(attrs)) item.setAttribute(name,String(x));
  if (value) item.textContent = value;
  return item;
}
const colors = ["#1E3A5F","#A25728","#476F62","#76558E","#396B80","#825757"];
const dashes = ["","7 3","2 3","9 3 2 3","4 3","1 3"];
function heat(value: number, limit: number) {
  const tint = value < 0 ? [31,71,122] : [159,70,33];
  const scale = Math.min(Math.abs(value) / limit,1);
  return "rgb(" + tint.map((x) => Math.round(250 + (x - 250) * scale)).join(",") + ")";
}
function sampleKeys(colorsFor: string[], labels: string[], lines: boolean) {
  const key = element("div","","row");
  for (const [index,label] of labels.entries()) {
    const group = element("span");
    const mark = shape("svg",{width:22,height:12,viewBox:"0 0 22 12","aria-hidden":"true","class":"legend-swatch"});
    if (lines) mark.append(shape("line",{x1:0,y1:6,x2:20,y2:6,stroke:colorsFor[index % colorsFor.length],"stroke-width":2,"stroke-dasharray":dashes[index % dashes.length]}));
    else mark.append(shape("rect",{x:1,y:2,width:16,height:9,fill:colorsFor[index],stroke:"#BCC4CD"}));
    group.append(mark,document.createTextNode(label));
    key.append(group);
  }
  return key;
}
let previousWidth = 0;
function drawChart() {
  const root = get("chart");
  if (!chart || !chart.x.length || !root.clientWidth) { root.replaceChildren(); return; }
  const width = Math.max(root.clientWidth,295), height = 230;
  previousWidth = root.clientWidth;
  const left = 57, right = width - 18, top = 24, bottom = height - 42;
  const isHeatmap = chart.kind === "heatmap";
  const values = isHeatmap ? chart.y || [] : (chart.series || []).flatMap((line) => line.values);
  if (!values.length) return;
  const yLow = values.reduce((a,b) => Math.min(a,b)), yHigh = values.reduce((a,b) => Math.max(a,b));
  const pad = Math.max(.01,(yHigh-yLow)*.045);
  const lo = yLow - pad, hi = yHigh + pad;
  const start = chart.x[0], end = chart.x.at(-1)!;
  const x = (n: number) => left + (n-start)*(right-left)/Math.max(end-start,1e-10);
  const y = (n: number) => bottom - (n-lo)*(bottom-top)/(hi-lo);
  const frame = shape("svg",{viewBox:"0 0 " + width + " " + height,role:"img","aria-label":chart.title});
  frame.append(shape("rect",{x:left,y:top,width:right-left,height:bottom-top,fill:"#FAFBFC",stroke:"#D1D5DB"}));
  if (isHeatmap) {
    const map = chart.values || [], freqs = chart.y || [];
    const colorLimit = Math.max(10,Math.ceil(map.reduce((max,row) => row.reduce((m,n) => Math.max(m,Math.abs(n || 0)),max),0)/10)*10);
    const stride = Math.max(1,Math.ceil(chart.x.length/110));
    const cellWidth = (right-left)/chart.x.length * stride, dy = freqs.length > 1 ? Math.abs(y(freqs[1])-y(freqs[0])) : bottom-top;
    map.forEach((row,i) => {
      for (let j = 0; j < row.length; j += stride) {
        if (row[j] == null) continue;
        const l = left + j * (right-left)/chart!.x.length;
        const t = Math.max(top,y(freqs[i])-dy/2);
        frame.append(shape("rect",{x:l,y:t,width:Math.min(cellWidth + .3,right-l),
          height:Math.max(0,Math.min(bottom,y(freqs[i])+dy/2)-t),fill:heat(row[j]!,colorLimit)}));
      }
    });
    root.replaceChildren(frame,sampleKeys([-colorLimit,0,colorLimit].map((n) => heat(n,colorLimit)),
      [-colorLimit,0,colorLimit].map((n) => f(n) + "%"),false));
  } else {
    root.replaceChildren(frame,sampleKeys(colors,(chart.series || []).map((series) => series.label),true));
  }
  for (let i = 0; i <= 4; i++) {
    const vertical = lo + (hi-lo)*i/4;
    if (!isHeatmap) frame.append(shape("line",{x1:left,x2:right,y1:y(vertical),y2:y(vertical),stroke:"#E0E4E8"}));
    frame.append(shape("text",{x:left-6,y:y(vertical)+4,"text-anchor":"end"},f(vertical,1)));
    const horizontal = start+(end-start)*i/4;
    frame.append(shape("text",{x:x(horizontal),y:bottom+18,"text-anchor":i === 0 ? "start" : i === 4 ? "end" : "middle"},f(horizontal,2)));
  }
  frame.append(shape("text",{x:left,y:15},chart.y_unit),shape("text",{x:right,y:height-6,"text-anchor":"end"},chart.x_unit));
  if (start < 0 && end > 0) frame.append(shape("line",{x1:x(0),x2:x(0),y1:top,y2:bottom,stroke:"#7B8694","stroke-dasharray":"3 2"}));
  (chart.series || []).forEach((series,i) => frame.append(shape("polyline",{
    points:series.values.map((n,j) => x(chart!.x[j]).toFixed(2) + "," + y(n).toFixed(2)).join(" "),
    fill:"none",stroke:colors[i % colors.length],"stroke-width":1.6,"stroke-dasharray":dashes[i % dashes.length],
  })));
}
new ResizeObserver(() => { if (previousWidth !== get("chart").clientWidth) drawChart(); }).observe(get("chart"));

get("result-record").addEventListener("change",() => changeRecord());
get("result-feature").addEventListener("change",() => changeRecord(false));
get("chart-choice").addEventListener("change",changeChart);
