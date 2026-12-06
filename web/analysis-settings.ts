type Config = Record<string, any>;

const field = (id:string) => document.getElementById(id) as HTMLInputElement;
const value = (id:string) => field(id).value.trim();
const number = (id:string) => value(id) ? Number(value(id)) : null;
const list = (id:string) => value(id).split(/[,，、]/).map(part=>part.trim()).filter(Boolean);
const qcFields = {bandpass:"bandpass",notch_hz:"notch",reference:"reference",mastoids:"mastoids",
  bad_channel_policy:"bad-policy",flat_std_uv:"flat",line_noise_ratio:"line-ratio",
  artifact_peak_to_peak_uv:"artifact",eog_peak_to_peak_uv:"eog-artifact",artifact_scope:"artifact-scope"};
let base:Config = {};

function set(id:string, item:unknown) {
  field(id).value = Array.isArray(item) ? item.join(", ") : item == null ? "" : String(item);
}
function pair(id:string, optional=false) {
  if (optional && !value(id)) return null;
  const values = list(id).map(Number);
  if (values.length !== 2 || values.some(item=>!Number.isFinite(item))) throw new Error("区间需要两个数字，用逗号分隔。");
  return values;
}
function object(value:unknown):Config {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("请选择对象格式的分析配置 JSON。");
  return value as Config;
}
function showFields() {
  const mode = value("mode");
  const visible = {"event-fields":mode==="event_locked", "interval-fields":mode==="interval",
    "window-fields":["sliding","resting"].includes(mode), "step-wrap":mode==="sliding", "rest-wrap":mode==="resting",
    "mastoids-wrap":value("reference")==="mastoid", "stats-fields":Boolean(value("stats-design"))};
  for (const [id,show] of Object.entries(visible)) field(id).hidden = !show;
  field("stat-band").disabled = value("stat-feature")==="compute_erp";
}
function setQC(config:Config) {
  set("artifact-scope",config.artifact_scope || "analysis_channels");
  for (const [key,id] of Object.entries(qcFields)) {
    if (Object.hasOwn(config,key)) set(id,config[key]);
  }
}
export function fillAnalysisSettings(config:Config) {
  base = config;
  const protocol = config.protocol || {};
  const stats = config.statistics || {};
  setQC(config.qc || {});
  for (const [id,item] of Object.entries({mode:protocol.mode, "min-trials":protocol.min_valid_trials ?? 3,
    alignment:protocol.alignment ?? "custom", "event-label":protocol.event_labels, "analysis-window":protocol.analysis_window ?? [0,2],
    "baseline-window":protocol.baseline_window, "start-event":protocol.start_event, "end-event":protocol.end_event,
    "window-seconds":protocol.window_seconds ?? 4, "step-seconds":protocol.step_seconds ?? 4,
    "rest-condition":protocol.rest_condition ?? "unspecified", channels:config.psd?.channels || [],
    "tf-method":config.timefreq?.method ?? "stft", connectivity:config.connectivity?.method ?? "coherence",
    lateralization:config.lateralization?.method ?? "bsi", "stats-design":stats.design, "level-a":stats.levels?.[0] ?? "pre",
    "level-b":stats.levels?.[1] ?? "post", "stat-feature":stats.feature ?? "compute_psd", "stat-band":stats.band ?? "Alpha"})) set(id,item);
  for (const checkbox of document.querySelectorAll<HTMLInputElement>("#analysis-settings-form input[name=feature]")) {
    checkbox.checked = Boolean(config.features?.includes(checkbox.value));
  }
  field("fallback").checked = Boolean(config.fallback);
  set("pipeline-json",JSON.stringify(config,null,2));
  field("use-json").checked = false;
  showFields();
}
function readQC() {
  return {bandpass:pair("bandpass",true), notch_hz:number("notch"), reference:value("reference"),
    mastoids:list("mastoids"), bad_channel_policy:value("bad-policy"), flat_std_uv:number("flat"),
    line_noise_ratio:number("line-ratio"), artifact_peak_to_peak_uv:number("artifact"), eog_peak_to_peak_uv:number("eog-artifact"),
    artifact_scope:value("artifact-scope")};
}
export function readAnalysisSettings():Config {
  if (field("use-json").checked) return object(JSON.parse(value("pipeline-json")));
  const mode = value("mode"), design = value("stats-design"), feature = value("stat-feature");
  const channels = value("channels").split(/[,，、\s]+/).filter(Boolean);
  const changedChannels = JSON.stringify(channels) !== JSON.stringify(base.psd?.channels || []);
  const protocol = mode ? {...base.protocol,mode,min_valid_trials:number("min-trials")} : null;
  if (protocol && mode === "event_locked") Object.assign(protocol,{alignment:value("alignment"),event_labels:list("event-label"),
    baseline_window:pair("baseline-window",true),analysis_window:pair("analysis-window")});
  if (protocol && mode === "interval") Object.assign(protocol,{start_event:value("start-event"),end_event:value("end-event")});
  if (protocol && ["resting","sliding"].includes(mode)) Object.assign(protocol,{window_seconds:number("window-seconds"),
    step_seconds:number("step-seconds"),rest_condition:value("rest-condition")});
  return {...base,protocol,qc:readQC(),fallback:field("fallback").checked,
    features:Array.from(document.querySelectorAll<HTMLInputElement>("#analysis-settings-form input[name=feature]:checked"), item=>item.value),
    psd:{...base.psd,channels},erp:{...base.erp,channels:changedChannels ? channels : base.erp?.channels || []},
    timefreq:{...base.timefreq,channels:changedChannels ? (channels.length ? channels : ["C3","C4"]) : base.timefreq?.channels || ["C3","C4"],method:value("tf-method")},
    connectivity:{...base.connectivity,method:value("connectivity")},lateralization:{...base.lateralization,method:value("lateralization")},
    statistics:design ? {...base.statistics,design,levels:[value("level-a"),value("level-b")],feature,
      band:feature==="compute_erp" ? null : value("stat-band"),channels}:null};
}
function report(error:unknown) {
  const node = field("analysis-error");
  node.textContent = error instanceof Error ? error.message : "无法读取分析参数。";
  node.hidden = false;
}
function runSafely(action:()=>void) {
  try { action(); field("analysis-error").hidden=true; } catch(error) { report(error); }
}
for (const id of ["mode","reference","stats-design","stat-feature"]) field(id).addEventListener("change",showFields);
field("current-config").addEventListener("click",()=>runSafely(()=>set("pipeline-json",JSON.stringify(readAnalysisSettings(),null,2))));
field("export-rules").addEventListener("click",()=>runSafely(()=> {
  const href = URL.createObjectURL(new Blob([JSON.stringify(readAnalysisSettings().qc || readQC(),null,2)],{type:"application/json"}));
  const link = document.createElement("a");
  link.href = href;
  link.download = "qc-rules.json";
  link.click();
  setTimeout(()=>URL.revokeObjectURL(href),1000);
}));
for (const id of ["qc-file","config-file"]) field(id).addEventListener("change",async()=> {
  const file = field(id).files?.[0];
  if (!file) return;
  try {
    if (file.size > 128 * 1024) throw new Error("配置文件超过 128 KiB。");
    const data = object(JSON.parse(await file.text()));
    const config = object(data.resolved_pipeline || data.requested_config || data);
    if (id === "qc-file") {
      const qc = object(config.qc || config);
      if (field("use-json").checked) {
        const loaded = readAnalysisSettings();
        loaded.qc = {...loaded.qc,...qc};
        set("pipeline-json",JSON.stringify(loaded,null,2));
      }
      setQC(qc);
      showFields();
    } else {
      set("pipeline-json",JSON.stringify(config,null,2));
      field("use-json").checked = true;
    }
    field("analysis-error").hidden = true;
  } catch(error) { report(error); }
  finally { field(id).value=""; }
});
