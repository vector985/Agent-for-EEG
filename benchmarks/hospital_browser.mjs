import assert from "node:assert/strict";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";
import { createHash } from "node:crypto";

const [fixturePath, evidencePath, address = "http://127.0.0.1:8780/", ...only] = process.argv.slice(2);
assert.ok(fixturePath && evidencePath, "Provide a local case manifest and evidence directory.");
const target = new URL(address);
assert.ok(target.protocol === "http:" && ["127.0.0.1", "localhost"].includes(target.hostname));
const manifestBytes = await readFile(fixturePath);
const manifestHash = createHash("sha256").update(manifestBytes).digest("hex");
const { groups } = JSON.parse(manifestBytes.toString("utf8"));
const require = createRequire(import.meta.url);
const { chromium } = require(process.env.AGENT4EEG_PLAYWRIGHT_PATH || "playwright");
const browser = await chromium.launch({ executablePath: process.env.AGENT4EEG_BROWSER_PATH });
await mkdir(evidencePath, { recursive: true });
const settingsResponse = await fetch(new URL("/api/clinical/planner", target));
if (!settingsResponse.ok) throw Error("Cannot read benchmark model configuration");
const { enabled, offline, model } = await settingsResponse.json();
await writeFile(path.join(evidencePath, "campaign.json"), JSON.stringify({
  manifestHash, enabled, offline, model, collectedAt: new Date().toISOString(),
}, null, 2));

const state = page => page.evaluate(async () => {
  const id = localStorage.getItem("agent4eeg-active-conversation");
  return (await fetch("/api/clinical/conversations/" + id)).json();
});
const stage = (page, text) => page.waitForFunction(value => {
  const messages = document.querySelectorAll(".message.user .turn-body");
  return messages[messages.length - 1]?.textContent === value
    && !document.getElementById("send").disabled;
}, text, {timeout: 45000});
const normalize = values => [...new Set(values)].sort();

async function openWorkspace(page, workspace) {
  await page.goto(target.href);
  await page.locator("#new-chat").click();
  await page.waitForFunction(() => !document.getElementById("send").disabled
    && document.getElementById("composer-context").textContent.includes("选择工作区"));
  await page.locator("#composer-context").click();
  await page.locator("#workspace-choice").selectOption("new");
  await page.locator("#workspace-directory").fill(workspace);
  await page.locator("#workspace-name").fill(path.basename(workspace));
  await page.locator("#workspace-open").click();
  await page.locator("#patient-list input").first().waitFor();
}

async function send(page, text) {
  const input = page.locator("#prompt");
  await input.fill(text);
  await input.press("Enter");
  await stage(page, text);
  return state(page);
}

async function addPatients(page, ids) {
  for (const id of ids) {
    await page.locator("#patient-list").getByRole("checkbox", { name: "选择 " + id }).check();
  }
  await page.locator("#patient-attach").click();
  await page.waitForFunction(() => !document.getElementById("send").disabled);
}

async function selectOne(page, pick) {
  await page.locator("#patient-records").click();
  await page.locator("#case-list input[type=checkbox]").first().waitFor();
  await page.locator("#all-records").click();
  await page.locator("#case-filter").fill(pick);
  await page.locator("#case-list input[type=checkbox]").first().waitFor();
  const boxes = await page.locator("#case-list input[type=checkbox]").all();
  assert.ok(boxes.length > 0);
  for (const box of boxes) await box.uncheck();
  await boxes[0].check();
  await page.locator("#apply-selection").click();
  await page.locator("#case-picker").waitFor({ state: "hidden" });
}

async function download(page, selector, evidence, caseId) {
  const [item] = await Promise.all([page.waitForEvent("download"), selector.click()]);
  const name = item.suggestedFilename();
  const folder = path.join(evidence, caseId);
  await mkdir(folder, { recursive: true });
  await item.saveAs(path.join(folder, path.basename(name)));
  return name;
}

const results = [];
try {
  for (const group of groups) for (const item of group.cases) {
    if (only.length && !only.includes(item.id)) continue;
    const page = await browser.newPage({viewport:{width:1440,height:940}, acceptDownloads:true});
    page.setDefaultTimeout(12000);
    const started = performance.now();
    const result = {id:item.id, group:group.name, prompt:item.prompt, manifestHash};
    results.push(result);
    try {
      await openWorkspace(page, group.workspace);
      if (item.patients?.length) await addPatients(page, item.patients);
      if (item.recordFilter) await selectOne(page, item.recordFilter);
      if (item.qcScope) {
        await page.locator("#open-settings").click();
        await page.locator("#settings-analysis-tab").click();
        await page.getByText("预处理与质控规则", {exact:true}).click();
        await page.locator("#artifact-scope").selectOption(item.qcScope);
        await page.locator("#save-analysis").click();
        await page.locator("#model-settings").waitFor({state:"hidden"});
      }
      if (item.mode === "inventory") {
        result.filename = await download(page, page.locator("#patient-inventory-report"), evidencePath, item.id);
        result.outcome = "downloaded";
        if (item.expected.filename) assert.match(result.filename, new RegExp(item.expected.filename));
        continue;
      }
      let current = await send(page, item.prompt);
      if (item.event) {
        assert.ok(current.draft?.blockers.length);
        result.initialBlockers = current.draft.blockers;
        const event = page.getByLabel("选择对齐事件");
        await event.selectOption(item.event);
        await page.getByRole("button",{name:"使用此事件",exact:true}).click();
        const input = page.locator("#prompt");
        await page.waitForFunction(() => !document.getElementById("send").disabled);
        current = await send(page, item.baseline || "基准窗 [-0.5, 0]，分析窗 [0, 2]");
        assert.equal(await input.inputValue(), "");
      }
      const last = current.messages.at(-1);
      result.conversationUsage = current.model_usage?.total || null;
      result.steps = current.messages.flatMap(m => (m.steps || []).map(s=>s.stage));
      result.runStarted = Boolean(current.active_run || current.last_run_id);
      result.reply = last.text;
      result.facts = last.facts || [];
      result.skill = last.skill;
      const plan = current.draft || last.plan;
      result.plan = plan ? {
        records: plan.records.length,
        patients: normalize(plan.records.map(r=>r.subject_id)),
        tools: plan.config.features,
        blockers: plan.blockers,
        candidates: plan.report_templates,
        qcOnly: plan.config.quality_only,
        routing: plan.routing,
        connectivity:plan.config.connectivity.method,
        lateralization:plan.config.lateralization.method,
      } : null;
      if (!plan) {
        result.outcome = "no_plan";
        assert.ok(!current.active_run);
        assert.ok(!item.expected.blocker, "Missing the expected clarification");
        if (item.expected.reply) assert.match([last.text, ...(last.facts || []).map(x=>x.value)].join(" "), new RegExp(item.expected.reply));
        if (item.mode === "run") throw Error("Analysis plan missing");
        continue;
      }
      if (plan.blockers.length) {
        result.outcome = "blocked";
        assert.ok(!current.active_run);
        assert.ok(!item.expected.reply, "Expected a direct response");
        if (item.mode === "run") throw Error("Expected executable plan");
        if (item.expected.blocker) assert.ok(plan.blockers.some(x=>x.field===item.expected.blocker));
        continue;
      }
      if (item.mode !== "run") throw Error("Expected a blocked or read-only request");
      if (item.expected.records !== undefined) assert.equal(plan.records.length, item.expected.records);
      if (item.expected.patients) assert.deepEqual(result.plan.patients, item.expected.patients);
      if (item.expected.tools) assert.deepEqual(result.plan.tools, item.expected.tools);
      if (item.expected.connectivity) assert.equal(result.plan.connectivity, item.expected.connectivity);
      if (item.expected.lateralization) assert.equal(result.plan.lateralization, item.expected.lateralization);
      if (!current.active_run && !plan.run_id) {
        await page.getByRole("button",{name:/^(确认并运行|运行频段功率)$/}).last().click();
      }
      const card = page.locator(".message.result").last();
      await card.waitFor({timeout:90000});
      await card.getByRole("button",{name:"报告",exact:true}).click();
      const report = page.locator('#downloads a[href$="/files/report.docx"]');
      await report.waitFor();
      const id = (await state(page)).last_run_id;
      const payload = await page.evaluate(async id => (await fetch(
        "/api/clinical/runs/"+id+"/files/results.json")).json(), id);
      result.word = payload.word_fields;
      result.trace = payload.trace.map(step=>({stage:step.stage, status:step.status, tool:step.detail?.tool}));
      result.run = {
        id, status:payload.state, completed:payload.records.length,
        timing:payload.timing_ms,
        protocol:payload.config.resolved_pipeline.protocol,
        qcConfig:payload.config.resolved_pipeline.qc,
        pairing:payload.pairing,
        dates:normalize(Object.values(payload.record_dates || {})),
        records:payload.records.map(row=>({
          patient:row.subject_id, date:payload.record_dates?.[row.id], visit:row.session_id,
          id:row.id, sha256:row.snapshot?.record_sha256,
          reference:row.snapshot?.applied_reference,
          filesRetained:!!row.qc, validSegments:row.qc?.retained_trials, segments:row.qc?.raw_trials,
          artifactScope:row.qc?.artifact_audit?.scope,
          offTargetWindows:row.qc?.artifact_audit?.retained_with_off_target_artifact?.length,
          excludedSegments:row.qc?.trial_exclusions?.length,
          excludedTrials:row.qc?.trial_exclusions?.map(x=>x.trial),
          qcExamples:row.qc?.trial_exclusions?.slice(0,2).map(x=>x.reason),
          tools:Object.keys(row.features), skipped:row.skipped, error:row.error,
          measures:Object.fromEntries(Object.entries(row.features).map(([name,feature])=>[
            name, feature.rows.map(({metric,channel,band,value,condition})=>({metric,channel,band,value,condition})),
          ])),
        })),
        stats:payload.statistics && {
          candidate:payload.statistics.candidate_subjects, effective:payload.statistics.effective_subjects,
          pairs:payload.statistics.paired_subjects, available:payload.statistics.available_counts,
          counts:payload.statistics.effective_counts, exclusions:payload.statistics.excluded_subjects,
          outcome:payload.statistics.metric, warning:payload.statistics.warning,
        },
      };
      result.filename = await download(page, report, evidencePath, item.id);
      result.outcome = "completed";
      if (item.expected.template) assert.equal(result.word.template, item.expected.template);
      if (item.expected.filename) assert.match(result.filename, new RegExp(item.expected.filename));
      if (item.expected.dates) assert.deepEqual(result.run.dates, item.expected.dates);
      if (item.expected.matched !== undefined) assert.equal(result.run.pairing?.matched_subjects, item.expected.matched);
      if (item.qcScope) {
        assert.equal(result.run.qcConfig.artifact_scope,item.qcScope);
        assert.equal(result.run.qcConfig.artifact_peak_to_peak_uv,150);
        await page.getByRole("button",{name:"质控",exact:true}).first().click();
        await page.locator("#qc").getByText(/峰峰阈值 150 µV/).first().waitFor();
      }
    } catch (error) {
      result.failure = String(error.message).split("\n").slice(0,8).join("\n");
    } finally {
      result.elapsedMs = Math.round(performance.now() - started);
      console.log(result.id, result.outcome || "error", result.failure?.split("\n")[0] || "");
      await page.close();
      await writeFile(path.join(evidencePath,"results.json"),JSON.stringify(results,null,2));
    }
  }
} finally {
  await browser.close();
}
assert.ok(results.length && only.every(id => results.some(row => row.id === id)), "Missing requested scenarios");
process.exitCode = results.some(row=>row.failure) ? 1 : 0;
