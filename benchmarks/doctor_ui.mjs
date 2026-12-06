import assert from "node:assert/strict";
import { createRequire } from "node:module";

// Run against a dedicated local instance. All scenarios bind the synthetic workspace.
const target = new URL(process.argv[2] || "http://127.0.0.1:8780/");
if (target.protocol !== "http:" || !["127.0.0.1", "localhost"].includes(target.hostname)) {
  throw new Error("Use a loopback URL for the clinical browser benchmark.");
}
const require = createRequire(import.meta.url);
const { chromium } = require(process.env.AGENT4EEG_PLAYWRIGHT_PATH || "playwright");
(async () => {
  const browser = await chromium.launch({executablePath:process.env.AGENT4EEG_BROWSER_PATH});
  const passed=[];
  const failed=[];
  try {
    const fresh = async (page,bind=true) => {
      await page.goto(target.href);
      await page.waitForFunction(()=>!document.getElementById("send").disabled);
      await page.locator("#new-chat").click();
      await page.waitForFunction(()=>document.getElementById("composer-context").textContent.includes("选择工作区") && !document.getElementById("send").disabled);
      if (!bind) return;
      await page.locator("#composer-context").click();
      await page.locator("#workspace-choice").selectOption("demo");
      await page.locator("#workspace-open").click();
      await page.locator("#patient-list").getByRole("checkbox",{name:"选择 D05"}).waitFor();
    };
    const attach = async (page,id="D05")=>{
      await page.locator("#patient-list").getByRole("checkbox",{name:"选择 "+id}).check();
      await page.locator("#patient-attach").click();
      await page.locator("#patient-context").getByText(id,{exact:true}).waitFor();
    };
    const send = async (page,text)=>{
      const input=page.locator("#prompt");
      await input.fill(text);
      await input.press("Enter");
      await page.waitForFunction(text=>Array.from(document.querySelectorAll(".message.user .turn-body")).at(-1)?.textContent===text && !document.getElementById("send").disabled,text,{timeout:20000});
    };
    const state = page=>page.evaluate(async()=>{
      const id=localStorage.getItem("agent4eeg-active-conversation");
      return (await fetch("/api/clinical/conversations/"+id)).json();
    });
    const run = async(name,work)=>{
      const page=await browser.newPage({viewport:{width:1440,height:900}});
      page.setDefaultTimeout(8000);
      const errors=[];
      page.on("pageerror",e=>errors.push(e.message));
      try { await work(page); assert.deepEqual(errors,[]); passed.push(name); console.log("PASS "+name); }
      catch(error) { failed.push({name,error:String(error.message).split("\n").slice(0,6).join(" ")}); console.log("FAIL "+name+" "+failed.at(-1).error); }
      finally { await page.close(); }
    };
    await run("患者详情和单人盘点",async page=>{
      await fresh(page);
      await page.locator("#patient-list").getByRole("button",{name:/D05/}).click();
      assert.match(await page.locator("#patient-detail").innerText(),/治疗前[\s\S]*治疗后|治疗后[\s\S]*治疗前/);
      await attach(page);
      await send(page,"盘点全部记录");
      const current=await state(page);
      assert.deepEqual(current.patient_ids,["D05"]);
      assert.equal(current.record_ids.length,2);
      assert.equal(await page.locator(".message.user .activity-steps").count(),0);
      assert.ok(await page.locator(".message:not(.user) .activity-steps").count());
    });
    await run("打开数据范围只展示已加入患者",async page=>{
      await fresh(page);
      await attach(page);
      await page.locator("#patient-records").click();
      await page.locator("#case-list input[type=checkbox]").first().waitFor();
      const rows=await page.locator("#case-list input[type=checkbox]").count();
      assert.equal(rows,2,"数据范围内显示记录数="+rows+"，所选患者只有 2 份");
      await page.locator("#case-filter").fill("D06");
      assert.equal(await page.locator("#case-list input[type=checkbox]").count(),0);
      await page.locator("#all-records").click();
      assert.equal(await page.locator("#case-filter").inputValue(),"");
      assert.equal(await page.locator("#case-list input[type=checkbox]").count(),2);
      await page.locator("#case-list input[type=checkbox]").first().check();
      await page.locator("#copy-records").click();
      await page.locator("#case-copy-status").getByText(/1 个文件已复制/).waitFor();
    });
    await run("按筛选结果限定分析记录",async page=>{
      await fresh(page);
      await attach(page);
      await page.locator("#patient-records").click();
      await page.locator("#case-list input").first().waitFor();
      await page.locator("#case-filter").fill("治疗前");
      await page.locator("#matched-records").click();
      assert.equal(await page.locator("#case-selected").innerText(),"已选 1 份");
      await page.locator("#apply-selection").click();
      await page.locator("#case-picker").waitFor({state:"hidden"});
      const current=await state(page);
      assert.deepEqual(current.record_ids,["demo-D05-pre"]);
      assert.deepEqual(current.patient_ids,["D05"]);
    });
    await run("未绑定时给出工作区入口",async page=>{
      await fresh(page,false);
      await send(page,"查看患者记录");
      await page.locator(".message").last().getByRole("button",{name:"选择工作区",exact:true}).click();
      await page.locator("#workspace-choice").selectOption("demo");
      await page.locator("#workspace-open").click();
      await page.locator("#patient-list input").first().waitFor();
      await send(page,"我当前用了哪个工作区？");
      const current=await state(page);
      assert.equal(current.messages.at(-1).skill,"workspace");
      assert.match(current.messages.at(-1).text,/当前对话已绑定/);
    });
    await run("原样应用范围后仍保留患者边界",async page=>{
      await fresh(page);
      await attach(page);
      await page.locator("#patient-records").click();
      await page.locator("#case-list input[type=checkbox]").first().waitFor();
      await page.locator("#apply-selection").click();
      await page.locator("#case-picker").waitFor({state:"hidden"});
      await send(page,"盘点全部记录");
      const current=await state(page);
      assert.deepEqual(current.patient_ids,["D05"],"原样确认后清除了患者范围");
      assert.equal(current.record_ids.length,2);
    });
    await run("已完成分析可用医生口语找回报告",async page=>{
      await fresh(page);
      await attach(page);
      await send(page,"计算 D05 治疗前 C3 的 Alpha 频段功率");
      const current=await state(page);
      assert.ok(current.last_run_id,"明确的单份 PSD 未生成报告");
      await page.locator(".message.result").getByRole("button",{name:"报告",exact:true}).click();
      await page.locator("#report-preview h3").first().waitFor();
      await page.locator("#close-inspector").click();
      await send(page,"能给我看看刚才那份报告吗？");
      const next=(await state(page)).messages.at(-1);
      assert.equal(next.run_id,current.last_run_id,"口语追问没有找到刚生成的报告，路由到 "+next.skill);
      assert.equal(next.pane,"report");
      await page.locator("#inspector").waitFor();
      await page.locator("#report-preview h3").first().waitFor();
      await send(page,"看一下之前的图表");
      await page.locator("#plot").waitFor();
      assert.equal((await state(page)).messages.at(-1).run_id,current.last_run_id);
      await send(page,"上一轮有哪些坏道？");
      assert.ok((await state(page)).messages.at(-1).facts.some(fact=>fact.label==="坏道明细"));
    });
    await run("ERP 补参、计划确认和图表",async page=>{
      await fresh(page);
      await attach(page);
      await send(page,"分析 D05 治疗前 C3/C4 的 ERP");
      await page.route("**/messages?stream=1",async route=> {
        if (route.request().postDataJSON()?.action === "choose_event") {
          await new Promise(resolve=>setTimeout(resolve,450));
        }
        await route.continue();
      });
      await page.getByLabel("选择对齐事件").selectOption("left-task");
      await page.getByRole("button",{name:"使用此事件",exact:true}).click();
      const baseline=page.getByRole("button",{name:"填写基准窗",exact:true});
      assert.ok(await baseline.isDisabled(),"上一项补参确定前，旧计划仍允许触发下一个动作");
      await baseline.click();
      await page.locator("#prompt").press("Enter");
      const execute=page.getByRole("button",{name:"确认并运行",exact:true});
      await execute.click();
      await page.locator(".message.result").getByRole("button",{name:"图表",exact:true}).click();
      await page.locator("#inspector").waitFor();
      await page.locator("#plot").waitFor();
      assert.ok(await page.locator("#inspect-error").isHidden());
      const current=await state(page);
      assert.ok(current.last_run_id);
      assert.deepEqual(current.config.protocol.event_labels,["left-task"]);
      assert.deepEqual(current.config.protocol.baseline_window,[-0.5,0]);
      await send(page,"用连续滑窗计算同一份记录的 C3 Alpha 频段功率");
      const sliding=(await state(page)).draft.config.protocol;
      assert.equal(sliding.mode,"sliding");
      assert.deepEqual(sliding.event_labels,[]);
    });
    await run("缩小时段并修正超范围计划",async page=>{
      await fresh(page);
      await attach(page);
      await send(page,"计算 D05 治疗前前 8 秒 C3 Alpha 频段功率");
      let current=await state(page);
      assert.deepEqual(current.draft.config.protocol.recording_window_s,[0,8]);
      await send(page,"计算 D05 治疗前 2 到 80 秒 C3 Alpha 频段功率");
      await page.getByRole("button",{name:"填写记录时段"}).waitFor();
      await send(page,"改成 2 到 10 秒");
      current=await state(page);
      assert.deepEqual(current.draft.config.protocol.recording_window_s,[2,10]);
      assert.deepEqual(current.draft.blockers,[]);
    });
    await run("消息完成后断线，重试沿用请求编号",async page=>{
      await fresh(page);
      const turns=[];
      let dropCheck=false;
      await page.route("**/api/clinical/conversations/**",async route=>{
        const request=route.request();
        if (new URL(request.url()).pathname.endsWith("/messages")) {
          turns.push(request.postDataJSON().turn_id);
          if (turns.length===1) {
            await route.fetch();
            dropCheck=true;
            await route.abort();
            return;
          }
        }
        if (dropCheck && request.method()==="GET") {
          dropCheck=false;
          await route.abort();
        } else await route.continue();
      });
      const question="盘点当前患者的记录";
      await page.locator("#prompt").fill(question);
      await page.locator("#prompt").press("Enter");
      await page.locator("#chat-error").waitFor();
      assert.equal(await page.locator("#prompt").inputValue(),question);
      await page.locator("#prompt").press("Enter");
      await page.waitForFunction(()=>!document.getElementById("send").disabled);
      assert.equal(turns.length,2);
      assert.equal(turns[0],turns[1]);
      assert.ok(await page.locator("#chat-error").isHidden());
      assert.equal((await state(page)).messages.filter(m=>m.kind==="user" && m.text===question).length,1);
    });
    await run("缩窄界面后保留结果和继续输入",async page=>{
      await fresh(page);
      await attach(page);
      await send(page,"计算 D05 治疗前 C3 的 Alpha 频段功率");
      await page.locator(".message.result").getByRole("button",{name:"图表",exact:true}).click();
      for (const width of [1080,800,420]) {
        await page.setViewportSize({width,height:790});
        assert.ok(await page.locator("#inspector").isVisible());
        const promptBox=await page.locator("#prompt").boundingBox();
        assert.ok(promptBox && promptBox.width>=150 && promptBox.y>=0 && promptBox.y+promptBox.height<=790,"输入框超出 "+width+" px 可视区");
        const horizontal=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
        assert.ok(!horizontal,"页面出现横向滚动 "+width+" px");
      }
      await send(page,"现在几点？");
      await page.locator(".message.assistant").last().getByText(/北京时间/).waitFor();
      await page.locator("#toggle-patients").click();
      await page.locator("#patient-records").click();
      await page.locator("#case-list input[type=checkbox]").first().waitFor();
      const footer=await page.locator("#case-picker .picker-footer").boundingBox();
      assert.ok(footer && footer.x>=0 && footer.x+footer.width<=420,"数据范围操作栏超出窄屏视口");
    });
    await run("新对话和恢复旧对话各自保存范围",async page=>{
      await fresh(page);
      await attach(page);
      await send(page,"盘点本地数据");
      const old=await state(page);
      await page.locator("#new-chat").click();
      await page.waitForFunction(()=>document.getElementById("composer-context").textContent.includes("选择工作区"));
      assert.equal((await state(page)).source,null);
      await page.locator("#history").getByRole("button",{name:old.title,exact:true}).first().click();
      await page.locator("#patient-context").getByText("D05",{exact:true}).waitFor();
      assert.deepEqual((await state(page)).patient_ids,["D05"]);
    });
    await run("入院基线多患者问题与一人近月随访",async page=>{
      await fresh(page);
      for (const prompt of ["test","who u","你是谁"]) {
        await send(page,prompt);
        assert.match((await state(page)).messages.at(-1).text,/Agent4EEG|Test received/);
      }
      await send(page,"现在这些患者的恢复情况怎么样？相比入院时，从哪些指标可以看出？");
      const cohort=await state(page);
      assert.equal(cohort.draft?.purpose,"followup");
      assert.equal(cohort.draft?.record_ids.length,12);
      assert.match(cohort.messages.at(-1).text,/功能量表/);
      await page.getByRole("button",{name:"确认并运行",exact:true}).click();
      await page.locator(".message.result").waitFor({timeout:30000});
      const finished=await state(page);
      assert.ok(finished.last_run_id);
      assert.match(finished.messages.at(-1).text,/功能量表/);
      await attach(page,"D01");
      await send(page,"患者恢复的怎么样？近一个月");
      const individual=await state(page);
      assert.ok(individual.draft?.purpose === "followup" || individual.messages.at(-1).skill === "followup_availability");
      assert.ok(individual.messages.at(-1).facts.some(item=>item.value.includes("随访采集范围")));
    });
    await run("顶部患者入口与对话分析设置",async page=>{
      await fresh(page);
      assert.equal(await page.locator("#composer #pick-cases").count(),0);
      await page.locator("#toggle-patients").click();
      assert.equal(await page.locator("#patient-search").evaluate(node=>document.activeElement===node),true);
      await page.locator("#open-settings").click();
      await page.locator("#settings-analysis-tab").click();
      await page.getByText("预处理与质控规则",{exact:true}).click();
      await page.locator("#artifact").fill("175");
      await page.locator("#save-analysis").click();
      await page.locator("#model-settings").waitFor({state:"hidden"});
      await attach(page);
      await send(page,"分析 D05 治疗前 C3 的频段功率");
      assert.equal((await state(page)).draft?.config.qc.artifact_peak_to_peak_uv,175);
      await page.goto(new URL("/workbench",target).href);
      await page.locator("#analysis-settings-form").waitFor();
    });
  } finally { await browser.close(); }
  console.log(JSON.stringify({passed,failed}));
  process.exitCode = failed.length ? 1 : 0;
})().catch(error=>{console.error(error);process.exitCode=1});
