import json
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from threading import Event
from typing import ClassVar
from unittest.mock import patch
from uuid import uuid4

from eeg_agent.clinical.demo import demo_catalog
from eeg_agent.web import create_app


class DialogueTests(unittest.TestCase):
    origin: ClassVar[dict[str, str]] = {"Origin": "http://localhost"}

    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.directory = Path(temp.name)
        cls.data = cls.directory / "dataset"
        cls.data.mkdir()
        demo = demo_catalog(cls.directory / "seed")
        (cls.data / "case01before.bdf").write_bytes(demo[0].path.read_bytes())
        cls.workspace = cls.directory / "runs"
        cls.app = create_app(cls.workspace, cls.data)

    def setUp(self):
        self.client = self.app.test_client()
        self.api = "/api/clinical"
        self.chat = self.client.post(self.api + "/conversations", headers=self.origin)
        self.assertEqual(self.chat.status_code, 201)
        self.state = self.chat.get_json()
        self.path = self.api + "/conversations/" + self.state["id"]

    def post(self, name, code=200, **data):
        reply = self.client.post(
            self.path + name,
            headers=self.origin,
            json={"revision": self.state["revision"], **data},
        )
        self.assertEqual(reply.status_code, code, reply.get_json())
        if code < 400 and "revision" in reply.get_json():
            self.state = reply.get_json()
        return reply

    def select(self, source, subject, session="pre"):
        rows = self.client.get(self.api + "/catalog?source=" + source).get_json()[
            "records"
        ]
        row = next(
            item
            for item in rows
            if item["subject_id"] == subject and item["session_id"] == session
        )
        self.post("/selection", source=source, record_ids=[row["id"]])
        return row["id"]

    def complete(self):
        draft = self.state["draft"]
        self.post("/execute", code=202, plan_id=draft["id"])
        run = self.state["active_run"]["id"]
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            self.state = self.client.get(self.path).get_json()
            if not self.state["active_run"]:
                break
            time.sleep(0.08)
        self.assertEqual(self.state["last_run_id"], run)
        with self.client.get(self.api + f"/runs/{run}/files/results.json") as reply:
            self.assertEqual(reply.status_code, 200)
            return run, reply.get_json()

    def test_skill_release_is_checked_before_execution_and_recorded_on_result(self):
        self.select("demo", "D01")
        self.post("/messages", text="分析 D01 治疗前 C3 的频段功率")
        draft = self.state["draft"]
        release = draft["skill_snapshot"]
        registry = self.client.get(self.api + "/skills").get_json()["skills"]
        self.assertEqual(release["digest"], next(
            row["digest"] for row in registry if row["id"] == "exploration"
        ))
        self.assertEqual(draft["skill_evidence"]["outcome"], "ready")
        with patch("eeg_agent.clinical.conversations.skill_snapshot", return_value={
            **release, "version": "99.0.0",
        }):
            self.post("/execute", code=409, plan_id=draft["id"])
        self.assertIsNone(self.state["active_run"])
        _, result = self.complete()
        self.assertEqual(result["config"]["skill_snapshot"], release)
        self.assertEqual(result["skill_evidence"]["skill"], release)
        self.assertTrue(result["skill_evidence"]["completed_tools"]["compute_psd"])

    def test_invalid_tool_output_is_attributed_to_execution(self):
        self.select("demo", "D01")
        self.post("/messages", text="分析 D01 治疗前 C3 的频段功率")
        with patch.dict("eeg_agent.clinical.pipeline.FEATURE_TOOLS", {
            "compute_psd": lambda *args: {"rows": [{"value": float("nan"), "unit": "ratio"}]},
        }):
            _, result = self.complete()
        self.assertEqual(result["state"], "needs_review")
        finding, = result["skill_evidence"]["findings"]
        self.assertEqual(finding["code"], "invalid_tool_output")
        self.assertEqual(result["trace"][finding["trace_index"]]["status"], "invalid")

    def test_catalog_date_query_rejects_invalid_or_backwards_ranges(self):
        prefix = self.api + "/catalog?source=demo"
        for query in ("&date_from=2026-02-30", "&date_from=2026-12-31&date_to=2026-01-01"):
            self.assertEqual(self.client.get(prefix + query).status_code, 400)

    def test_patient_followup_requires_scope_and_reviews_each_item(self):
        self.post("/selection", source="demo", record_ids=[])
        self.post("/messages", text="回顾当前患者的康复随访。")
        self.assertIsNone(self.state["draft"])
        self.assertIn("选择一位", self.state["messages"][-1]["text"])
        self.post("/messages", text="选择患者 D01")
        self.assertEqual(self.state["messages"][-1]["skill"], "selection")
        self.assertEqual(len(self.state["record_ids"]), 2)
        self.post(
            "/messages", text="回顾当前患者的康复随访，比较治疗前后 C3/C4 的 EEG 变化。"
        )
        draft = self.state["draft"]
        self.assertEqual(draft["purpose"], "followup")
        self.assertEqual(draft["task"]["mode"], "planned")
        self.assertIsNone(self.state["active_run"])
        self.assertEqual(
            [row["id"] for row in draft["steps"]],
            [
                "ingestion",
                "protocol",
                "qc",
                "compute_psd",
                "compute_connectivity",
                "compute_lateralization",
                "aggregate_subjects",
                "report",
            ],
        )
        run_id, result = self.complete()
        checks = {row["id"]: row for row in result["workflow"]}
        self.assertEqual(checks["compute_psd"]["checked"], 2)
        self.assertEqual(checks["aggregate_subjects"]["status"], "review")
        self.assertEqual(checks["report"]["status"], "checked")
        self.assertEqual(result["statistics"]["effective_subjects"], 1)
        self.assertIsNone(result["statistics"]["p_value"])
        self.post("/messages", text="解释上次随访结果，这位患者有没有好转？")
        answer = self.state["messages"][-1]
        self.assertEqual(answer["run_id"], run_id)
        self.assertIn("结合功能量表和临床随访复核", answer["text"])
        self.post("/messages", text="把刚生成的复核单调出来")
        answer = self.state["messages"][-1]
        self.assertEqual((answer["skill"], answer["pane"], answer["run_id"]),
                         ("result_navigation", "report", run_id))
        self.post("/messages", text="上一轮剔除了几个试次？")
        answer = self.state["messages"][-1]
        self.assertEqual((answer["skill"], answer["pane"], answer["run_id"]), ("qc", "qc", run_id))
        expected = sum(r["qc"]["raw_trials"] - r["qc"]["retained_trials"] for r in result["records"])
        self.assertIn({"label": "剔除片段数", "value": expected}, answer["facts"])
        self.assertIsNone(self.state["active_run"])
        self.select("demo", "D02")
        self.assertIsNone(self.state["last_run_id"])
        self.assertIsNone(self.state["config"])

    def test_spoken_event_windows_keep_record_crop_separate(self):
        self.select("demo", "D05")
        self.post("/messages", text="分析所选记录 C3/C4 的 ERP")
        self.assertIn("event_label", {b["field"] for b in self.state["draft"]["blockers"]})
        self.post("/messages", text="left-task", action="choose_event", plan_id=self.state["draft"]["id"])
        self.post("/messages", text="用事件前 0.5 秒到事件开始作为基线，分析窗从 0 到 2 秒")
        plan = self.state["draft"]
        self.assertFalse(plan["blockers"])
        protocol = plan["config"]["protocol"]
        self.assertEqual(protocol["baseline_window"], [-0.5, 0])
        self.assertEqual(protocol["analysis_window"], [0, 2])
        self.assertEqual(protocol["event_labels"], ["left-task"])
        self.assertIsNone(protocol["recording_window_s"])

    def test_cancel_queued_and_running_conversation_analyses(self):
        from eeg_agent.clinical.pipeline import _process_record

        entered, resume = Event(), Event()
        processed = []

        def pause_first(*args):
            processed.append(args[0].id)
            entered.set()
            self.assertTrue(resume.wait(10))
            return _process_record(*args)

        def start():
            state = self.client.post(self.api + "/conversations", headers=self.origin).get_json()
            path = self.api + "/conversations/" + state["id"]
            for name, data, status in (
                ("selection", {"source": "demo", "record_ids": []}, 200),
                ("messages", {"text": "只做预处理与质控"}, 200),
            ):
                answer = self.client.post(f"{path}/{name}", headers=self.origin,
                                          json={"revision": state["revision"], **data})
                self.assertEqual(answer.status_code, status)
                state = answer.get_json()
            response = self.client.post(path + "/execute", headers=self.origin,
                                        json={"revision": state["revision"], "plan_id": state["draft"]["id"]})
            self.assertEqual(response.status_code, 202)
            return path, response.get_json()

        def stop(path, state):
            response = self.client.post(path + "/cancel", headers=self.origin,
                                        json={"revision": state["revision"]})
            self.assertTrue(response.get_json()["accepted"])
            return f"{self.api}/runs/{state['active_run']['id']}"

        with patch("eeg_agent.clinical.pipeline._process_record", side_effect=pause_first):
            try:
                running_path, running = start()
                self.assertTrue(entered.wait(3))
                queued_path, queued = start()
                queued_url = stop(queued_path, queued)
                self.assertEqual(self.client.get(queued_url).get_json()["state"], "cancelled")
                run_url = stop(running_path, running)
                self.assertTrue(self.client.get(run_url).get_json()["cancel_requested"])
            finally:
                resume.set()
            until = time.monotonic() + 8
            while time.monotonic() < until:
                if self.client.get(run_url).get_json()["state"] == "cancelled":
                    break
                time.sleep(.05)
            self.assertEqual(self.client.get(run_url).get_json()["state"], "cancelled")
        self.assertEqual(len(processed), 1)
        self.assertEqual(self.client.get(run_url + "/files/report.docx").status_code, 404)
        self.assertIsNone(self.client.get(running_path).get_json()["active_run"])

    def test_recovery_questions_use_cohort_admission_and_dated_pairing(self):
        self.post("/selection", source="demo", record_ids=[])
        self.post("/messages", text="现在这些患者的恢复情况怎么样？相比入院时，从哪些指标可以看出？")
        plan = self.state["draft"]
        self.assertEqual(plan["purpose"], "followup")
        self.assertEqual(len(plan["record_ids"]), 12)
        self.assertFalse(plan["blockers"])
        self.assertIn("功能量表", self.state["messages"][-1]["text"])
        self.post("/patients", patient_ids=["D01"])
        with patch("eeg_agent.clinical.followup.datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 5)
            self.post("/messages", text="患者恢复的怎么样？近一个月")
        plan = self.state["draft"]
        self.assertEqual(len(plan["record_ids"]), 2)
        self.assertTrue(any("2026-11-06 至 2026-12-05" in note for note in plan["notes"]))
        self.assertIsNone(self.state["active_run"])
        self.post("/selection", source="real", record_ids=[])
        self.post("/messages", text="相比入院时患者恢复得怎么样？")
        self.assertIsNone(self.state["draft"])
        reason = self.state["messages"][-1]
        self.assertEqual(reason["skill"], "followup_availability")
        self.assertIn("缺少已登记的入院基线", str(reason["facts"]))

    def test_analysis_settings_apply_to_subsequent_chat_plans(self):
        self.select("demo", "D01")
        self.post("/messages", text="分析 D01 治疗前 C3 的频段功率")
        self.assertIsNotNone(self.state["draft"])
        config = self.client.get(self.api + "/analysis/defaults").get_json()
        config["qc"]["artifact_peak_to_peak_uv"] = 175
        self.post("/analysis-settings", config=config)
        self.assertIsNone(self.state["draft"])
        self.post("/messages", text="分析 D01 治疗前 C3 的频段功率")
        self.assertEqual(self.state["draft"]["config"]["qc"]["artifact_peak_to_peak_uv"], 175)
        self.post("/analysis-settings", config=None)
        self.assertIsNone(self.state["analysis_settings"])

    def test_missing_visit_then_frequency_fallback_and_inherited_plan(self):
        record = self.select("real", "S01")
        self.post("/messages", text="对比 S01 治疗前后的 C3/C4 Alpha/Beta ERD")
        draft = self.state["draft"]
        self.assertIn("visits", [item["field"] for item in draft["blockers"]])
        self.post("/execute", code=400, plan_id=draft["id"])
        self.assertFalse(self.state["active_run"])
        self.post(
            "/messages", text="改为频段功率", action="use_psd", plan_id=draft["id"]
        )
        self.assertFalse(self.state["draft"]["blockers"])
        self.assertEqual(self.state["draft"]["config"]["psd"]["channels"], ["C3", "C4"])
        run, result = self.complete()
        first = result["config"]
        self.assertIsNone(first["resolved_pipeline"]["statistics"])
        self.assertEqual(first["conversation"]["id"], self.state["id"])
        for _ in range(2):
            self.state = self.client.get(self.path).get_json()
        self.assertEqual(
            sum(item["kind"] == "result" for item in self.state["messages"]), 1
        )
        self.post("/messages", text="只看 C3，质控阈值改为 120 µV")
        self.assertEqual(self.state["record_ids"], [record])
        self.assertEqual(
            self.state["draft"]["config"]["psd"]["bands"], ["Alpha", "Beta"]
        )
        self.assertEqual(
            self.state["draft"]["config"]["qc"]["artifact_peak_to_peak_uv"], 120
        )
        following, result = self.complete()
        self.assertEqual(result["config"]["conversation"]["parent_run_id"], run)
        self.assertEqual(
            result["config"]["resolved_pipeline"]["psd"]["channels"], ["C3"]
        )
        self.post("/messages", text="质控剔除了什么？")
        self.assertEqual(self.state["messages"][-1]["run_id"], following)
        self.assertEqual(self.state["messages"][-1]["pane"], "qc")
        reloaded = (
            create_app(self.workspace, self.data)
            .test_client()
            .get(self.path)
            .get_json()
        )
        self.assertEqual(reloaded["last_run_id"], following)
        self.assertEqual(reloaded["record_ids"], [record])

    def test_event_and_baseline_clarification_uses_frozen_configuration(self):
        record = self.select("demo", "D01")
        self.post("/messages", text="看 C3/C4 的 ERP")
        draft = self.state["draft"]
        needs = {part["field"]: part for part in draft["blockers"]}
        self.assertIn("baseline_window", needs)
        self.assertIn("left-task", needs["event_label"]["options"])
        self.post(
            "/messages", text="left-task", action="choose_event", plan_id=draft["id"]
        )
        self.assertEqual(
            [item["field"] for item in self.state["draft"]["blockers"]],
            ["baseline_window"],
        )
        self.post("/messages", text="-0.5, 0")
        self.assertFalse(self.state["draft"]["blockers"])
        approved = self.state["draft"]["config"]
        frozen, data = self.complete()
        result = data["config"]
        self.assertEqual(result["resolved_pipeline"], approved)
        self.assertIn("C3/C4", result["instruction"])
        self.assertEqual(data["records"][0]["id"], record)
        with self.client.get(self.api + f"/runs/{frozen}/files/report.md") as report:
            self.assertEqual(report.status_code, 200)
        self.assertIn("compute_erp", data["records"][0]["features"])
        self.assertNotIn("data_uv", json.dumps(data["trace"]))

    def test_invalid_revision_and_subject_change_do_not_mix_records(self):
        self.select("demo", "D01")
        previous = self.state["revision"]
        self.post("/messages", text="对比 D02 治疗前和治疗后的 C3/C4 频段功率")
        self.assertEqual(
            {row["subject_id"] for row in self.state["draft"]["records"]}, {"D02"}
        )
        self.assertEqual(
            self.state["draft"]["config"]["statistics"]["design"], "paired_visit"
        )
        stale = self.client.post(
            self.path + "/execute",
            headers=self.origin,
            json={"revision": previous, "plan_id": self.state["draft"]["id"]},
        )
        self.assertEqual(stale.status_code, 409)
        blocked = self.client.post(
            self.path + "/execute",
            json={
                "revision": self.state["revision"],
                "plan_id": self.state["draft"]["id"],
            },
        )
        self.assertEqual(blocked.status_code, 403)
        previous_plan = self.state["draft"]["id"]
        previous_records = self.state["record_ids"]
        self.post("/messages", text="检查 D99 的 PSD")
        self.assertIn("找不到 D99", self.state["messages"][-1]["text"])
        self.assertEqual(self.state["record_ids"], previous_records)
        self.assertIsNone(self.state["draft"])
        self.post("/execute", code=409, plan_id=previous_plan)

    def test_catalog_coverage_and_batch_do_not_require_record_selection(self):
        self.post("/selection", source="demo", record_ids=[])
        self.post("/messages", text="盘点本地数据，按访视和组别汇总可用记录。")
        reply = self.state["messages"][-1]
        self.assertTrue(reply["catalog"])
        self.assertEqual(reply["kind"], "status")
        self.assertEqual(reply["text"], "")
        self.assertIn({"label": "EEG 记录数", "value": 12}, reply["facts"])
        self.assertNotIn(
            "访视配对完整的受试者数", [row["label"] for row in reply["facts"]]
        )
        self.assertEqual(self.state["record_ids"], [])
        self.post("/messages", text="检查全部记录的访视覆盖")
        self.assertIn(
            {"label": "访视配对完整的受试者数", "value": 6},
            self.state["messages"][-1]["facts"],
        )
        self.post("/messages", text="批量计算 C3/C4 Alpha 的频段功率")
        self.assertFalse(self.state["draft"]["blockers"])
        self.assertEqual(len(self.state["draft"]["record_ids"]), 12)

    def test_conversation_workspace_and_saved_configuration_are_isolated(self):
        first = self.client.get(self.path + "/catalog").get_json()["records"]
        self.assertEqual([row["subject_id"] for row in first], ["S01"])
        response = self.client.post(self.api + "/conversations", headers=self.origin, json={"source": None})
        self.assertEqual(response.status_code, 201)
        second = response.get_json()
        first_path = self.path
        self.state = second
        self.path = self.api + "/conversations/" + second["id"]
        self.assertIsNone(second["source"])
        self.assertEqual(self.client.get(self.path + "/catalog").status_code, 400)
        self.post("/messages", text="今天周几？")
        self.assertEqual(self.state["messages"][-1]["skill"], "utility")
        self.post("/messages", text="盘点本地数据")
        self.assertIn("选择工作区", self.state["messages"][-1]["text"])
        self.post("/selection", source="demo", record_ids=[])
        self.assertEqual(self.client.get(self.path + "/catalog?revision=1").status_code, 409)

        rows = self.client.get(self.path + "/catalog?source=real&refresh=1").get_json()["records"]
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(row["subject_id"].startswith("D") for row in rows))
        self.post("/selection", code=400, record_ids=[first[0]["id"]])
        self.post("/messages", text="选择患者 S01")
        self.assertIn("找不到", self.state["messages"][-1]["text"])
        self.post("/messages", text="分析 D01 治疗前 C3 的 Alpha 频段功率")
        old_plan = self.state["draft"]
        self.assertEqual(old_plan["config"]["psd"]["channels"], ["C3"])

        self.client = create_app(self.workspace, self.data).test_client()
        self.state = self.client.get(self.path).get_json()
        self.post("/messages", text="按刚才的配置再跑一次")
        repeated = self.state["draft"]
        self.assertEqual(repeated["record_ids"], old_plan["record_ids"])
        self.assertEqual(repeated["config"], old_plan["config"])
        self.assertIsNone(self.state["active_run"])
        self.post("/selection", source="real", record_ids=[])
        self.post("/execute", code=409, plan_id=repeated["id"])
        self.post("/messages", text="按刚才的配置再跑一次")
        self.assertIn("没有可沿用", self.state["messages"][-1]["text"])
        self.assertEqual(self.client.get(first_path + "/catalog").get_json()["records"], first)

    def test_model_usage_tracks_cache_and_survives_reopening_a_conversation(self):
        with tempfile.TemporaryDirectory(dir=self.directory) as temp:
            root = Path(temp)
            planner = ("http://127.0.0.1:18521/v1", "fixture")
            self.client = create_app(root, self.data, planner, offline=True).test_client()
            self.state = self.client.post(self.api + "/conversations", headers=self.origin, json={"source": "demo"}).get_json()
            self.path = self.api + "/conversations/" + self.state["id"]

            def provider(_connection, endpoint, data):
                self.assertEqual(endpoint, "/chat/completions")
                self.assertIs(data["cache_prompt"], True)
                payload = json.dumps(data, ensure_ascii=False)
                self.assertNotIn("D01", payload)
                self.assertNotIn("上一轮", payload)
                return {
                    "choices": [{"message": {"content": '{"route":"compute_connectivity"}'}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 110}},
                    "timings": {"predicted_n": 20, "predicted_ms": 400},
                }

            with patch("eeg_agent.clinical.model_planner._provider_json", side_effect=provider) as transport:
                self.post("/messages", text="分析 D01 治疗前两路信号是否一起波动")
                self.assertEqual(self.state["model_usage"]["last"], {
                    "calls": 1, "counted_calls": 1, "input_tokens": 120, "output_tokens": 20,
                    "cached_tokens": 110, "tokens_per_second": 50.0,
                })
                self.post("/messages", text="今天周几？")
                self.assertEqual(self.state["model_usage"]["last"]["calls"], 0)
                transport.assert_called_once()
            self.client = create_app(root, self.data, planner, offline=True).test_client()
            restored = self.client.get(self.path).get_json()
            self.assertEqual(restored["model_usage"]["total"]["input_tokens"], 120)
            self.assertEqual(restored["model_usage"]["total"]["output_tokens"], 20)

    def test_patient_roster_details_and_chat_attachment_are_scoped_and_local(self):
        with tempfile.TemporaryDirectory(dir=self.directory) as temp:
            root = Path(temp)
            data = root / "patients"
            fixtures = (
                ("P001_样例甲", "2026-11-01", "case01before.bdf"),
                ("P002_样例甲", "2026-11-02", "case02before.bdf"),
                ("样例乙", "2026-11-03", "first.bdf"),
                ("样例乙", "2026-11-04", "second.bdf"),
            )
            for folder, date, file in fixtures:
                destination = data / folder / date / file
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes((self.data / "case01before.bdf").read_bytes())
            planner = ("http://127.0.0.1:18521/v1", "fixture")
            self.client = create_app(root / "workspace", data, planner, offline=True).test_client()
            self.state = self.client.post(self.api + "/conversations", headers=self.origin).get_json()
            self.path = self.api + "/conversations/" + self.state["id"]
            catalog = self.client.get(self.path + "/catalog").get_json()
            rows = {row["id"]: row for row in catalog["patients"]}
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows["P001"]["name"], rows["P002"]["name"])
            self.assertEqual(rows["P002"]["records"][0]["date"], "2026-11-02")
            inferred = next(row for row in rows.values() if row["name"] == "样例乙")
            self.assertIsNone(inferred["registered_id"])
            self.assertEqual(len(inferred["records"]), 2)
            self.assertNotIn("patient_name", catalog["records"][0])
            self.assertNotIn("patients", self.client.get(self.api + "/catalog").get_json())
            self.post("/patients", code=400, patient_ids=["D01"])
            self.post("/patients", patient_ids=["P001"])
            self.assertEqual(len(self.state["record_ids"]), 1)

            def provider(_connection, _endpoint, payload):
                self.assertNotIn("样例甲", json.dumps(payload, ensure_ascii=False))
                self.assertNotIn("P001", json.dumps(payload, ensure_ascii=False))
                return {"choices": [{"message": {"content": "{}"}}]}

            with patch("eeg_agent.clinical.model_planner._provider_json", side_effect=provider) as transport:
                self.post("/messages", text="盘点全部记录")
                transport.assert_called_once()
                self.assertIn({"label": "EEG 记录数", "value": 1}, self.state["messages"][-1]["facts"])
            self.post("/messages", text="分析 P001 治疗前 C3 的 Alpha 频段功率")
            self.assertEqual(self.state["draft"]["config"]["psd"]["channels"], ["C3"])
            self.assertEqual(self.state["draft"]["blockers"], [])
            self.post("/patients", patient_ids=["P001", inferred["id"]])
            self.assertEqual(len(self.state["record_ids"]), 3)
            self.assertEqual(self.client.get(self.path).get_json()["patient_ids"], ["P001", inferred["id"]])
            self.post("/selection", source="demo", record_ids=[])
            self.assertEqual(self.state["patient_ids"], [])

    def test_stream_reports_real_model_step_before_reply_and_replays_safely(self):
        with tempfile.TemporaryDirectory(dir=self.directory) as temp:
            root = Path(temp)
            planner = ("http://127.0.0.1:18521/v1", "fixture")
            self.client = create_app(root, self.data, planner, offline=True).test_client()
            self.state = self.client.post(self.api + "/conversations", headers=self.origin, json={"source": "demo"}).get_json()
            self.path = self.api + "/conversations/" + self.state["id"]
            let_model_finish = Event()
            body = {"revision": self.state["revision"], "text": "盘点本地数据", "turn_id": str(uuid4())}

            def provider(_connection, _endpoint, _data):
                self.assertTrue(let_model_finish.wait(10))
                return {"choices": [{"message": {"content": '{"text":"{{records}}"}'}}]}

            with patch("eeg_agent.clinical.model_planner._provider_json", side_effect=provider) as transport:
                with self.client.post(self.path + "/messages?stream=1", headers=self.origin, json=body, buffered=False) as reply:
                    self.assertEqual(reply.status_code, 200)
                    events = iter(reply.response)
                    try:
                        for event in events:
                            stage = json.loads(event)
                            self.assertEqual(stage["type"], "stage")
                            if stage["stage"] == "model_reply":
                                break
                        self.assertEqual(stage["stage"], "model_reply")
                    finally:
                        let_model_finish.set()
                    finished = json.loads(next(events))
                    self.assertEqual(finished["type"], "complete")
                    user, assistant = finished["state"]["messages"]
                    self.assertNotIn("steps", user)
                    self.assertTrue(assistant["agent"])
                    self.assertEqual(assistant["steps"][-1]["stage"], "model_reply")
                    self.assertNotIn("request_digest", user)
                duplicate = self.client.post(self.path + "/messages", headers=self.origin, json=body)
                self.assertEqual(duplicate.get_json(), finished["state"])
                transport.assert_called_once()

    def test_quick_questions_reply_without_progress_events(self):
        for prompt, expected in (
            ("test", "Test received"),
            ("who u", "Agent4EEG"),
            ("你是谁", "本地脑电分析助手"),
            ("现在几点？", "北京时间"),
        ):
            with self.subTest(prompt=prompt):
                with self.client.post(
                    self.path + "/messages?stream=1", headers=self.origin,
                    json={"revision": self.state["revision"], "text": prompt},
                ) as response:
                    events = [json.loads(line) for line in response.get_data().splitlines()]
                self.assertEqual([event["type"] for event in events], ["complete"])
                self.state = events[0]["state"]
                user, agent = self.state["messages"][-2:]
                self.assertNotIn("steps", user)
                self.assertNotIn("steps", agent)
                self.assertIn(expected, agent["text"])
                self.assertEqual(self.state["model_usage"]["last"]["calls"], 0)

    def test_existing_user_steps_are_displayed_with_the_associated_agent_reply(self):
        path = self.workspace / "clinical" / "conversations" / self.state["id"] / "conversation.json"
        route = {"stage": "route", "label": "识别任务", "elapsed_ms": 0}
        tool = {"stage": "catalog", "label": "读取当前目录", "elapsed_ms": 1}
        self.state["messages"] = [
            {"id": "1", "kind": "user", "text": "盘点目录", "steps": [route, tool]},
            {"id": "2", "kind": "status", "text": "目录已读取。"},
            {"id": "3", "kind": "user", "text": "现在几点", "steps": [route]},
            {"id": "4", "kind": "assistant", "text": "北京时间。"},
        ]
        path.write_text(json.dumps(self.state), encoding="utf-8")
        rows = self.client.get(self.path).get_json()["messages"]
        self.assertNotIn("steps", rows[0])
        self.assertEqual(rows[1]["steps"], [route, tool])
        self.assertTrue(rows[1]["agent"])
        self.assertNotIn("steps", rows[2])
        self.assertNotIn("steps", rows[3])

    def test_record_picker_and_copy_respect_attached_patient_boundary(self):
        self.post("/selection", source="demo", record_ids=[])
        self.post("/patients", patient_ids=["D05"])
        originals = self.state["record_ids"]
        self.post("/messages", text="分析 D05 治疗前 C3 的频段功率")
        draft_id = self.state["draft"]["id"]
        self.post("/selection", record_ids=self.state["record_ids"])
        self.assertEqual(self.state["draft"]["id"], draft_id)
        self.assertEqual(self.state["patient_ids"], ["D05"])
        foreign = next(row["id"] for row in self.client.get(self.path + "/catalog").get_json()["records"]
                       if row["subject_id"] == "D06")
        self.post("/selection", code=400, record_ids=[foreign])
        self.post("/copies", code=400, record_ids=[foreign])
        self.post("/selection", record_ids=[])
        self.post("/messages", text="分析所有记录的频段功率")
        self.assertCountEqual(self.state["draft"]["record_ids"], originals)

    def test_colloquial_report_navigation_opens_only_a_completed_conversation_result(self):
        self.select("demo", "D05")
        question = "能给我看看刚才那份报告吗？"
        self.post("/messages", text=question)
        self.assertNotIn("run_id", self.state["messages"][-1])
        self.post("/messages", text="分析 D05 治疗前 C3 的频段功率")
        run_id, _ = self.complete()
        with patch("eeg_agent.clinical.model_planner._provider_json") as model:
            self.post("/messages", text=question)
            model.assert_not_called()
        reply = self.state["messages"][-1]
        self.assertEqual((reply["run_id"], reply["pane"], reply["auto_open"]), (run_id, "report", True))

    def test_managed_copy_and_analysis_preserve_original_and_resolve_after_restart(self):
        self.select("real", "S01")
        original = self.data / "case01before.bdf"
        before = original.read_bytes()
        copied = self.post("/copies", code=201, record_ids=self.state["record_ids"]).get_json()
        self.assertEqual((self.data / copied["folder"] / original.name).read_bytes(), before)
        catalog = self.client.get(self.path + "/catalog?refresh=1").get_json()
        self.assertEqual(len(catalog["records"]), 1)
        self.post("/messages", text="分析 S01 治疗前 C3 的 Alpha 频段功率")
        run, _ = self.complete()
        self.assertTrue((self.data / "EEGAGENT" / "runs" / run / "report.md").is_file())
        self.assertFalse((self.workspace / "clinical" / run).exists())
        self.assertEqual(original.read_bytes(), before)
        self.client = create_app(self.workspace, self.data).test_client()
        with self.client.get(self.api + f"/runs/{run}/files/report.md") as report:
            self.assertEqual(report.status_code, 200)
        self.assertEqual(self.client.get(self.api + "/workspaces").get_json()["workspaces"][0]["path"], str(self.data))
        self.assertEqual(self.client.post(self.api + "/workspaces/real/permission", headers=self.origin, json={}).status_code, 404)

    def test_catalog_reply_is_generated_and_fact_values_stay_local(self):
        settings = self.api + "/planner"
        self.client.post(
            settings,
            headers=self.origin,
            json={"api_url": "http://127.0.0.1:18521/v1", "model": "fixture"},
        )

        def provider(_connection, _endpoint, data):
            fields = json.loads(data["messages"][1]["content"])["placeholders"]
            self.assertEqual(
                set(fields), {"{{records}}", "{{subjects}}", "{{visits}}", "{{groups}}"}
            )
            self.assertNotIn("治疗前 6 份", json.dumps(data, ensure_ascii=False))
            self.assertNotIn("姓名张三", json.dumps(data, ensure_ascii=False))
            content = {
                "text": "访视分布为{{visits}}，分组分布为{{groups}}。共{{records}}份记录，涉及{{subjects}}名受试者。"
            }
            return {"choices": [{"message": {"content": json.dumps(content)}}]}

        try:
            self.post("/selection", source="demo", record_ids=[])
            with patch(
                "eeg_agent.clinical.model_planner._provider_json", side_effect=provider
            ) as transport:
                self.post("/messages", text="盘点目录，姓名张三")
                reply = self.state["messages"][-1]
                self.assertEqual(reply["origin"], "model")
                self.assertIn("共12份记录，涉及6名受试者", reply["text"])
                self.assertIn("治疗前 6 份", reply["text"])
                self.assertEqual(transport.call_count, 1)
            invalid = {
                "choices": [{"message": {"content": '{"text":"有 999 份记录。"}'}}]
            }
            with patch(
                "eeg_agent.clinical.model_planner._provider_json", return_value=invalid
            ):
                self.post("/messages", text="再盘点一次目录")
                reply = self.state["messages"][-1]
                self.assertEqual(reply["kind"], "status")
                self.assertEqual(reply["text"], "")
                self.assertIn({"label": "EEG 记录数", "value": 12}, reply["facts"])
        finally:
            self.client.post(settings, headers=self.origin, json={"enabled": True})

    def test_offline_model_is_loopback_only_and_cannot_invent_a_tool(self):
        with tempfile.TemporaryDirectory(dir=self.directory) as temp:
            root = Path(temp)
            clinical = root / "clinical"
            clinical.mkdir()
            (clinical / "planner-offline.json").write_text(
                '{"api_url":"http://127.0.0.1:18522/v1","model":"old-model"}'
            )
            self.client = create_app(
                root, self.data, ("http://localhost:18521/v1", "fixture"), offline=True
            ).test_client()
            self.state = self.client.post(
                self.api + "/conversations", headers=self.origin
            ).get_json()
            self.path = self.api + "/conversations/" + self.state["id"]
            settings = self.api + "/planner"
            stored = self.client.get(settings).get_json()
            self.assertTrue(stored["offline"])
            self.assertEqual(stored["key_source"], "none")
            self.assertEqual(stored["api_url"], "http://127.0.0.1:18521/v1")
            self.assertEqual(stored["model"], "fixture")
            self.assertNotIn("baidu", stored["presets"])
            external = {
                "api_url": "https://qianfan.baidubce.com/v1",
                "model": "fixture",
            }
            with self.client.get("/") as page:
                self.assertNotIn("https://", page.headers["Content-Security-Policy"])
            self.assertEqual(self.client.get("/api/providers").get_json(), {})
            self.post("/selection", source="demo", record_ids=[])
            with patch("eeg_agent.clinical.model_planner._provider_json") as transport:
                for suffix in ("", "/models"):
                    reply = self.client.post(
                        settings + suffix, headers=self.origin, json=external
                    )
                    self.assertEqual(reply.status_code, 400)
                self.post("/messages", text="分析 D01 治疗前 C3/C4 的频段功率")
                transport.assert_not_called()

            def provider(connection, endpoint, data):
                self.assertEqual(
                    connection.preference.api_url, "http://127.0.0.1:18521/v1"
                )
                self.assertEqual(endpoint, "/chat/completions")
                schema = data["response_format"]["json_schema"]["schema"]
                self.assertNotIn("compute_erp", schema["properties"]["route"]["enum"])
                return {
                    "choices": [{"message": {"content": '{"route":"compute_erp"}'}}]
                }

            reply = self.client.post(self.api + "/conversations", headers=self.origin)
            self.state = reply.get_json()
            self.path = self.api + "/conversations/" + self.state["id"]
            self.post("/selection", source="demo", record_ids=[])
            with patch(
                "eeg_agent.clinical.model_planner._provider_json", side_effect=provider
            ):
                self.post("/messages", text="分析 D01 治疗前两路信号是否一起波动")
                self.assertIsNone(self.state["draft"])
                self.assertIsNone(self.state["active_run"])
                self.assertEqual(self.state["messages"][-1]["skill"], "clarify")

    def test_configured_model_receives_only_canonical_intent_and_plans_locally(self):
        with tempfile.TemporaryDirectory(dir=self.directory) as temp:
            path = Path(temp)
            env = path / ".env"
            env.write_text(
                "baidu_api_key=test-baidu-key\nauthor_api_key=other-key\n",
                encoding="utf-8",
            )
            self.client = create_app(
                path / "runs", self.data, planner_env=env
            ).test_client()
            self.state = self.client.post(
                self.api + "/conversations", headers=self.origin
            ).get_json()
            self.path = self.api + "/conversations/" + self.state["id"]
            settings = self.api + "/planner"
            reply = self.client.get(settings)
            preset = reply.get_json()
            self.assertEqual(preset["key_source"], "env")
            self.assertNotIn(b"test-baidu-key", reply.data)
            form = {
                "enabled": True,
                "api_url": "https://compatible.example/v1/chat/completions",
                "api_key": "manual-test-key",
                "model": "example-model",
            }
            self.assertEqual(self.client.post(settings, json=form).status_code, 403)
            reply = self.client.post(settings, json=form, headers=self.origin)
            self.assertEqual(reply.status_code, 200)
            self.assertEqual(reply.get_json()["key_source"], "input")
            self.assertNotIn(b"manual-test-key", reply.data)
            self.assertNotIn(
                "manual-test-key", (path / "runs/clinical/planner.json").read_text()
            )

            def provider(connection, endpoint, data=None):
                self.assertEqual(connection.key, "manual-test-key")
                self.assertEqual(
                    connection.preference.api_url, "https://compatible.example/v1"
                )
                if endpoint == "/models":
                    return {
                        "data": [{"id": "example-model"}, {"id": "manual-test-key"}]
                    }
                self.assertEqual(endpoint, "/chat/completions")
                self.assertEqual(data["model"], "example-model")
                encoded = json.dumps(data, ensure_ascii=False)
                for sensitive in (
                    "S01",
                    "张三",
                    "身份证",
                    "440312451902384555",
                    "C3",
                    "C4",
                    "left-task",
                    ".bdf",
                    "manual-test-key",
                ):
                    self.assertNotIn(sensitive, encoded)
                suggestion = {
                    "action": "analysis",
                    "features": ["compute_connectivity"],
                }
                return {"choices": [{"message": {"content": json.dumps(suggestion)}}]}

            with patch(
                "eeg_agent.clinical.model_planner._provider_json", side_effect=provider
            ) as transport:
                discovered = self.client.post(
                    settings + "/models",
                    json={**form, "api_key": ""},
                    headers=self.origin,
                )
                self.assertEqual(discovered.get_json()["models"], ["example-model"])
                self.post(
                    "/messages",
                    text="分析 S01 的 C3/C4 是否一起波动，姓名张三，身份证 440312451902384555",
                )
                plan = self.state["draft"]
                self.assertEqual(plan["routing"], "provider_model_with_schema")
                self.assertEqual(plan["config"]["features"], ["compute_connectivity"])
                self.assertEqual(
                    plan["config"]["connectivity"]["pairs"], [["C3", "C4"]]
                )
                self.assertIsNone(self.state["active_run"])
                self.assertEqual(transport.call_count, 2)
