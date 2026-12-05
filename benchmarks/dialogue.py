"""Reproducible skill and state checks for the local EEG Agent."""

import argparse
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import numpy as np

from eeg_agent.clinical.contracts import ProtocolConfig, QCConfig
from eeg_agent.clinical.ingest import (
    CanonicalEEG,
    CatalogRecord,
    ingest_metadata,
    scan_catalog,
)
from eeg_agent.clinical.model_planner import ENV_PATH
from eeg_agent.clinical.protocol import epoch_recording
from eeg_agent.clinical.qc import audit_epochs
from eeg_agent.clinical.skills import BEIJING
from eeg_agent.web import create_app

ORIGIN = {"Origin": "http://localhost"}
API = "/api/clinical"


class Dialogue:
    def __init__(self, client, source="demo"):
        self.client = client
        self.state = client.post(
            API + "/conversations", headers=ORIGIN, json={"source": source}
        ).get_json()
        self.path = API + "/conversations/" + self.state["id"]

    def request(self, endpoint, status=200, **data):
        response = self.client.post(
            self.path + endpoint,
            json={"revision": self.state["revision"], **data},
            headers=ORIGIN,
        )
        assert response.status_code == status, response.get_json()
        payload = response.get_json()
        if status < 400 and "revision" in payload:
            self.state = payload
        return payload

    def send(self, text, **kwargs):
        self.request("/messages", text=text, **kwargs)
        return self.state["messages"][-1]

    def finish(self):
        active = self.state["active_run"]["id"]
        deadline = monotonic() + 25
        while self.state["active_run"] and monotonic() < deadline:
            self.state = self.client.get(self.path).get_json()
            if self.state["active_run"]:
                sleep(0.10)
        assert self.state["last_run_id"] == active, self.state["messages"][-1]
        return self.client.get(API + f"/runs/{active}/files/results.json").get_json()


def not_run(client, text, skill, expected=None):
    chat = Dialogue(client)
    message = chat.send(text)
    assert message.get("skill") == skill, message
    assert chat.state["draft"] is None and chat.state["active_run"] is None
    if expected is not None:
        assert re.search(expected, message["text"], re.DOTALL), message


def planning_case(client, text, feature, blocker=None, window=None):
    chat = Dialogue(client)
    message = chat.send(text)
    plan = chat.state["draft"]
    assert plan and feature in plan["config"]["features"], message
    assert chat.state["active_run"] is None
    if blocker:
        assert blocker in {item["field"] for item in plan["blockers"]}, plan["blockers"]
    if window:
        assert plan["config"]["protocol"]["recording_window_s"] == window


def clarify_in_context(client):
    chat = Dialogue(client)
    chat.send("分析 D01 治疗前的 C3/C4 ERP")
    first = chat.state["draft"]
    assert {item["field"] for item in first["blockers"]} >= {
        "baseline_window",
        "event_label",
    }
    assert chat.send("今天周几？")["skill"] == "utility"
    assert chat.state["draft"]["id"] == first["id"]
    chat.send("left-task", action="choose_event", plan_id=first["id"])
    chat.send("-0.5, 0")
    plan = chat.state["draft"]
    assert first["record_ids"] == plan["record_ids"]
    assert not plan["blockers"] and plan["config"]["protocol"]["event_labels"] == [
        "left-task"
    ]


def managed_copy(client):
    chat = Dialogue(client)
    before = client.get(chat.path + "/catalog").get_json()["records"]
    result = chat.request("/copies", status=201, record_ids=[before[0]["id"]])
    assert result["files"] == 1 and result["folder"].startswith("EEGAGENT/copies/")
    after = client.get(chat.path + "/catalog?refresh=1").get_json()["records"]
    assert before == after


def direct_psd(client):
    chat = Dialogue(client)
    message = chat.send("计算 D01 治疗前 0 到 12 秒 C3 的频段功率")
    assert message["kind"] == "running", message
    data = chat.finish()
    assert data["config"]["conversation"]["approval"] == "direct"
    row = data["records"][0]
    assert row["qc"]["candidate_duration_s"] == 12
    assert "compute_psd" in row["features"]
    complex_chat = Dialogue(client)
    message = complex_chat.send("计算所有记录的 Alpha 频段功率")
    assert message["kind"] == "plan" and complex_chat.state["active_run"] is None


def workspace_loading(client, directory):
    response = client.post(
        API + "/workspaces",
        headers=ORIGIN,
        json={"path": str(directory), "name": "评测目录"},
    )
    assert response.status_code == 200, response.get_json()
    workspace = response.get_json()
    first = Dialogue(client)
    first.send("分析 D01 治疗前 C3 的频段功率")
    first.request("/selection", source=workspace["id"], record_ids=[])
    assert first.state["draft"] is None and first.state["record_ids"] == []
    rows = client.get(API + f"/catalog?source={workspace['id']}").get_json()["records"]
    assert not rows
    assert (
        client.post(
            API + "/workspaces", headers=ORIGIN, json={"path": "relative"}
        ).status_code
        == 400
    )


def artifact_localization():
    sfreq = 100
    t = np.arange(30 * sfreq) / sfreq
    clean = 12 * np.sin(2 * np.pi * 10 * t)
    data = np.stack([clean, clean])
    data[0, 1100:1200] *= 20
    record = CatalogRecord(
        "localization", Path("fixture.bdf"), "D01", "pre", synthetic=True
    )
    eeg = CanonicalEEG(record, data, sfreq, ("C3", "C4"), ("eeg", "eeg"), "fixture", ())
    protocol = ProtocolConfig(window_seconds=10, step_seconds=10)
    _, audit = audit_epochs(
        eeg, epoch_recording(eeg, protocol), QCConfig(), {"warnings": []}
    )
    assert len(audit["trial_exclusions"]) == 1 and audit["retained_trials"] == 2
    detail = audit["trial_exclusions"][0]["refinement"]
    assert detail["channel"] == "C3" and detail["over_threshold"], detail
    start, end = detail["start_s"], detail["end_s"]
    intersection = max(0, min(end, 12) - max(start, 11))
    union = max(end, 12) - min(start, 11)
    assert intersection / union > 0.7, detail


def evaluate(client, directory):
    weekday = "一二三四五六日"[datetime.now(BEIJING).weekday()]
    simple = [
        ("今天周几？", "utility", "星期" + weekday),
        ("今天星期几", "utility", "星期" + weekday),
        ("明天礼拜几", "utility", "明天是"),
        ("现在几点了", "utility", r"北京时间 \d\d:\d\d"),
        ("What time is it?", "utility", "北京时间"),
        ("2026年12月4日是星期几", "utility", "星期五"),
        ("2026年2月30日是周几？", "utility", "日期无效"),
        ("下午好！", "utility", "你好"),
        ("谢谢你。", "utility", "不客气"),
        ("算一下 17×6", "utility", "102"),
        ("18 / 3 等于多少", "utility", "= 6"),
        ("7÷0", "utility", "未定义"),
        ("ERP 是什么？", "knowledge", "事件相关电位"),
        ("PSD 和 ERP 有什么区别？", "knowledge", "功率谱密度.*事件相关电位"),
        ("不要运行 PSD", "abstain", "没有启动"),
        ("帮我写个采购单", "unsupported", None),
        ("盘点本地数据", "catalog", None),
        ("检查全部记录的访视覆盖", "coverage", None),
        ("D01 治疗前的采样率是多少？", "perception", None),
        ("这个工作区有哪些导联？", "perception", None),
    ]
    tasks = [
        (
            text,
            lambda text=text, skill=skill, expected=expected: not_run(
                client, text, skill, expected
            ),
        )
        for text, skill, expected in simple
    ]
    tasks.extend(
        [
            (
                "批量频段功率",
                lambda: planning_case(
                    client, "计算所有记录的 Alpha 频段功率", "compute_psd"
                ),
            ),
            (
                "成对 ERD 缺事件",
                lambda: planning_case(
                    client,
                    "比较 D01 治疗前后的 C3/C4 Alpha ERD",
                    "compute_timefreq_erd_ers",
                    "event_label",
                ),
            ),
            (
                "分钟时段转换",
                lambda: planning_case(
                    client,
                    "分析 D01 治疗前第 0 到 0.2 分钟的 C3 频段功率",
                    "compute_psd",
                    window=[0, 12],
                ),
            ),
            (
                "越界时段拦截",
                lambda: planning_case(
                    client,
                    "计算 D01 治疗前 60 到 999 秒 C3 频段功率",
                    "compute_psd",
                    "recording_window",
                ),
            ),
            ("多轮缺参且闲聊不改变计划", lambda: clarify_in_context(client)),
            ("文件副本与原始目录隔离", lambda: managed_copy(client)),
            ("简单任务执行与复杂任务确认", lambda: direct_psd(client)),
            ("工作区切换清理旧范围", lambda: workspace_loading(client, directory)),
            ("质控细查：同导联且时间交并比 > 0.7", artifact_localization),
        ]
    )
    outcomes = []
    for name, case in tasks:
        started = monotonic()
        try:
            case()
            result = "PASS"
        except (AssertionError, KeyError, TypeError) as error:
            result = f"FAIL {error!s:.360}"
        print(f"{result} | {name} | {monotonic() - started:.2f}s")
        outcomes.append(result == "PASS")
    return outcomes


def configured_model_available(client):
    settings = client.get(API + "/planner").get_json()
    response = client.post(
        API + "/planner/models", headers=ORIGIN,
        json={"api_url": settings["api_url"], "model": settings["model"]},
    )
    return response.status_code == 200 and settings["model"] in response.get_json()["models"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=1)
    models = parser.add_mutually_exclusive_group()
    models.add_argument(
        "--live-model",
        action="store_true",
        help="Use the configured Qianfan API for dialogue composition",
    )
    models.add_argument("--local-endpoint", help="Evaluate the loopback model in offline mode")
    parser.add_argument("--model", default="qwen3.5-2b", help="Local model ID")
    parser.add_argument(
        "--public-dir",
        type=Path,
        help="Inspect one EEG header per supported format in a public directory",
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.public_dir:
        records, _ = scan_catalog(args.public_dir)
        counts = Counter(row.path.suffix.lower() for row in records)
        print("Public inventory:", dict(counts))
        for suffix in sorted(counts):
            item = ingest_metadata(
                next(row for row in records if row.path.suffix.lower() == suffix)
            )
            print(
                f"{suffix}: {item.sfreq:g} Hz, {len(item.channels)} channels, {item.duration:.1f} s, {len(item.events)} events"
            )
    results = []
    for _ in range(args.repeat):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            app = create_app(
                directory / "runs",
                directory / "empty",
                (args.local_endpoint, args.model) if args.local_endpoint else None,
                planner_env=ENV_PATH if args.live_model else None,
                offline=bool(args.local_endpoint),
            )
            original = directory / "second-workspace"
            original.mkdir()
            client = app.test_client()
            if args.local_endpoint and not configured_model_available(client):
                print(f"Model {args.model} is unavailable. Run without --local-endpoint to evaluate local rules.")
                return 2
            results.append(evaluate(client, original))
    total = sum(len(row) for row in results)
    passed = sum(sum(row) for row in results)
    stable = sum(all(row) for row in zip(*results))
    print(
        f"Passed {passed}/{total}; repeated success {stable}/{len(results[0])} across {args.repeat} run(s)"
    )
    return int(passed != total)


if __name__ == "__main__":
    raise SystemExit(main())
