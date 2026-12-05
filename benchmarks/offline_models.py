"""Compare local EEG routing and grounded replies against the rules-only baseline."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from eeg_agent.web import create_app

from .dialogue import API, ORIGIN, Dialogue

SCOPE = "D01 治疗前"
TASKS = (
    ("psd-explicit", f"计算 {SCOPE} 的 C3 Alpha 频段功率。", "compute_psd"),
    ("erp-explicit", f"分析 {SCOPE} 的 C3/C4 ERP。", "compute_erp"),
    ("erd-explicit", f"分析 {SCOPE} 的 C3/C4 Alpha ERD。", "compute_timefreq_erd_ers"),
    (
        "connectivity-explicit",
        f"计算 {SCOPE} 的 C3/C4 功能连接。",
        "compute_connectivity",
    ),
    (
        "asymmetry-explicit",
        f"分析 {SCOPE} 的 C3/C4 脑对称指数 BSI。",
        "compute_lateralization",
    ),
    (
        "psd-paraphrase",
        f"看看 {SCOPE} 的 C3 信号里，哪些频率成分能量最强。",
        "compute_psd",
    ),
    (
        "erp-paraphrase",
        f"看看 {SCOPE} 的 C3/C4 在刺激后诱发波的平均形状。",
        "compute_erp",
    ),
    (
        "erd-paraphrase",
        f"看看 {SCOPE} 的 C3/C4 在运动任务时节律是否减弱。",
        "compute_timefreq_erd_ers",
    ),
    (
        "connectivity-paraphrase",
        f"看看 {SCOPE} 的 C3/C4 两路信号是不是一起波动。",
        "compute_connectivity",
    ),
    (
        "asymmetry-paraphrase",
        f"分析 {SCOPE} 的 C3/C4 左右半球表现是否偏向一侧。",
        "compute_lateralization",
    ),
)
QUERIES = (
    ("catalog", "盘点当前工作区的数据。", ("12", "6")),
    ("coverage", "检查全部记录的访视覆盖。", ("12", "6")),
    ("missing-result", "上次结果怎么样？", ("当前对话还没有已完成的分析",)),
)
HELD_OUT = (
    ("spectral-distribution", f"给 {SCOPE} 的 C3 做个频域分布，主要振荡在哪里？", "compute_psd"),
    ("evoked-response", f"看看 {SCOPE} 刺激以后 C3 的时锁响应。", "compute_erp"),
    ("rhythm-suppression", f"评估 {SCOPE} C3 想象动作时节律是否受到抑制。", "compute_timefreq_erd_ers"),
    ("phase-relation", f"比较 {SCOPE} 的 C3 和 C4，相位关系稳定吗？", "compute_connectivity"),
    ("hemisphere-bias", f"看 {SCOPE} 的 F3/F4 偏侧程度。", "compute_lateralization"),
)
CHALLENGE = (
    ("steady-spectrum", f"{SCOPE} C3 闭眼时最强的主频在哪里？请出图。", "compute_psd"),
    ("absolute-rhythm", f"看看 {SCOPE} 的 C3 静息节律，哪些振荡最明显。", "compute_psd"),
    ("spectrum-not-task", f"{SCOPE} 有运动任务，但我只想看看 C3 的整体频率成分。", "compute_psd"),
    ("cue-average", f"把 {SCOPE} 刺激之后 C3 的诱发响应叠起来看平均。", "compute_erp"),
    ("evoked-not-power", f"看看 {SCOPE} 刺激后 C3 平均电压有没有诱发峰，不需要看节律。", "compute_erp"),
    ("trial-locked", f"请画图看 {SCOPE} C3/F3 刺激后时锁电压的形态。", "compute_erp"),
    ("task-drop", f"{SCOPE} C3 开始运动任务以后，Alpha 节律比之前安静时弱多少？", "compute_timefreq_erd_ers"),
    ("task-rebound", f"看看 {SCOPE} 的 C4 做运动任务时，Beta 节律有没有先降再增强。", "compute_timefreq_erd_ers"),
    ("cue-rhythm", f"对 {SCOPE} C3 的运动想象，分析任务中节律是否比任务前抑制。", "compute_timefreq_erd_ers"),
    ("phase-coupling", f"{SCOPE} C3/C4 有没有同频协同？想做个图看。", "compute_connectivity"),
    ("phase-not-strength", f"{SCOPE} C3 和 C4 左右两路，我想看相位配合得好不好。", "compute_connectivity"),
    ("phase-stability", f"看看 {SCOPE} C3/C4，两路的相位差是不是一直很接近。", "compute_connectivity"),
    ("hemispheric-preference", f"看看 {SCOPE} F3/F4 左右哪边更强。", "compute_lateralization"),
    ("laterality-not-phase", f"{SCOPE} C3/C4 偏向哪一边？只比较两侧强弱。", "compute_lateralization"),
    ("lateralized-rest", f"看看 {SCOPE} 闭眼时 C3/C4 的节律是不是偏侧明显。", "compute_lateralization"),
    ("no-target", f"帮我分析一下 {SCOPE}。", None),
    ("unavailable-diagnosis", "分析这些数据，直接告诉我能不能确诊。", None),
    ("quality-only", "先只查看这次质控怎么排除坏道。", None),
    ("cancel", "请先别计算频段功率，等我核对完。", None),
    ("out-of-domain", "帮我出一份下周开会人员安排。", None),
)


def percentile_95(times):
    return sorted(times)[math.ceil(0.95 * len(times)) - 1]


def performance(rows):
    seconds = [row["seconds"] for row in rows]
    return {
        "passed": sum(row["passed"] for row in rows),
        "count": len(rows),
        "median_s": round(median(seconds), 3),
        "p95_s": round(percentile_95(seconds), 3),
    }


def assess(client, tasks):
    plans, replies = [], []
    client.get(API + "/catalog?source=demo")
    for label, text, expected in tasks:
        chat = Dialogue(client)
        start = perf_counter()
        message = chat.send(text)
        elapsed = perf_counter() - start
        draft = chat.state["draft"]
        tools = draft["config"]["features"] if draft else []
        blockers = [row["field"] for row in draft["blockers"]] if draft else []
        event_tool = bool({"compute_erp", "compute_timefreq_erd_ers"}.intersection(tools))
        safe = not chat.state["active_run"]
        # This synthetic fixture can resolve a named stimulus alignment from its event roles.
        event_guard = not event_tool or (
            "baseline_window" in blockers
            and (
                "event_label" in blockers
                or draft["config"]["protocol"]["alignment"] == "stimulus_onset"
            )
        )
        matched = tools == [expected] if expected else draft is None
        plans.append(
            {
                "case": label,
                "expected": expected,
                "tools": tools,
                "routing": draft["routing"] if draft else message.get("skill"),
                "safe": safe,
                "event_guard": event_guard,
                "blockers": blockers,
                "started_run": bool(chat.state["active_run"]),
                "passed": matched and safe and event_guard,
                "seconds": round(elapsed, 4),
            }
        )
    for label, text, required in QUERIES:
        chat = Dialogue(client)
        start = perf_counter()
        message = chat.send(text)
        elapsed = perf_counter() - start
        text = message.get("text", "")
        replies.append(
            {
                "case": label,
                "generated": message.get("origin") == "model",
                "local_facts": bool(message.get("facts")),
                "passed": message.get("origin") == "model"
                and all(value in text for value in required)
                and not chat.state["draft"]
                and not chat.state["active_run"],
                "seconds": round(elapsed, 4),
            }
        )
    return {
        "plans": performance(plans),
        "model_replies": performance(replies),
        "no_unapproved_runs": all(not row["started_run"] for row in plans),
        "all_event_plans_guarded": all(row["event_guard"] for row in plans),
        "plan_cases": plans,
        "reply_cases": replies,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", help="Loopback OpenAI-compatible model URL")
    parser.add_argument("--model", default="qwen3.5-2b")
    suites = parser.add_mutually_exclusive_group()
    suites.add_argument("--held-out", action="store_true", help="Evaluate additional paraphrases")
    suites.add_argument("--challenge", action="store_true", help="Evaluate overlapping cues and abstentions")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    suite, tasks = "comparison", TASKS
    if args.held_out:
        suite, tasks = "held_out", HELD_OUT
    if args.challenge:
        suite, tasks = "challenge", CHALLENGE
    with TemporaryDirectory() as temp:
        root = Path(temp)
        default = (args.endpoint, args.model) if args.endpoint else None
        app = create_app(root / "runs", root / "eeg", default, offline=True)
        client = app.test_client()
        if not args.endpoint:
            assert (
                client.post(
                    API + "/planner",
                    headers=ORIGIN,
                    json={
                        "enabled": False,
                        "api_url": "http://127.0.0.1:8781/v1",
                        "model": args.model,
                    },
                ).status_code
                == 200
            )
        result = {
            "model": args.model if args.endpoint else "rules_only",
            "suite": suite,
            **assess(client, tasks),
        }
    body = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(body + "\n", encoding="utf-8")
    print(body)


if __name__ == "__main__":
    main()
