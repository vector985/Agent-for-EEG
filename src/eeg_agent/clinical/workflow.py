"""Task policy and the public view of automatic review checkpoints."""

from collections import Counter

from .contracts import PipelineConfig


def task_policy(plan, *, explicit_tool, revised):
    config = plan["config"]
    reasons = []
    if len(plan["records"]) != 1:
        reasons.append("涉及多份记录，需要先核对纳入范围。")
    if config["features"] != ["compute_psd"]:
        reasons.append("涉及多指标或有前置条件的指标。")
    if config["protocol"]["mode"] not in {"sliding", "resting"}:
        reasons.append("需要核对事件、基准窗或起止区间。")
    if config["statistics"]:
        reasons.append("涉及比较与统计，需要核对分母和比较方向。")
    if config["fallback"]:
        reasons.append("启用了替代分析，需要先确认可用的替代指标。")
    if revised:
        reasons.append("本轮调整了分析条件，需要核对新参数。")
    if plan["blockers"]:
        reasons.append("仍有信息需要补充。")
    if not explicit_tool:
        reasons.append("需要核对从自然语言推断的指标。")
    return {"mode": "planned" if reasons else "quick", "reasons": reasons}


def workflow_steps(config, labels):
    config = PipelineConfig.model_validate(config)
    steps = [
        ("ingestion", "核对纳入记录", "检查数据可读性、导联、单位和采集标注。"),
        ("protocol", "确定有效分析段", "检查事件、时间窗和可切出的片段。"),
        ("qc", "预处理与质控", "核对有效导联和片段，记录工频残余、伪迹与剔除理由。"),
    ]
    steps.extend(
        (tool, "计算" + labels[tool], "检查工具前置条件、有效样本和结果数值。")
        for tool in dict.fromkeys(config.features)
    )
    if config.statistics:
        steps.append(
            (
                "aggregate_subjects",
                "比较与统计",
                "以患者为单位核对有效分母、配对和可解释性。",
            )
        )
    steps.append(("report", "整理复核材料", "汇总可用结果、限制和复现参数。"))
    return [{"id": key, "label": title, "check": check} for key, title, check in steps]


def review_summary(steps, trace, *, final=False):
    reviews = {step["id"]: [] for step in steps}
    for row in trace:
        if row["stage"] != "review_step":
            continue
        detail = row["detail"]
        if detail["step"] in reviews:
            reviews[detail["step"]].append((row["status"], detail["finding"]))
    results = []
    for step in steps:
        checks = reviews[step["id"]]
        counts = Counter(status for status, _ in checks)
        findings = list(
            dict.fromkeys(note for code, note in checks if code != "complete")
        )
        if not findings and checks:
            findings = [checks[-1][1]]
        if not counts:
            status = "not_run" if final else "waiting"
        elif counts["warning"] or counts["skipped"]:
            status = "review" if counts["complete"] or counts["warning"] else "blocked"
        else:
            status = "checked"
        results.append(
            {**step, "status": status, "checked": len(checks), "findings": findings[:3]}
        )
    return results
