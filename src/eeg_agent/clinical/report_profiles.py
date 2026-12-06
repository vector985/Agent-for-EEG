"""Report types derived from verified record scope and analysis design."""

from collections import defaultdict

TITLES = {
    "individual_record": "单次脑电分析复核报告",
    "individual_day": "单日脑电记录综合复核报告",
    "individual_longitudinal": "个体脑电纵向复核报告",
    "cohort_day": "同日多患者脑电横向分析报告",
    "cohort_longitudinal": "群体脑电纵向分析复核报告",
    "cohort_group": "脑电组间比较复核报告",
    "condition_comparison": "脑电任务条件比较复核报告",
    "inventory": "患者采集资料统计复核报告",
    "quality": "脑电预处理与质量控制复核报告",
    "coverage": "脑电资料范围与可比性复核报告",
}


def report_candidates(records, protocol_config, *, purpose=None):
    if purpose == "inventory":
        return ["inventory"]
    if protocol_config.get("quality_only") or purpose == "quality":
        return ["quality"]
    dates = defaultdict(set)
    for row in records:
        if row.get("subject_id") and row.get("acq_date"):
            dates[row["subject_id"]].add(row["acq_date"])
    subjects = {row["subject_id"] for row in records if row.get("subject_id")}
    all_days = {row.get("acq_date") for row in records}
    if not subjects or any(not row.get("subject_id") for row in records):
        shape = "coverage"
    elif len(subjects) == 1:
        if len(records) == 1:
            shape = "individual_record"
        elif len(dates[next(iter(subjects))]) > 1:
            shape = "individual_longitudinal"
        elif None not in all_days and len(all_days) == 1:
            shape = "individual_day"
        else:
            shape = "coverage"
    elif sum(len(days) >= 2 for days in dates.values()) >= 2:
        shape = "cohort_longitudinal"
    elif None not in all_days and len(all_days) == 1:
        shape = "cohort_day"
    else:
        shape = "coverage"
    stats = protocol_config.get("statistics") or {}
    if stats.get("design") == "between_group" and None not in stats.get("levels", ()):
        groups = {row.get("group") for row in records if row.get("subject_id")}
        if len(stats.get("levels", ())) == 2 and set(stats["levels"]) <= groups:
            return ["cohort_group", shape] if shape == "cohort_day" else ["cohort_group"]
    if stats.get("design") == "within_condition" and subjects:
        return ["condition_comparison"]
    return [shape]
