"""Subject-level inference and auditable statistics figures."""

from collections import defaultdict
from datetime import datetime
from math import sqrt

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from scipy import special, stats

from .contracts import ClinicalError
from .skills import BEIJING

DEFAULT_OUTCOME = {
    "compute_psd": "relative_power",
    "compute_erp": "peak_amplitude_uv",
    "compute_timefreq_erd_ers": "erd_ers_percent",
}


def _mean(values):
    return float(np.mean(values))


def _hedges(a, b):
    df = len(a) + len(b) - 2
    pooled = sqrt(
        ((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / df
    )
    if pooled <= 0:
        return None
    correction = np.exp(special.gammaln(df / 2) - special.gammaln((df - 1) / 2)) / sqrt(
        df / 2
    )
    return float((np.mean(b) - np.mean(a)) / pooled * correction)


def _dz(a, b):
    differences = b - a
    sd = np.std(differences, ddof=1)
    return float(np.mean(differences) / sd) if sd > 0 else None


def _effect_ci(effect, a, b, paired):
    rng = np.random.default_rng(4204)
    estimates = []
    for _ in range(2000):
        left = rng.integers(len(a), size=len(a))
        right = left if paired else rng.integers(len(b), size=len(b))
        estimate = effect(a[left], b[right])
        if estimate is not None and np.isfinite(estimate):
            estimates.append(estimate)
    return (
        np.percentile(estimates, [2.5, 97.5]).tolist()
        if len(estimates) >= 1000
        else None
    )


def _welch_ci(a, b):
    va, vb = np.var(a, ddof=1) / len(a), np.var(b, ddof=1) / len(b)
    standard_error = sqrt(va + vb)
    if standard_error <= 0:
        return None, None
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    diff = np.mean(b) - np.mean(a)
    margin = stats.t.ppf(0.975, df) * standard_error
    return float(2 * stats.t.sf(abs(diff / standard_error), df)), [
        float(diff - margin),
        float(diff + margin),
    ]


def _paired_ci(a, b):
    d = b - a
    se = np.std(d, ddof=1) / sqrt(len(d))
    if se <= 0:
        return None, None
    mean = np.mean(d)
    margin = stats.t.ppf(0.975, len(d) - 1) * se
    return float(2 * stats.t.sf(abs(mean / se), len(d) - 1)), [
        float(mean - margin),
        float(mean + margin),
    ]


def clinical_statistics(observations, config, records):
    """Reduce each recording to a scalar then average repeated records per subject/level."""
    paired = config.design != "between_group"
    dimension = {
        "within_condition": "condition",
        "paired_visit": "session_id",
        "between_group": "group",
    }[config.design]
    first, second = config.levels
    stated_subjects = {row["subject_id"] for row in records if row["subject_id"]}
    candidates = [
        row
        for row in observations
        if row["feature"] == config.feature
        and row.get(dimension) in config.levels
        and row["subject_id"]
        and row.get("min_valid_met", True)
    ]
    metric = config.outcome or DEFAULT_OUTCOME.get(config.feature)
    if not metric:
        present = {row["metric"] for row in candidates}
        if len(present) > 1:
            raise ClinicalError("统计只能比较一种指标，请指定 outcome")
        metric = next(iter(present), None)
    candidates = [
        row
        for row in candidates
        if row["metric"] == metric and row["band"] == config.band
    ]
    if len({row.get("protocol_mode") for row in candidates}) > 1:
        raise ClinicalError("比较对象使用了不同的切窗协议，请统一方案后重跑")
    units = {row["unit"] for row in candidates}
    if len(units) > 1:
        raise ClinicalError("比较对象的指标单位不同")
    unit = next(iter(units), None)
    comparison_exclusions = {}
    if config.design == "paired_visit":
        dates = defaultdict(lambda: defaultdict(set))
        today = datetime.now(BEIJING).date().isoformat()
        for record in records:
            if record.get("subject_id") and record.get("session_id") in config.levels:
                dates[record["subject_id"]][record["session_id"]].add(record.get("acq_date"))
        for patient, levels in dates.items():
            before, after = levels[first], levels[second]
            if not before or not after:
                continue
            if None in before | after or len(before) != 1 or len(after) != 1:
                comparison_exclusions[patient] = "采集日期缺失或一个访视对应多个日期"
            elif not next(iter(before)) < next(iter(after)) <= today:
                comparison_exclusions[patient] = "基线和随访日期顺序不成立或晚于今天"
        for row in candidates:
            if row["subject_id"] not in dates:
                comparison_exclusions[row["subject_id"]] = "缺少可核对的访视日期"
        candidates = [row for row in candidates if row["subject_id"] not in comparison_exclusions]

    compatible = defaultdict(list)
    removed = []
    for row in candidates:
        reference = row.get("reference") or ""
        condition = row.get("condition") or ""
        if not reference or reference.startswith("未标注") or not condition or condition == "未标注":
            reason = "记录缺少经登记的采集条件或参考方式"
            comparison_exclusions[row["subject_id"]] = reason
            item = {"subject_id": row["subject_id"], "recording_id": row["recording_id"],
                    "level": row[dimension], "reason": reason}
            if item not in removed:
                removed.append(item)
        else:
            compatible[row["recording_id"]].append(row)
    signatures = {(frozenset(r["reference"] for r in rows),
                   frozenset(r["condition"] for r in rows) if dimension != "condition" else None)
                  for rows in compatible.values()}
    candidates = [row for rows in compatible.values() for row in rows]
    if len(signatures) > 1:
        for row in candidates:
            comparison_exclusions[row["subject_id"]] = "比较范围内采集条件或参考方式不一致，请先限定可比记录"
        candidates = []
    per_record = defaultdict(lambda: defaultdict(list))
    for row in candidates:
        key = row["subject_id"], row[dimension], row["recording_id"]
        per_record[key][row["channel"]].append(row["value"])

    selected = {name.upper() for name in config.channels}
    if not selected and per_record:
        selected = set.intersection(
            *(set(channels) for channels in per_record.values())
        )
    grouped = defaultdict(list)
    for (subject, level, recording), channels in per_record.items():
        if not selected or not selected.issubset(channels):
            removed.append(
                {
                    "subject_id": subject,
                    "recording_id": recording,
                    "level": level,
                    "reason": "缺少共同或明确指定的统计通道",
                }
            )
            continue
        grouped[subject, level].append(
            _mean([_mean(channels[name]) for name in sorted(selected)])
        )
    left = {
        subject: _mean(values)
        for (subject, level), values in grouped.items()
        if level == first
    }
    right = {
        subject: _mean(values)
        for (subject, level), values in grouped.items()
        if level == second
    }
    shared = set(left) & set(right)
    eligible_counts = {first: len(left), second: len(right)}
    excluded = []
    if paired:
        subjects = sorted(shared)
        data_a, data_b = (
            [(subject, left[subject]) for subject in subjects],
            [(subject, right[subject]) for subject in subjects],
        )
        excluded = [
            {
                "subject_id": subject,
                "reason": f"缺少 {second if subject in left else first} 的有效数据",
            }
            for subject in sorted(set(left) ^ set(right))
        ]
    else:
        first_registry = {
            row["subject_id"]
            for row in records
            if row.get("group") == first and row["subject_id"]
        }
        second_registry = {
            row["subject_id"]
            for row in records
            if row.get("group") == second and row["subject_id"]
        }
        conflicts = first_registry.intersection(second_registry) | shared
        data_a = sorted(
            (subject, value)
            for subject, value in left.items()
            if subject not in conflicts
        )
        data_b = sorted(
            (subject, value)
            for subject, value in right.items()
            if subject not in conflicts
        )
        excluded = [
            {"subject_id": subject, "reason": "同一受试者同时出现在两个独立组"}
            for subject in sorted(conflicts)
        ]
    described = {item["subject_id"] for item in excluded}
    # Prefer the specific comparison veto over the generic missing-level explanation.
    excluded = [item for item in excluded if item["subject_id"] not in comparison_exclusions]
    excluded.extend({"subject_id": subject, "reason": reason}
                    for subject, reason in sorted(comparison_exclusions.items())
                    if subject not in {s for s, _ in data_a + data_b})
    described.update(comparison_exclusions)
    excluded.extend(
        {"subject_id": subject, "reason": "无符合指标、水平、窗数及通道条件的结果"}
        for subject in sorted(stated_subjects - set(left) - set(right) - described)
    )
    admitted = {subject for subject, _ in data_a + data_b}
    a, b = (
        np.array([value for _, value in data_a]),
        np.array([value for _, value in data_b]),
    )
    effect = _dz if paired else _hedges
    enough = min(len(a), len(b)) >= 2
    p, mean_ci = (
        (_paired_ci(a, b) if paired else _welch_ci(a, b)) if enough else (None, None)
    )
    standardized = effect(a, b) if enough else None
    ci = _effect_ci(effect, a, b, paired) if standardized is not None else None
    warning = None
    if not a.size or not b.size:
        warning = (
            "没有形成有效的患者配对。可查看各次访视或条件的可用结果。"
            if paired
            else "至少一组没有可用患者数据，本次无法进行组间比较。"
        )
        if comparison_exclusions:
            warning += "请先核对日期、采集条件和参考方式，详见排除明细。"
    elif not enough:
        warning = "可比较的患者数不足，当前样本只支持描述性比较。"
    elif p is None:
        warning = "现有数值的变异不足以估计统计误差，本次仅报告描述性结果。"
    return {
        "design": config.design,
        "statistical_unit": "Subject",
        "comparison": config.levels,
        "difference_direction": f"{second} − {first}",
        "metric": metric,
        "unit": unit,
        "band": config.band,
        "channels": sorted(selected),
        "source_records": len(records),
        "candidate_subjects": len(stated_subjects),
        "available_counts": eligible_counts,
        "effective_counts": {first: len(a), second: len(b)},
        "effective_subjects": len(admitted),
        "paired_subjects": len(shared) if paired else None,
        "means": {
            first: _mean(a) if a.size else None,
            second: _mean(b) if b.size else None,
        },
        "mean_difference": _mean(b) - _mean(a) if a.size and b.size else None,
        "difference_ci95": mean_ci,
        "effect": "Cohen's dz" if paired else "Hedges' g",
        "effect_value": standardized,
        "effect_ci95": ci,
        "test": "paired t" if paired else "Welch t",
        "p_value": p,
        "ci_method": "t interval for mean difference; subject bootstrap percentile for standardized effect (2,000 resamples)",
        "aggregation": "同记录同通道等权聚合，求共同通道均值；同受试者同水平重复记录等权聚合",
        "points": {first: data_a, second: data_b},
        "excluded_subjects": excluded,
        "excluded_recordings": removed,
        "warning": warning,
    }


def plot_statistics(result, output):
    first, second = result["comparison"]
    rows = result["points"]
    if not rows[first] and not rows[second]:
        return False
    plt.rcParams.update(
        {
            "font.family": ["Times New Roman", "FangSong", "DejaVu Sans"],
            "svg.fonttype": "none",
        }
    )
    fig, ax = plt.subplots(figsize=(5.4, 3.2), layout="constrained")
    joined = result["design"] != "between_group"
    if joined:
        for (_subject, a), (_, b) in zip(rows[first], rows[second]):
            ax.plot([0, 1], [a, b], color="#6B7280", alpha=0.52, linewidth=1)
    for index, level in enumerate((first, second)):
        values = [value for _, value in rows[level]]
        jitter = (
            np.linspace(-0.12, 0.12, len(values))
            if len(values) > 1 and not joined
            else np.zeros(len(values))
        )
        ax.scatter(
            index + jitter,
            values,
            color=("#1E3A5F", "#9E5116")[index],
            marker=("o", "s")[index],
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
    ax.set_xticks(
        [0, 1],
        [
            f"{level}\nn = {result['effective_counts'][level]}"
            for level in (first, second)
        ],
    )
    ax.set_ylabel(f"{result['metric']} ({result['unit']})")
    ax.set_xlim(-0.33, 1.33)
    title = "Paired subjects" if joined else "Independent subjects"
    if result["band"]:
        title += " · " + result["band"]
    ax.set_title(title, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    message = result["difference_ci95"]
    if message:
        low, high = message
        ax.set_xlabel(f"Difference 95% CI [{low:.3g}, {high:.3g}]")
    fig.savefig(output, dpi=180)
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)
    return True
