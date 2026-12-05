"""Select comparable follow-up pairs using recorded visit roles and dates."""

import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from .contracts import ClinicalError
from .ingest import CatalogRecord
from .skills import BEIJING

FOLLOWUP = re.compile(
    r"康复随访|随访回顾|随访结果|康复进展|恢复情况|恢复进展|"
    r"(?:恢复|康复)(?:得|的|情况|状况)?\s*(?:怎样|怎么样|如何|咋样)|是否好转|有没有好转"
)
COHORT = re.compile(r"这(?:些|批|组|两位|几位).{0,3}(?:患者|病人|受试者)|多名|多位|多患者|患者们|队列|批量|全部患者")
ADMISSION = re.compile(r"入院|住院时")
RELATIVE_DAYS = re.compile(r"(?:最近|近|过去)\s*(\d{1,3}|[一二两三四五六七八九十])\s*(个\s*)?(天|日|周|月)")
DATE_SCOPE = re.compile(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{4}年\d{1,2}月\d{1,2}日|近\s*[一二三四五六七八九十两\d]+\s*(?:个\s*)?(?:天|日|周|月)|\d+\s*(?:天|周|个月)(?:内|以来)")

ADMISSION_LABELS = {"admission", "入院", "入院基线", "入院时"}
BASELINE_LABELS = ADMISSION_LABELS | {"baseline", "pre", "治疗前", "ses-01", "ses-1"}
FOLLOWUP_LABELS = {"followup", "follow-up", "post", "治疗后", "随访", "ses-02", "ses-2"}
EEG_LIMIT = "这些指标可以描述两次 EEG 的变化。功能恢复应结合临床随访和功能量表复核。"
AVAILABLE_METRICS = "可比较的 EEG 指标包括频段功率、功能连接和空间侧化。对照须先核对采集条件和质控。"


def followup_window(text, today=None):
    match = RELATIVE_DAYS.search(text)
    if not match:
        if DATE_SCOPE.search(text):
            raise ClinicalError("请把随访时间说明为「近一个月」或「最近 28 天」。")
        return None
    amount = match[1]
    chinese = dict(zip("一二三四五六七八九十", range(1, 11)), 两=2)
    days = (int(amount) if amount.isdecimal() else chinese[amount]) * {"天": 1, "日": 1, "周": 7, "月": 30}[match[3]]
    if not 1 <= days <= 366:
        raise ClinicalError("随访时间窗需在 1 到 366 天之间。")
    until = today or datetime.now(BEIJING).date()
    return until - timedelta(days=days - 1), until


def _is_admission(row):
    return row.visit_role == "admission" or (row.session_id or "").casefold() in ADMISSION_LABELS


@dataclass
class FollowupSelection:
    records: list[CatalogRecord]
    levels: tuple[str, str] | None
    subjects: int
    reasons: list[str]
    window: tuple[date, date] | None

    def notes(self):
        paired = len(self.records) // 2
        details = [f"{paired} / {self.subjects} 位已登记患者有可核对的访视对照。"]
        if self.window:
            first, last = self.window
            details.append(f"随访采集范围为 {first} 至 {last}（含首尾）。基线可早于该范围。")
        details.extend(self.reasons)
        return details


def select_followup(records, text, *, today=None):
    today = today or datetime.now(BEIJING).date()
    window = followup_window(text, today)
    admission = bool(ADMISSION.search(text))
    patients = defaultdict(list)
    for record in records:
        if record.subject_id:
            patients[record.subject_id].append(record)
    pairs = []
    reasons = []
    for subject, rows in patients.items():
        if admission:
            bases = [row for row in rows if row.session_id and _is_admission(row)]
        else:
            bases = [row for row in rows if row.session_id and (
                row.visit_role in {"baseline", "admission"} or row.session_id.casefold() in BASELINE_LABELS
            )]
        if len(bases) != 1:
            label = "入院基线" if admission else "随访基线"
            problem = f"缺少已登记的{label}。" if not bases else f"有多份{label}，需选择一份。"
            reasons.append(f"{subject} {problem}")
            continue
        base = bases[0]
        candidates = [row for row in rows if row.session_id and row.session_id != base.session_id and (
            row.visit_role == "followup" or row.session_id.casefold() in FOLLOWUP_LABELS
        ) and (not row.acq_date or date.fromisoformat(row.acq_date) <= today)]
        if not candidates:
            reasons.append(f"{subject} 缺少已登记的随访记录。")
            continue
        if window:
            if not base.acq_date or not any(row.acq_date for row in candidates):
                reasons.append(f"{subject} 的基线或随访缺少采集日期，无法核对所问时间窗。")
                continue
            first, last = window
            candidates = [row for row in candidates if row.acq_date
                          and first <= date.fromisoformat(row.acq_date) <= last]
        candidates = [row for row in candidates if not base.acq_date or not row.acq_date or row.acq_date > base.acq_date]
        if not candidates:
            reasons.append(f"{subject} 缺少符合时间条件的基线后随访。")
            continue
        if len(candidates) > 1:
            if all(row.acq_date for row in candidates):
                newest = max(row.acq_date for row in candidates)
                candidates = [row for row in candidates if row.acq_date == newest]
            if len(candidates) > 1:
                reasons.append(f"{subject} 有多份可能的随访记录，需选择一份。")
                continue
        pairs.append((base, candidates[0]))
    levels = {(base.session_id, followup.session_id) for base, followup in pairs}
    if len(levels) > 1:
        reasons.append("纳入患者的访视标签不一致，请按同一组访视标签分别比较。")
        pairs = []
        levels = set()
    if not patients:
        reasons.append("当前范围没有已登记患者。")
    return FollowupSelection([row for pair in pairs for row in pair], next(iter(levels), None), len(patients), reasons, window)
