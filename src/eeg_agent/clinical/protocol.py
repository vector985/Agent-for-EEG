"""Four typed epoching modes on a common sample grid."""

from bisect import bisect_right
from collections import Counter
from itertools import pairwise
from dataclasses import dataclass

from .contracts import ClinicalError, ProtocolConfig


@dataclass(frozen=True)
class Segment:
    id: int
    start: int
    stop: int
    condition: str
    label: str | None = None
    anchor: int | None = None
    baseline: tuple[int, int] | None = None
    analysis: tuple[int, int] | None = None

    @property
    def bounds(self):
        if self.baseline is None:
            return self.start, self.stop
        return min(self.start, self.baseline[0]), max(self.stop, self.baseline[1])


@dataclass
class EpochPlan:
    config: ProtocolConfig
    segments: list[Segment]
    rejected: list[dict]
    warnings: list[str]


def event_labels(record, config):
    return config.event_labels or (record.record.event_roles or {}).get(
        config.alignment, []
    )


def sample_spans(lower, upper, boundaries):
    return pairwise((lower, *(point for point in boundaries if lower < point < upper), upper))


def epoch_recording(eeg, config):
    maximum = eeg.data_uv.shape[-1]
    samples = lambda seconds: round(seconds * eeg.sfreq)
    lower, upper = (0, maximum)
    if config.recording_window_s:
        lower, upper = (samples(value) for value in config.recording_window_s)
        if upper > maximum or lower >= upper:
            raise ClinicalError("所选绝对时段超出记录，或短于一个采样点。")
    proposed = []
    rejected = []
    warnings = []
    default_condition = eeg.record.condition or "未标注"
    boundaries = eeg.sample_breaks

    def append(start, stop, condition, label=None, anchor=None, baseline=None):
        number = len(proposed) + len(rejected) + 1
        span = Segment(
            number, start, stop, condition, label, anchor, baseline, (start, stop)
        )
        begin, end = span.bounds
        if (
            start >= stop
            or begin < lower
            or end > upper
            or (baseline and baseline[0] >= baseline[1])
        ):
            rejected.append(
                {
                    "trial": number,
                    "label": label,
                    "reason": "分析窗或基准窗超出记录边界，或短于一个采样点",
                }
            )
        elif bisect_right(boundaries, begin) != bisect_right(boundaries, end - 1):
            rejected.append({
                "trial": number, "label": label, "start_s": begin / eeg.sfreq,
                "reason": "分析窗或基准窗跨越原始试次或源记录断点",
            })
        else:
            proposed.append(span)

    if config.mode == "event_locked":
        selected = set(event_labels(eeg, config))
        if not selected:
            raise ClinicalError("事件对齐需要明确的事件标签或已登记的对齐角色")
        matching = [
            item
            for item in eeg.events
            if item.label in selected and lower <= samples(item.onset_s) < upper
        ]
        if selected.difference(item.label for item in matching):
            warnings.append("当前记录中缺少部分已选事件标签。")
        conditions_by_anchor = {}
        for item in matching:
            conditions_by_anchor.setdefault(samples(item.onset_s), set()).add(item.condition or item.label)
        seen = set()
        for item in matching:
            anchor = samples(item.onset_s)
            if anchor in seen:
                continue
            seen.add(anchor)
            if len(conditions_by_anchor[anchor]) > 1:
                rejected.append({
                    "trial": len(proposed) + len(rejected) + 1,
                    "label": item.label,
                    "start_s": anchor / eeg.sfreq,
                    "reason": "同一事件起点对应不同实验条件，请核对事件标注",
                })
                continue
            start, stop = (anchor + samples(value) for value in config.analysis_window)
            baseline = (
                tuple(anchor + samples(value) for value in config.baseline_window)
                if config.baseline_window
                else None
            )
            append(
                start, stop, item.condition or item.label, item.label, anchor, baseline
            )
    elif config.mode == "interval":
        start = None
        for event in eeg.events:
            if not lower <= samples(event.onset_s) <= upper:
                continue
            if event.label == config.start_event:
                if start:
                    rejected.append(
                        {
                            "trial": len(proposed) + len(rejected) + 1,
                            "label": start.label,
                            "reason": "遇到下一起点时，上一区间仍缺少终点",
                        }
                    )
                start = event
            elif event.label == config.end_event and start:
                append(
                    samples(start.onset_s),
                    samples(event.onset_s),
                    start.condition or eeg.record.condition or start.label,
                    start.label,
                )
                start = None
        if start:
            rejected.append(
                {
                    "trial": len(proposed) + len(rejected) + 1,
                    "label": start.label,
                    "reason": "记录末尾缺少区间终点",
                }
            )
        if not proposed:
            warnings.append("未找到可用的起止事件区间。")
    else:
        window = samples(config.window_seconds)
        hop = window if config.mode == "resting" else samples(config.step_seconds)
        if min(window, hop) <= 0:
            raise ClinicalError("窗长或步长短于一个采样点")
        recognized = {"eyes_open": "睁眼静息", "eyes_closed": "闭眼静息"}
        condition = (
            recognized.get(config.rest_condition, default_condition)
            if config.mode == "resting"
            else default_condition
        )
        for begin, end in sample_spans(lower, upper, boundaries):
            for start in range(begin, end - window + 1, hop):
                append(start, start + window, condition)
        if not proposed:
            warnings.append("连续采样区段短于指定窗长。" if boundaries else "记录短于指定窗长。")
    if len(proposed) < config.min_valid_trials:
        warnings.append(
            f"切窗仅得到 {len(proposed)} 段，低于最低有效数 {config.min_valid_trials}。"
        )
    return EpochPlan(config, proposed, rejected, warnings)


def unique_samples(segments):
    bounds = sorted((item.start, item.stop) for item in segments)
    total = 0
    previous = 0
    for start, stop in bounds:
        total += max(0, stop - max(start, previous))
        previous = max(stop, previous)
    return total


def condition_counts(segments):
    return dict(Counter(segment.condition for segment in segments))
