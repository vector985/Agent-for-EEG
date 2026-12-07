"""Constrained, local routing from a clinical instruction to a typed pipeline."""

import json
import re
from datetime import datetime, timezone
from typing import get_args
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from pydantic import Field, ValidationError

from ..model import NoRedirect
from .contracts import (
    ClinicalError,
    Feature,
    Params,
    ProtocolConfig,
    StatsConfig,
)


class ModelRoute(Params):
    features: list[Feature] = Field(default_factory=list, max_length=5)
    alignment_events: list[str] = Field(default_factory=list, max_length=8)


KNOWN_FEATURES = get_args(Feature)
PAIR_REQUEST = re.compile(
    r"配对|前后|两次访视|治疗前.*治疗后|治疗后.*治疗前|paired|visit\s*1.*visit\s*2",
    re.IGNORECASE,
)
TERMS = {
    "compute_psd": r"频段|功率|功率谱|频谱|\bpsd\b|频率成分.{0,12}(?:能量|最强)|能量.{0,12}频率成分",
    "compute_erp": r"(?<![A-Za-z])erp(?![A-Za-z])|事件相关电位|波幅|潜伏期|平均诱发(?:波|电位)|诱发(?:波形|电位).{0,12}平均",
    "compute_timefreq_erd_ers": r"(?<![A-Za-z])er[ds](?![A-Za-z])|时频|去同步|事件相关同步|同步化|(?:运动|想象|动作|任务).{0,14}(?:节律|频带).{0,16}(?:任务开始前|基线|基准).{0,10}(?:减弱|抑制|弱多少|下降)",
    "compute_connectivity": r"连接|相干|相位锁定|加权相位滞后|相位关系.{0,10}(?:稳|一致|同步)|\bcoherence\b|\bplv\b|\bwpli\b",
    "compute_lateralization": r"侧化|不对称|\bbsi\b|\bli\b",
}
BAND_NAMES = {
    "Delta": "delta|δ",
    "Theta": "theta|θ",
    "Alpha": "alpha|α",
    "Beta": "beta|β",
    "Low-Gamma": "low[ -]?gamma|低伽马|低γ",
}


def _window(text, label):
    number = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))"
    match = re.search(
        label
        + r"\s*[:：]?\s*[\[［(（]\s*"
        + number
        + r"\s*[,，]\s*"
        + number
        + r"\s*[\]］)）]",
        text,
    )
    return (float(match[1]), float(match[2])) if match else None


BASELINE_WINDOW = r"基准窗|基线窗|基准|基线|\bbaseline\b"
ANALYSIS_WINDOW = r"分析窗|\banalysis\b"
EVENT_WINDOW_MENTION = re.compile(rf"{BASELINE_WINDOW}|{ANALYSIS_WINDOW}", re.IGNORECASE)


def event_windows(text):
    """Read explicitly named, event-relative windows without changing the record crop."""
    number = r"([+−-]?(?:\d+(?:\.\d*)?|\.\d+))"
    unit = r"(?:秒(?:钟)?|s)"

    def named(label):
        bracket = _window(text, rf"(?:{label})")
        if bracket is not None:
            return bracket
        match = re.search(
            rf"(?:{label})\s*(?:设为|改为|用|为|采用)?\s*[:：]?\s*(?:从\s*)?"
            rf"{number}\s*(?:{unit})?\s*(?:到|至|~|～|—|–|\bto\b)\s*{number}\s*{unit}(?![A-Za-z])",
            text, re.IGNORECASE,
        )
        return tuple(float(value.replace("−", "-")) for value in match.groups()) if match else None

    baseline, analysis = named(BASELINE_WINDOW), named(ANALYSIS_WINDOW)
    if baseline is None and re.search(BASELINE_WINDOW, text, re.IGNORECASE):
        event = r"(?:事件|刺激|提示|触发)"
        before = re.search(
            rf"{event}(?:开始|出现)?前\s*(\d+(?:\.\d+)?|\.\d+)\s*{unit}"
            rf"(?:\s*(?:到|至)\s*{event}(?:开始|出现|时刻|时))?"
            rf"\s*(?=$|[，,。；;]|(?:作为|用作|做|当作|为)\s*(?:基线|基准))",
            text, re.IGNORECASE,
        )
        if before:
            baseline = (-float(before[1]), 0.0)
    return baseline, analysis


def local_suggestion(instruction, models, event_labels):
    """Only a loopback OpenAI-compatible planner receives this bounded context."""
    url, model = models
    address = urlsplit(url)
    if (
        address.scheme not in {"http", "https"}
        or address.hostname not in {"127.0.0.1", "localhost", "::1"}
        or address.username
        or address.password
        or address.query
        or address.fragment
    ):
        raise ClinicalError("本地规划模型地址必须是回环地址且不含凭据")
    endpoint = url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"
    data = {
        "model": model,
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": "仅输出 JSON 对象，字段 features（工具名数组）、alignment_events（事件标签数组）。只能使用已给出的工具和事件。任务含统计时只选择所需分析工具。没有明确可对应的事件时为空。",
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "instruction": instruction,
                        "allowed_features": KNOWN_FEATURES,
                        "event_labels": sorted(event_labels)[:80],
                    },
                    ensure_ascii=False,
                ),
            },
        ],
    }
    req = Request(
        endpoint,
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with build_opener(ProxyHandler({}), NoRedirect).open(req, timeout=9) as response:
        payload = json.loads(response.read(128 * 1024))
    content = payload["choices"][0]["message"]["content"].strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE)
    plan = ModelRoute.model_validate_json(content)
    return plan.features, [
        item for item in plan.alignment_events if item in event_labels
    ]


def route(instruction, config, eegs, planner=None):
    text = instruction.strip()
    if config.quality_only:
        return config.model_copy(update={
            "features": [], "protocol": config.protocol or ProtocolConfig(),
            "statistics": None, "fallback": False,
        }), [], "local_rules"
    notes = []
    features = list(config.features)
    labels = {e.label for eeg in eegs for e in eeg.events}
    detected = [
        feature
        for feature, pattern in TERMS.items()
        if re.search(pattern, text, re.IGNORECASE)
    ]
    detected_labels = sorted(
        label
        for label in labels
        if len(label) >= 3 and label.casefold() in text.casefold()
    )
    method = "local_rules"
    if planner and text and not config.features:
        try:
            proposed, proposed_labels = local_suggestion(text, planner, labels)
            detected = detected or proposed
            detected_labels = detected_labels or proposed_labels
            method = "local_model_with_schema"
        except (
            OSError,
            ValueError,
            TypeError,
            IndexError,
            AttributeError,
            KeyError,
            ValidationError,
        ):
            notes.append("本地规划模型未返回可校验结果，已转用确定性规则。")
    stats = config.statistics
    if not stats and PAIR_REQUEST.search(text):
        candidates = features or detected
        objective = (
            "compute_timefreq_erd_ers"
            if "compute_timefreq_erd_ers" in candidates
            else (candidates or ["compute_psd"])[0]
        )
        band_match = [
            name
            for name, pattern in BAND_NAMES.items()
            if re.search(pattern, text, re.IGNORECASE)
        ]
        visits = {eeg.record.session_id for eeg in eegs}
        levels = next(
            (
                pair
                for pair in (("pre", "post"), ("ses-01", "ses-02"), ("ses-1", "ses-2"))
                if set(pair).issubset(visits)
            ),
            ("pre", "post"),
        )
        stats = StatsConfig(
            design="paired_visit",
            levels=levels,
            feature=objective,
            band=(band_match or ["Alpha"])[0],
            extra_bands=band_match[1:],
            channels=re.findall(r"\bC[34]\b", text, re.IGNORECASE),
        )
    if not stats and re.search(r"组间|between.group|健康对照", text, re.IGNORECASE):
        available = sorted({eeg.record.group for eeg in eegs if eeg.record.group})
        mentioned = [
            level for level in available if level.casefold() in text.casefold()
        ]
        chosen = mentioned if len(mentioned) == 2 else available
        if len(chosen) == 2:
            stats = StatsConfig(
                design="between_group",
                levels=tuple(chosen),
                feature=(detected or ["compute_psd"])[0],
            )
        else:
            notes.append("组间比较需要两个已确认的分组，请在统计配置中指定。")
    if not stats and re.search(
        r"被试内|条件对比|within.condition|健侧.*患侧|患侧.*健侧", text, re.IGNORECASE
    ):
        available = sorted(
            {e.condition or e.label for eeg in eegs for e in eeg.events}
            | {eeg.record.condition for eeg in eegs if eeg.record.condition}
        )
        mentioned = [
            label for label in available if label.casefold() in text.casefold()
        ]
        if len(mentioned) == 2:
            stats = StatsConfig(
                design="within_condition",
                levels=tuple(mentioned),
                feature=(detected or ["compute_psd"])[0],
            )
        else:
            notes.append("被试内比较需要两个已确认的条件，请在统计配置中选择准确标签。")
    features = list(
        dict.fromkeys(
            features or detected or ([stats.feature] if stats else ["compute_psd"])
        )
    )
    if stats and stats.feature not in features:
        features.append(stats.feature)
    if stats and not config.statistics and stats.feature == "compute_erp":
        stats = stats.model_copy(update={"band": None})
    mentions_laterality = re.search(r"患侧|健侧|affected", text, re.IGNORECASE)
    if mentions_laterality and any(not eeg.record.side for eeg in eegs):
        notes.append(
            "部分记录未登记患侧，按电极左右报告；未将 C3/C4 推定为患侧或健侧。"
        )
    protocol = config.protocol
    if protocol is None:
        wants_events = any(
            tool in features for tool in ("compute_erp", "compute_timefreq_erd_ers")
        )
        if re.search(r"静息|\brest(?:ing)?\b|睁眼|闭眼", text, re.IGNORECASE):
            condition = (
                "eyes_closed"
                if "闭眼" in text
                else "eyes_open"
                if "睁眼" in text
                else "unspecified"
            )
            protocol = ProtocolConfig(mode="resting", rest_condition=condition)
        elif wants_events or detected_labels:
            patterns = {
                "stimulus_onset": r"刺激|cue|onset|运动想象",
                "button_response": r"按键|button",
                "movement_end": r"动作结束|movement.end",
                "bci_last_detection": r"末次检测|last.detection",
            }
            role = next(
                (
                    role
                    for role, pattern in patterns.items()
                    if re.search(pattern, text, re.IGNORECASE)
                ),
                "custom",
            )
            try:
                baseline, analysis = event_windows(text)
                protocol = ProtocolConfig(
                    mode="event_locked",
                    alignment=role,
                    event_labels=detected_labels,
                    baseline_window=baseline,
                    analysis_window=analysis or (0, 2),
                )
            except ValidationError:
                notes.append("指令里的分析窗或基准窗不合法。请在协议面板核对输入。")
                protocol = ProtocolConfig(
                    mode="event_locked", alignment=role, event_labels=detected_labels
                )
            if not protocol.baseline_window:
                notes.append(
                    "基准窗需要在协议中明确设置；自然语言路由不会替研究者选择基准。"
                )
        else:
            protocol = ProtocolConfig()
    return (
        config.model_copy(
            update={"features": features, "protocol": protocol, "statistics": stats}
        ),
        notes,
        method,
    )


def select_records(catalog, selected, instruction):
    aliases = {item.subject_id.casefold() for item in catalog if item.subject_id}
    mentioned = {
        item
        for item in aliases
        if re.search(
            r"(?<![a-z0-9])" + re.escape(item) + r"(?![a-z0-9])",
            instruction,
            re.IGNORECASE,
        )
    }
    if mentioned:
        return [
            item
            for item in catalog
            if item.subject_id and item.subject_id.casefold() in mentioned
        ]
    if selected:
        indexed = {item.id: item for item in catalog}
        unknown = set(selected) - indexed.keys()
        if unknown:
            raise ClinicalError("记录目录已更新，请重新选择记录")
        return [indexed[record_id] for record_id in dict.fromkeys(selected)]
    raise ClinicalError("请选择记录，或在指令中填写已列出的受试者编号")


def utc_now():
    return datetime.now(timezone.utc).isoformat()
