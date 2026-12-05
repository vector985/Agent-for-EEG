"""Turn a local dialogue request into an explicit, reviewable EEG plan."""

import re
from collections import Counter, defaultdict
from uuid import uuid4

from .agent import BAND_NAMES, PAIR_REQUEST, TERMS, _window, route
from .contracts import ClinicalError, PipelineConfig, ProtocolConfig
from .ingest import catalog_summary, ingest_metadata, record_version
from .pipeline import DISPLAY, EVENT_FEATURES, FEATURE_FIELDS

SUBJECT = re.compile(
    r"(?<![A-Za-z0-9])(?:[SDP]\d{2,5}|sub-[A-Za-z0-9-]+)(?![A-Za-z0-9])", re.IGNORECASE
)
CHANNEL = re.compile(
    r"(?<![A-Za-z0-9])(?:FP|AF|FC|FT|CP|TP|PO|F|C|T|P|O|M|A|I)(?:\d{1,3}|Z)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
QC_THRESHOLD = re.compile(
    r"(眼电|EOG|EEG|伪迹|质控|峰峰)?\s*(?:的)?(?:峰峰)?阈值\s*(?:改为|设为|调到|[:：=])?\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
VISITS = {"pre": "治疗前", "post": "治疗后"}
PROTOCOLS = {
    "sliding": "连续滑窗",
    "resting": "静息态分段",
    "event_locked": "事件对齐",
    "interval": "起止区间",
}


ALL_RECORDS = re.compile(
    r"全部|所有|全体|全库|全量|整批|批量|整个(?:数据|目录|队列)|\ball\b", re.IGNORECASE
)
COMPARISONS = {
    "paired_visit": "配对访视",
    "between_group": "组间",
    "within_condition": "被试内",
}


def scope(catalog, selected_ids, instruction, *, default_all=False):
    by_id = {item.id: item for item in catalog}
    names = {
        item.subject_id.casefold(): item.subject_id
        for item in catalog
        if item.subject_id
    }
    mentioned = {
        name
        for name in names
        if re.search(
            r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?![A-Za-z0-9])",
            instruction,
            re.IGNORECASE,
        )
    }
    unknown = {name.casefold() for name in SUBJECT.findall(instruction)} - names.keys()
    if unknown:
        raise ClinicalError(
            "本地目录找不到 "
            + "、".join(name.upper() for name in sorted(unknown))
            + "。请核对病例编号。"
        )
    selected = [by_id[key] for key in selected_ids if key in by_id]
    if len(selected) != len(selected_ids):
        raise ClinicalError("病例目录已变化，请重新选择记录。")
    if not mentioned and (
        ALL_RECORDS.search(instruction) or default_all and not selected
    ):
        selected = list(catalog)
    if mentioned:
        # Reuse an exact recording selection for the same subject until asked to change scope.
        retained = {row.subject_id.casefold() for row in selected if row.subject_id}
        if retained != mentioned:
            candidates = [
                item
                for item in catalog
                if item.subject_id and item.subject_id.casefold() in mentioned
            ]
            if not PAIR_REQUEST.search(instruction) and not re.search(
                r"治疗前|治疗后|\bpre\b|\bpost\b", instruction, re.IGNORECASE
            ):
                groups = defaultdict(list)
                for item in candidates:
                    groups[item.subject_id].append(item)
                if any(len(items) > 1 for items in groups.values()):
                    raise ClinicalError(
                        "该病例有多份记录，请在病例选择中指定访视，或说明要做访视对比。"
                    )
            selected = candidates
    wants_pair = bool(PAIR_REQUEST.search(instruction))
    if wants_pair:
        subjects = {row.subject_id for row in selected if row.subject_id}
        exact = {row.id for row in selected}
        selected = [
            row for row in catalog if row.subject_id in subjects or row.id in exact
        ]
    elif selected and re.search(
        r"治疗前|治疗后|\bpre\b|\bpost\b", instruction, re.IGNORECASE
    ):
        wanted = (
            "post"
            if re.search(r"治疗后|\bpost\b", instruction, re.IGNORECASE)
            else "pre"
        )
        subjects = {row.subject_id for row in selected if row.subject_id}
        selected = [
            row
            for row in catalog
            if row.subject_id in subjects and row.session_id == wanted
        ]
        if not selected:
            raise ClinicalError(
                "所选病例缺少" + VISITS[wanted] + "记录。可打开病例选择查看可用访视。"
            )
    if not mentioned and not re.search(
        r"组间|组对比|比较.*组|两组|between.group", instruction, re.IGNORECASE
    ):
        group = {
            row.group
            for row in catalog
            if row.group
            and re.search(
                r"(?<![a-z\d])" + re.escape(row.group) + r"(?![a-z\d])",
                instruction,
                re.IGNORECASE,
            )
        }
        if len(group) == 1:
            selected = [row for row in selected if row.group in group]
            if not selected:
                raise ClinicalError("当前数据范围无该分组的记录。请调整数据范围。")
    return selected


def read_only_intent(text):
    if re.search(
        r"(?:目前|现在)?(?:能做什么|怎么用|使用帮助)|^(?:hi|hello|你好|您好)[\s!！。]*$",
        text,
        re.IGNORECASE,
    ):
        return "help"
    if re.search(
        r"(?:盘点|核对|检查|查看).{0,14}(?:覆盖|缺失|缺项)|(?:访视|元数据).{0,10}(?:覆盖|齐不齐|缺失)|谁.*缺.*(?:记录|访视)",
        text,
        re.IGNORECASE,
    ) and not _feature_intent(text):
        return "coverage"
    if re.search(
        r"目录|概览|盘点|清点|有多少|有哪些|多少[份名]|列出|一览|catalog|inventory",
        text,
        re.IGNORECASE,
    ) and not _feature_intent(text):
        return "catalog"
    return None


def suggested_comparison(instruction, suggestion):
    if (
        suggestion
        and suggestion.action == "analysis"
        and suggestion.comparison
        and re.search(
            r"比较|对比|差异|变化|改善|compare|difference", instruction, re.IGNORECASE
        )
        and not re.search(r"仅|只看|只分析|取消统计", instruction)
    ):
        return suggestion.comparison
    return None


def catalog_facts(records, intent):
    summary = catalog_summary(records)

    def counts(items, labels):
        return "、".join(
            f"{labels.get(label, label)} {count} 份"
            for label, count in sorted(items.items())
        )

    facts = {
        "records": ("EEG 记录数", summary["records"]),
        "subjects": ("已登记受试者数", summary["subjects"]),
        "visits": (
            "访视分布",
            counts(summary["sessions"], {**VISITS, "unknown": "未标注"}) or "无记录",
        ),
        "groups": (
            "分组分布",
            counts(summary["groups"], {"unknown": "未标注"}) or "无记录",
        ),
    }
    if intent == "coverage":
        by_subject = defaultdict(set)
        for record in records:
            if record.subject_id:
                by_subject[record.subject_id].add(record.session_id)
        present = {row.session_id for row in records}
        target = next(
            (
                set(pair)
                for pair in (("ses-01", "ses-02"), ("ses-1", "ses-2"))
                if present & set(pair)
            ),
            set(VISITS),
        )
        coverage = Counter(
            tuple(sorted(target - visits)) for visits in by_subject.values()
        )
        facts["paired"] = ("访视配对完整的受试者数", coverage.pop((), 0))
        if coverage:
            facts["missing_visits"] = (
                "缺失访视分布",
                "；".join(
                    "、".join(VISITS.get(visit, visit) for visit in absent)
                    + f" {count} 名"
                    for absent, count in sorted(coverage.items())
                ),
            )
        missing_fields = []
        for label, field in (
            ("受试者编号", "subject_id"),
            ("访视", "session_id"),
            ("实验条件", "condition"),
            ("组别", "group"),
        ):
            missing = sum(not getattr(row, field) for row in records)
            if missing:
                missing_fields.append(f"{label} {missing} 份")
        if missing_fields:
            facts["missing_fields"] = ("未标注字段", "、".join(missing_fields))
    return facts


def _missing(field, message, options=None):
    return {"field": field, "message": message, "options": options or []}


def _preflight(records, metadata, config):
    blockers = []
    protocol = config.protocol
    if protocol.recording_window_s and any(
        round(protocol.recording_window_s[1] * eeg.sfreq)
        > round(eeg.duration * eeg.sfreq)
        or round(protocol.recording_window_s[0] * eeg.sfreq)
        >= round(protocol.recording_window_s[1] * eeg.sfreq)
        for eeg in metadata
    ):
        blockers.append(
            _missing(
                "recording_window",
                "指定时段超出至少一份记录的可用范围，或短于一个采样点。",
            )
        )
    if EVENT_FEATURES.intersection(config.features):
        if protocol.mode != "event_locked":
            blockers.append(_missing("protocol", "ERP 与 ERD/ERS 需要事件对齐切窗。"))
        if not protocol.baseline_window:
            blockers.append(
                _missing("baseline_window", "请给出基准窗，单位为秒。例如 [-0.5, 0]。")
            )
    if protocol.mode == "event_locked":
        available = [
            {
                e.label
                for e in eeg.events
                if not e.label.upper().startswith(("BAD", "EDGE"))
            }
            for eeg in metadata
        ]
        required = [
            set(
                protocol.event_labels
                or (record.event_roles or {}).get(protocol.alignment, [])
            )
            for record in records
        ]
        options = sorted(set.intersection(*available)) if available else []
        if not all(
            wanted.issubset(present) if protocol.event_labels else wanted & present
            for wanted, present in zip(required, available)
        ):
            message = "请选择各记录共有的事件标签。"
            if not options:
                message = (
                    "所选记录没有可共同核验的事件标签。请选择单份记录或先做频域分析。"
                )
            blockers.append(_missing("event_label", message, options[:24]))
        if (
            protocol.baseline_window
            and any(
                not any(
                    e.label in wanted
                    and e.onset_s
                    + min(protocol.baseline_window[0], protocol.analysis_window[0])
                    >= 0
                    and e.onset_s
                    + max(protocol.baseline_window[1], protocol.analysis_window[1])
                    <= eeg.duration
                    for e in eeg.events
                )
                for eeg, wanted in zip(metadata, required)
            )
            and not any(item["field"] == "event_label" for item in blockers)
        ):
            blockers.append(
                _missing(
                    "window",
                    "至少一份记录没有同时覆盖基准窗和分析窗的事件。请调整窗口。",
                )
            )
    for feature in config.features:
        params = getattr(config, FEATURE_FIELDS[feature])
        for eeg in metadata:
            available = {
                name
                for name, kind in zip(eeg.channels, eeg.channel_types)
                if kind == "eeg"
            }
            if params.channels and not set(params.channels).issubset(available):
                absent = sorted(set(params.channels) - available)
                blockers.append(
                    _missing(
                        "channels",
                        f"{eeg.record.subject_id or '当前记录'} 缺少导联 {'、'.join(absent)}。",
                    )
                )
                break
            if hasattr(params, "pairs") and not any(
                set(pair).issubset(available) for pair in params.pairs
            ):
                blockers.append(
                    _missing(
                        "channels",
                        f"{eeg.record.subject_id or '当前记录'} 没有指标所需的导联配对。",
                    )
                )
                break
    stats = config.statistics
    if stats and stats.design == "paired_visit":
        visits = defaultdict(set)
        for row in records:
            if row.subject_id and row.session_id:
                visits[row.subject_id].add(row.session_id)
        if not any(set(stats.levels).issubset(value) for value in visits.values()):
            named = " / ".join(VISITS.get(level, level) for level in stats.levels)
            present, target = {row.session_id for row in records}, set(stats.levels)
            absent = target - present
            reason = (
                "未找到 "
                + "、".join(VISITS.get(level, level) for level in sorted(absent))
                + "记录。"
                if absent
                else "两个访视间没有可匹配的受试者。"
            )
            blockers.insert(
                0,
                _missing("visits", reason + "配对比较需要同一受试者的 " + named + "。"),
            )
    elif (
        stats
        and stats.design == "between_group"
        and not set(stats.levels).issubset({row.group for row in records})
    ):
        blockers.insert(
            0,
            _missing("groups", "当前选择缺少已登记的比较组，请核对分组与病例范围。"),
        )
    if stats and stats.design == "within_condition":
        conditions = {
            event.condition or event.label for eeg in metadata for event in eeg.events
        }
        conditions |= {row.condition for row in records}
        if not set(stats.levels).issubset(conditions):
            blockers.insert(
                0,
                _missing(
                    "conditions", "所选记录缺少已登记的比较条件，请核对事件和条件标签。"
                ),
            )
    return blockers


def _comparison_notes(instruction, config):
    if config.statistics:
        return []
    if re.search(
        r"组间|between.group|健康对照|被试内|条件对比|within.condition",
        instruction,
        re.IGNORECASE,
    ):
        return [
            _missing("comparison", "还未确认两个比较对象。请明确说出组别或条件标签。")
        ]
    return []


def _feature_intent(text):
    detected = [
        name
        for name, pattern in TERMS.items()
        if re.search(pattern, text, re.IGNORECASE)
    ]
    if (
        "compute_timefreq_erd_ers" in detected
        and "compute_psd" in detected
        and not re.search(
            r"频段功率|功率谱|频谱|\bpsd\b|绝对功率|相对功率", text, re.IGNORECASE
        )
    ):
        detected.remove("compute_psd")
    return detected


def _parameters(config, instruction, channels, bands):
    data = config.model_dump()
    for feature in config.features:
        field = FEATURE_FIELDS[feature]
        current = data[field]
        if channels:
            if feature in {"compute_connectivity", "compute_lateralization"}:
                pairs = [
                    pair for pair in current["pairs"] if set(pair).issubset(channels)
                ]
                if (
                    feature == "compute_connectivity"
                    and len(channels) == 2
                    and not pairs
                ):
                    pairs = [tuple(channels)]
                if not pairs:
                    raise ClinicalError(
                        "所选导联没有组成该指标要求的通道对，请指定配对，例如 C3/C4。"
                    )
                current["pairs"] = pairs
            else:
                current["channels"] = channels
        if bands and feature != "compute_erp":
            current["bands"] = bands
    stats = data["statistics"]
    if stats:
        if channels:
            if stats["feature"] in {"compute_connectivity", "compute_lateralization"}:
                field = FEATURE_FIELDS[stats["feature"]]
                stats["channels"] = ["–".join(pair) for pair in data[field]["pairs"]]
            else:
                stats["channels"] = channels
        if bands and stats["feature"] != "compute_erp":
            stats["band"], *stats["extra_bands"] = bands
    threshold = QC_THRESHOLD.search(instruction)
    if threshold:
        field = (
            "eog_peak_to_peak_uv"
            if (threshold[1] or "").lower() in {"眼电", "eog"}
            else "artifact_peak_to_peak_uv"
        )
        data["qc"][field] = float(threshold[2])
    return PipelineConfig.model_validate(data)


def build_plan(
    records,
    instruction,
    previous=None,
    *,
    action=None,
    resolving=None,
    suggestion=None,
    model_note=None,
    followup=False,
    followup_levels=None,
    followup_notes=(),
):
    base = PipelineConfig.model_validate(previous or {"fallback": False})
    metadata = [ingest_metadata(item, base.ingest) for item in records]
    text = instruction.strip()
    detected = _feature_intent(text) or (suggestion.features if suggestion else [])
    if followup and not detected:
        detected = ["compute_psd", "compute_connectivity", "compute_lateralization"]
    patient_ids = {row.subject_id.upper() for row in records if row.subject_id}
    available_channels = {name for row in metadata for name in row.channels}
    channel_mentions = []
    for match in CHANNEL.finditer(text):
        name = match.group().upper()
        preceding = text[:match.start()].rstrip()
        channel_is_explicit = preceding.endswith(("导联", "电极", "通道"))
        if name not in patient_ids or name in available_channels or channel_is_explicit:
            channel_mentions.append(name)
    channels = list(dict.fromkeys(channel_mentions))
    bands = [
        name
        for name, pattern in BAND_NAMES.items()
        if re.search(pattern, text, re.IGNORECASE)
    ]
    note = [model_note] if model_note else []
    routing_text = text
    if followup:
        routing_text += " 治疗前后配对"
        note.extend(followup_notes)
        note.append("按患者配对比较 EEG，并结合质控及临床随访复核。")
    comparison = suggested_comparison(text, suggestion)
    if comparison and not (
        PAIR_REQUEST.search(text)
        or re.search(r"组间|被试内|条件对比|取消统计|只看治疗[前后]", text)
    ):
        routing_text += " " + COMPARISONS[comparison]
    if action == "use_psd":
        detected = ["compute_psd"]
        psd = base.psd
        if "compute_timefreq_erd_ers" in base.features:
            psd = psd.model_copy(
                update={
                    "channels": base.timefreq.channels,
                    "bands": base.timefreq.bands,
                }
            )
        elif "compute_erp" in base.features:
            psd = psd.model_copy(update={"channels": base.erp.channels})
        base = base.model_copy(
            update={
                "features": detected,
                "statistics": None,
                "protocol": ProtocolConfig(),
                "psd": psd,
            }
        )
        note.append("沿用当前病例与质控规则，改为频域分析。")
    elif detected:
        wants_event = bool(EVENT_FEATURES.intersection(detected))
        wanted = (
            list(dict.fromkeys([*base.features, *detected]))
            if re.search(r"加上|再加|也算|同时加", text)
            else detected
        )
        stats = base.statistics
        if stats and stats.feature not in wanted:
            stats = None
        protocol = base.protocol
        if (wants_event and (not protocol or protocol.mode != "event_locked")) or (
            not EVENT_FEATURES.intersection(wanted)
            and protocol
            and protocol.mode == "event_locked"
            and resolving
            and re.search(r"先|只|改|换", text)
        ):
            protocol = None
        base = base.model_copy(
            update={"features": wanted, "statistics": stats, "protocol": protocol}
        )
    if (
        PAIR_REQUEST.search(routing_text)
        or re.search(r"组间|被试内|条件对比", routing_text)
        or re.search(r"单次访视|单访视|取消统计|只看治疗[前后]|只分析治疗[前后]", text)
    ):
        base = base.model_copy(update={"statistics": None})
    if re.search(r"静息|睁眼|闭眼", text) and not re.search(r"基准窗|基线窗", text):
        rest = (
            "eyes_closed"
            if "闭眼" in text
            else "eyes_open"
            if "睁眼" in text
            else "unspecified"
        )
        base = base.model_copy(
            update={"protocol": ProtocolConfig(mode="resting", rest_condition=rest)}
        )
    if (
        suggestion
        and suggestion.protocol in {"sliding", "resting"}
        and not base.protocol
        and not EVENT_FEATURES.intersection(base.features)
    ):
        base = base.model_copy(
            update={"protocol": ProtocolConfig(mode=suggestion.protocol)}
        )
    resolved, notes, method = route(routing_text, base, metadata)
    if followup_levels and resolved.statistics and resolved.statistics.design == "paired_visit":
        resolved = resolved.model_copy(update={"statistics": resolved.statistics.model_copy(update={"levels": followup_levels})})
    if suggestion:
        method = "provider_model_with_schema"
    protocol = resolved.protocol
    labels = sorted(
        {
            e.label
            for eeg in metadata
            for e in eeg.events
            if len(e.label) >= 2
            and (
                e.label.casefold() == text.casefold()
                or len(e.label) >= 3
                and e.label.casefold() in text.casefold()
            )
        }
    )
    baseline = _window(text, r"(?:基准窗|基线窗|baseline)")
    analysis = _window(text, r"(?:分析窗|analysis)")
    absolute = (
        re.search(
            r"(?<![\d.])(?:第\s*)?(\d+(?:\.\d+)?)\s*(分钟|秒|mins?|s)?\s*(?:到|至|[-–—~～]|to)\s*(?:第\s*)?(\d+(?:\.\d+)?)\s*(分钟|秒|mins?|s)(?![A-Za-z])",
            text,
            re.IGNORECASE,
        )
        if not (baseline or analysis)
        else None
    )
    if not baseline and resolving == "baseline_window":
        baseline = _window(
            "基准窗" + (text if text.startswith("[") else f"[{text}]"), r"基准窗"
        )
    updates = {}
    if protocol.mode == "event_locked" or EVENT_FEATURES.intersection(
        resolved.features
    ):
        if labels:
            updates["event_labels"] = labels
        if baseline:
            updates["baseline_window"] = baseline
        if analysis:
            updates["analysis_window"] = analysis
    if updates:
        updates["mode"] = "event_locked"
        protocol = ProtocolConfig.model_validate({**protocol.model_dump(), **updates})
    if absolute:

        def seconds(value, unit):
            return float(value) * (60 if unit.lower() in {"分钟", "min", "mins"} else 1)

        window = (
            seconds(absolute[1], absolute[2] or absolute[4]),
            seconds(absolute[3], absolute[4]),
        )
        protocol = ProtocolConfig.model_validate(
            {**protocol.model_dump(), "recording_window_s": window}
        )
    config = _parameters(
        resolved.model_copy(update={"protocol": protocol}),
        text,
        channels,
        bands,
    )
    blockers = _preflight(records, metadata, config) + _comparison_notes(
        routing_text, config
    )
    return {
        "id": uuid4().hex,
        "instruction": text,
        "records": [r.public() for r in records],
        "versions": [record_version(r) for r in records],
        "config": config.model_dump(mode="json"),
        "routing": method,
        "notes": list(dict.fromkeys([*note, *notes])),
        "blockers": blockers,
        "features": [DISPLAY[name] for name in config.features],
        "protocol": PROTOCOLS[config.protocol.mode],
    }


def validate_plan(plan, records):
    try:
        versions = [record_version(row) for row in records]
    except OSError as exc:
        raise ClinicalError("源文件已变化，请重新生成计划。") from exc
    if versions != plan["versions"]:
        raise ClinicalError("病例文件、事件或访视信息已变化，请重新生成计划。")
    if plan["blockers"]:
        raise ClinicalError("请先补齐计划中的缺项。")
    return PipelineConfig.model_validate(plan["config"])


def result_facts(payload):
    rows = payload["records"]
    tools = list(
        dict.fromkeys(
            DISPLAY[name]
            for item in rows
            for name in item.get("features", {})
            if name in DISPLAY
        )
    )
    facts = {
        "records": ("处理记录数", len(rows)),
        "tools": ("已完成指标", "、".join(tools) or "无，需复核"),
    }
    unavailable = [row for row in rows if not row.get("features")]
    if unavailable:
        facts["usable"] = (
            "有可用指标的记录",
            f"{len(rows) - len(unavailable)}/{len(rows)}",
        )
    reasons = list(
        dict.fromkeys(
            reason
            for row in rows
            for reason in (row.get("error"), *row.get("skipped", {}).values())
            if reason
        )
    )
    if reasons:
        facts["limits"] = ("需要复核", "；".join(reasons[:2]))
    stats = payload.get("statistics")
    if stats:
        facts["subjects"] = ("统计纳入受试者数", stats["effective_subjects"])
        if stats.get("mean_difference") is not None:
            before, after = stats["comparison"]
            label = f"{VISITS.get(after, after)}减{VISITS.get(before, before)}"
            band = f"，{stats['band']} 频段" if stats.get("band") else ""
            unit = stats.get("unit") or ""
            facts["difference"] = (
                "观察到的平均差值",
                f"{label}{band}，{stats['mean_difference']:.4g} {unit}".strip(),
            )
        if stats.get("warning"):
            facts["warning"] = ("统计提示", stats["warning"])
    return facts


def result_intro(payload):
    rows = payload["records"]
    usable = sum(bool(row.get("features")) for row in rows)
    if not usable:
        return "这次没有得到可用的 EEG 指标。请先查看质控和剔除原因。"
    if usable < len(rows) or any(row.get("skipped") for row in rows):
        return "已得到部分 EEG 指标。请先核对缺失的记录或指标再比较。"
    return "已完成 EEG 分析。可以查看指标、纳入情况和质控依据。"


def explanation_facts(payload, text, related_plan=None):
    if related_plan and related_plan["blockers"] and re.search(r"为什么|原因", text):
        return (
            "explain",
            {
                "blockers": (
                    "待补充内容",
                    " ".join(item["message"] for item in related_plan["blockers"]),
                )
            },
            None,
        )
    if not payload:
        return "explain", {"status": ("运行状态", "当前对话还没有已完成的分析")}, None
    if re.search(r"质控|伪迹|排除|保留", text):
        qc = [item["qc"] for item in payload["records"] if item.get("qc")]
        reason = next(
            (entry["reason"] for row in qc for entry in row["trial_exclusions"]), None
        )
        facts = {
            "retained": ("保留片段数", sum(item["retained_trials"] for item in qc)),
            "total": ("原始片段数", sum(item["raw_trials"] for item in qc)),
        }
        if reason:
            facts["example"] = ("剔除原因示例", reason)
        return "qc", facts, "qc"
    if re.search(r"为什么|原因", text):
        skipped = list(
            dict.fromkeys(
                reason
                for row in payload["records"]
                for reason in row.get("skipped", {}).values()
            )
        )
        if skipped:
            return (
                "explain",
                {"limits": ("执行时记录的限制", " ".join(skipped))},
                "trace",
            )
    return (
        "result",
        result_facts(payload),
        "report" if re.search(r"报告|复现|方法", text) else "chart",
    )
