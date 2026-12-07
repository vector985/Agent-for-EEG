"""Validated execution, fallback decisions and reproducible local reports."""

from math import isfinite
from pathlib import Path
from time import perf_counter

from ..engine import VERSION, encode, write_atomic
from .agent import route, utc_now
from .contracts import FEATURE_CONTRACTS, ClinicalError, ProtocolConfig
from .features import FEATURE_TOOLS
from .ingest import ingest_metadata, ingest_recording
from .protocol import EpochPlan, epoch_recording
from .qc import audit_epochs, preprocess
from .report_profiles import TITLES
from .skill_evidence import run_evidence
from .skills import skill_snapshot
from .statistics import clinical_statistics, plot_statistics
from .waveform import write_waveforms
from .word_report import save_word_report, select_word_fields, word_filename
from .workflow import review_summary, workflow_steps

FEATURE_FIELDS = {
    "compute_psd": "psd",
    "compute_erp": "erp",
    "compute_timefreq_erd_ers": "timefreq",
    "compute_connectivity": "connectivity",
    "compute_lateralization": "lateralization",
}
EVENT_FEATURES = {"compute_erp", "compute_timefreq_erd_ers"}
FALLBACKS = ("compute_psd", "compute_connectivity", "compute_lateralization")


class RunCancelled(Exception):
    """Stop before opening another recording or publishing the final report."""

DISPLAY = {
    "compute_psd": "频段功率",
    "compute_erp": "ERP",
    "compute_timefreq_erd_ers": "ERD/ERS",
    "compute_connectivity": "功能连接",
    "compute_lateralization": "空间侧化",
}


def _write(output, name, value):
    write_atomic(output / name, encode(value))


def _trace_record(trace, stage, status, detail, recording=None):
    item = {"stage": stage, "status": status, "time": utc_now(), "detail": detail}
    if recording:
        item["recording_id"] = recording.id
        item["subject_id"] = recording.subject_id
        item["session_id"] = recording.session_id
    trace(item)


def _review(trace, step, status, finding, record=None):
    _trace_record(
        trace, "review_step", status, {"step": step, "finding": finding}, record
    )


def _snapshot(eeg, config):
    record = eeg.record
    return {
        **record.public(),
        "record_sha256": eeg.source_sha256,
        "events_sha256": eeg.event_sha256,
        "canonical": {
            "signal_unit": eeg.signal_unit,
            "sfreq": eeg.sfreq,
            "channels": eeg.channels,
            "reference": eeg.reference,
            "event_count": len(eeg.events),
            **({"source_unit": eeg.source_unit} if eeg.source_unit else {}),
            **({"boundary_samples": list(eeg.sample_breaks)} if eeg.sample_breaks else {}),
        },
        "requested_protocol": config.protocol.model_dump(mode="json"),
    }


def _feature_config(config, name):
    return getattr(config, FEATURE_FIELDS[name])


def _run_features(
    names, eeg, segments, protocol, config, audit, trace, *, alternate=False
):
    output = {}
    skipped = {}
    for name in names:
        step = f"fallback:{name}" if alternate else name
        params = _feature_config(config, name)
        contract = FEATURE_CONTRACTS[name]
        detail = {
            "tool": name,
            "required_inputs": contract.required_inputs,
            "params": params.model_dump(mode="json"),
            "mode": protocol.mode,
            "valid_segments": len(segments),
            "conditions": audit["condition_counts"],
        }
        _trace_record(trace, "validate_contract", "checking", detail, eeg.record)
        try:
            result = FEATURE_TOOLS[name](eeg, segments, protocol, params)
        except ClinicalError as exc:
            skipped[name] = str(exc)
            _trace_record(
                trace,
                "validate_contract",
                "skipped",
                {**detail, "reason": str(exc)},
                eeg.record,
            )
            _review(trace, step, "skipped", str(exc), eeg.record)
            continue
        rows = result["rows"]
        if not rows or any(not isfinite(row["value"]) or not row["unit"] for row in rows):
            reason = "指标缺少有效数值或单位，需复核。"
            skipped[name] = reason
            _trace_record(trace, "compute_feature", "invalid", {"tool": name, "reason": reason}, eeg.record)
            _review(trace, step, "skipped", reason, eeg.record)
        else:
            result["protocol_mode"] = protocol.mode
            result["qc_condition_counts"] = audit["condition_counts"]
            output[name] = result
            _trace_record(
                trace,
                "compute_feature",
                "complete",
                {
                    "tool": name,
                    "outcomes": len(result["rows"]),
                    "warnings": result["warnings"],
                    "method": result["method"],
                },
                eeg.record,
            )
            warnings = result["warnings"]
            _review(
                trace,
                step,
                "warning" if warnings else "complete",
                warnings[0] if warnings else f"已核对 {len(rows)} 条结果的数值和单位。",
                eeg.record,
            )
    return output, skipped


def _fallback(eeg, config, names, plan, channel_audit, trace):
    protocol = config.protocol
    if protocol.mode in {"event_locked", "interval"}:
        protocol = ProtocolConfig(
            mode="resting"
            if (eeg.record.condition or "").casefold()
            in {
                "rest",
                "resting",
                "eyes_closed",
                "eyes_open",
                "静息",
                "闭眼静息",
                "睁眼静息",
            }
            else "sliding",
            window_seconds=4,
            step_seconds=4,
            min_valid_trials=config.protocol.min_valid_trials,
            recording_window_s=config.protocol.recording_window_s,
        )
        try:
            plan = epoch_recording(eeg, protocol)
        except ClinicalError as error:
            plan = EpochPlan(protocol, [], [], [str(error)])
    # Alternative estimates may include additional channels. Reassess them using
    # the whole montage rather than inheriting windows cleared for a subset.
    segments, audit = audit_epochs(eeg, plan, config.qc, channel_audit)
    _trace_record(
        trace,
        "fallback_protocol",
        "complete",
        {
            "protocol_config": protocol.model_dump(mode="json"),
            "retained_trials": audit["retained_trials"],
            "trial_exclusions": audit["trial_exclusions"],
        },
        eeg.record,
    )
    features, skipped = _run_features(
        names, eeg, segments, protocol, config, audit, trace, alternate=True
    )
    return features, skipped, protocol, audit


def _analysis_channels(eeg, config):
    selected = set()
    available = {name for name, kind in zip(eeg.channels, eeg.channel_types) if kind == "eeg"}
    for tool in config.features:
        params = _feature_config(config, tool)
        if hasattr(params, "pairs"):
            selected.update(channel for pair in params.pairs if set(pair) <= available for channel in pair)
        elif params.channels:
            selected.update(params.channels)
        else:
            return None
    return selected


def _analyze_record(eeg, config, trace, output):
    snapshot = _snapshot(eeg, config)
    protocol_error = None
    try:
        plan = epoch_recording(eeg, config.protocol)
    except ClinicalError as exc:
        protocol_error = str(exc)
        plan = EpochPlan(config.protocol, [], [], [protocol_error])
    _trace_record(
        trace,
        "protocol",
        "warning" if protocol_error else "complete",
        {
            "protocol_config": config.protocol.model_dump(mode="json"),
            "candidate_segments": len(plan.segments),
            "rejected_before_qc": plan.rejected,
            "warnings": plan.warnings,
        },
        eeg.record,
    )
    _review(
        trace,
        "protocol",
        "skipped"
        if not plan.segments
        else "warning"
        if plan.rejected or plan.warnings
        else "complete",
        protocol_error
        or f"可切分 {len(plan.segments)} 个片段，切分阶段排除 {len(plan.rejected)} 个。",
        eeg.record,
    )
    try:
        prepared, initial = preprocess(eeg, config.qc)
    except ClinicalError as exc:
        _trace_record(trace, "qc", "skipped", {"reason": str(exc)}, eeg.record)
        _review(trace, "qc", "skipped", str(exc), eeg.record)
        return {
            **eeg.record.public(),
            "canonical": eeg.metadata(),
            "error": str(exc),
            "features": {},
            "snapshot": snapshot,
            "observations": [],
        }
    segments, audit = audit_epochs(
        prepared, plan, config.qc, initial, analysis_channels=_analysis_channels(prepared, config),
    )
    try:
        waveform = write_waveforms(
            output / f"waveform-{eeg.record.id}.npz", eeg, prepared
        )
    except OSError:
        waveform = None
        audit["warnings"].append("无法写入波形预览，本次质控和指标结果仍可查阅。")
    _trace_record(trace, "qc", "complete" if segments else "warning", audit, eeg.record)
    _review(
        trace,
        "qc",
        "warning"
        if audit["warnings"]
        or len(segments) < audit["raw_trials"]
        or audit["channel_actions"]
        else "complete",
        f"保留 {len(segments)} / {audit['raw_trials']} 个片段和 {audit['retained_channels']} / {audit['raw_channels']} 个 EEG 导联。",
        eeg.record,
    )
    features, skipped = _run_features(
        config.features, prepared, segments, config.protocol, config, audit, trace
    )
    decision = None
    alternative = None
    event_blocked = EVENT_FEATURES.intersection(skipped)
    if config.fallback and (event_blocked or (protocol_error and not features)):
        candidates = tuple(name for name in FALLBACKS if name not in features)
        completed, unavailable, alt_protocol, alt_audit = _fallback(
            prepared, config, candidates, plan, initial, trace
        )
        features.update(completed)
        decision = {
            "reason": {name: skipped[name] for name in sorted(event_blocked)}
            or {"protocol": protocol_error},
            "completed_alternatives": list(completed),
            "unavailable_alternatives": unavailable,
            "description": (
                "已完成替代评估："
                + "、".join(DISPLAY[name] for name in completed)
                + "。"
            )
            if completed
            else "当前记录也未满足替代评估的输入条件。",
        }
        alternative = {
            "protocol": alt_protocol.model_dump(mode="json"),
            "qc": alt_audit,
        }
        _trace_record(
            trace,
            "fallback",
            "complete" if completed else "skipped",
            decision,
            eeg.record,
        )
    observations = [
        {
            **row,
            "feature": name,
            "subject_id": eeg.record.subject_id,
            "recording_id": eeg.record.id,
            "session_id": eeg.record.session_id,
            "group": eeg.record.group,
            "reference": prepared.reference,
            "protocol_mode": result["protocol_mode"],
            "min_valid_met": result["qc_condition_counts"].get(row["condition"], 0)
            >= config.protocol.min_valid_trials,
        }
        for name, result in features.items()
        for row in result["rows"]
    ]
    snapshot.update(
        {
            "retained_channels": list(prepared.channels),
            "applied_reference": prepared.reference,
            "alternate_protocol": alternative["protocol"] if alternative else None,
        }
    )
    return {
        **eeg.record.public(),
        "canonical": eeg.metadata(),
        "snapshot": snapshot,
        "qc": audit,
        "waveform": waveform,
        "features": features,
        "skipped": skipped,
        "fallback": decision,
        "fallback_run": alternative,
        "observations": observations,
    }


def _refused_record(item, error, emit):
    reason = str(error)
    _trace_record(emit, "ingestion", "skipped", {"reason": reason}, item)
    _review(emit, "ingestion", "skipped", reason, item)
    return {**item.public(), "error": reason, "features": {}}


def _process_record(item, config, emit, output, version):
    try:
        eeg = ingest_recording(item, config.ingest, hash_sources=True, expected_version=version)
    except ClinicalError as exc:
        return _refused_record(item, exc, emit)
    else:
        _trace_record(
            emit,
            "ingestion",
            "complete",
            {
                "signal_unit": eeg.signal_unit,
                "sfreq": eeg.sfreq,
                "channel_count": len(eeg.channels),
                "event_count": len(eeg.events),
                "reference": eeg.reference,
                "metadata_source": item.source,
            },
            item,
        )
        _review(
            emit,
            "ingestion",
            "complete",
            f"已读取 {len(eeg.channels)} 个通道，采样率 {eeg.sfreq:g} Hz。",
            item,
        )
        return _analyze_record(eeg, config, emit, output)


def execute_pipeline(
    records, instruction, requested, output, trace=None, planner=None, *, approved=None,
    report_planner=None, cancelled=lambda: False,
):
    started = perf_counter()

    def checkpoint():
        if cancelled():
            raise RunCancelled

    checkpoint()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    log = []

    def emit(step):
        log.append(step)
        if trace:
            trace(step)

    refused = []
    if approved is None:
        metadata = []
        for item in records:
            checkpoint()
            try:
                metadata.append(ingest_metadata(item, requested.ingest))
            except ClinicalError as exc:
                refused.append(_refused_record(item, exc, emit))
        config, notes, routing = route(instruction, requested, metadata, planner)
        candidates = [item.record for item in metadata]
    else:
        config, notes, routing = requested, list(approved["notes"]), approved["routing"]
        candidates = records
    _trace_record(
        emit,
        "plan",
        "complete",
        {
            "routing": routing,
            "protocol_config": config.protocol.model_dump(mode="json"),
            "tools": config.features,
            "notes": notes,
            "statistics": config.statistics.model_dump(mode="json")
            if config.statistics
            else None,
        },
    )
    versions = (approved or {}).get("versions", {})
    result = []
    for item in candidates:
        checkpoint()
        result.append(_process_record(item, config, emit, output, versions.get(item.id)))
    checkpoint()
    result.extend(refused)
    snapshot = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "software": VERSION,
        "skill_snapshot": (approved or {}).get("skill_snapshot") or skill_snapshot("exploration"),
        "routing": routing,
        "instruction": instruction,
        "requested_config": requested.model_dump(mode="json"),
        "resolved_pipeline": config.model_dump(mode="json"),
        "records": [item["snapshot"] for item in result if "snapshot" in item],
    }
    if approved:
        snapshot["conversation"] = {
            key: approved[key] for key in ("id", "plan_id", "parent_run_id")
        }
        snapshot["conversation"].update(
            {
                key: approved[key]
                for key in ("skill", "approval", "task_mode", "purpose")
                if key in approved
            }
        )
    planned_statistics = []
    pairing = (approved or {}).get("pairing")
    if config.statistics:
        planned_statistics = _analyze_stats(
            config.statistics, result, records, output, notes, emit, pairing=pairing
        )
    all_outputs = bool(result) and all(
        item.get("qc") and (config.quality_only or set(config.features) <= item["features"].keys())
        for item in result
    )
    comparison_ready = not config.statistics or (
        len(planned_statistics) == 1 + len(config.statistics.extra_bands)
        and all(item["effective_subjects"] > 0 for item in planned_statistics)
    )
    for item in result:
        item.pop("observations", None)
    payload = {
        "records": result,
        "statistics": planned_statistics[0] if planned_statistics else None,
        "other_statistics": planned_statistics[1:],
        "has_statistics_chart": bool(
            planned_statistics and planned_statistics[0]["chart"]
        ),
        "config": snapshot,
        "notes": notes,
        "trace": log,
        "pairing": pairing,
        "state": "complete" if all_outputs and comparison_ready else "needs_review",
    }
    _write(output, "pipeline-config.json", snapshot)
    _write(output, "qc-rules.json", config.qc.model_dump(mode="json"))
    payload["record_dates"] = {item.id: item.acq_date for item in records if item.acq_date}
    checkpoint()
    model_started = perf_counter()
    payload["word_fields"] = select_word_fields(payload, report_planner)
    payload["timing_ms"] = {
        "analysis_and_statistics": round((model_started - started) * 1000),
        "report_field_selection": round((perf_counter() - model_started) * 1000),
    }
    checkpoint()
    payload["word_filename"] = word_filename(payload, output.name)
    try:
        save_word_report(output, payload, payload["record_dates"])
    except OSError:
        notes.append("Word 文件未保存，可从现有结果重新下载。")
        _trace_record(emit, "report", "warning", {"artifact": "report.docx"})
    else:
        _trace_record(emit, "report", "complete", {
            "artifact": payload["word_filename"], "wording_source": payload["word_fields"]["source"],
            "template": payload["word_fields"]["template"],
        })
    write_atomic(output / "report.md", _report(payload))
    _trace_record(emit, "report", "complete", {"artifact": "report.md"})
    _review(
        emit,
        "report",
        "complete" if payload["state"] == "complete" else "warning",
        "已保存预处理质控依据与流程参数。"
        if config.quality_only and payload["state"] == "complete"
        else "已保存指标、质控依据与流程参数。"
        if payload["state"] == "complete"
        else "已保存可用结果与质控依据。请核对缺失指标、记录或比较条件。",
    )
    payload["workflow"] = review_summary(
        workflow_steps(config.model_dump(), DISPLAY), log, final=True
    )
    payload["skill_evidence"] = run_evidence(payload["state"], log, snapshot["skill_snapshot"])
    _write(output, "trace.json", log)
    _write(output, "results.json", payload)
    return payload


def _analyze_stats(settings, analyzed, records, output, notes, trace, *, pairing=None):
    observations = [row for item in analyzed for row in item.get("observations", [])]
    population = [{**record.public(), "acq_date": record.acq_date} for record in records]
    if pairing and settings.design == "paired_visit":
        levels = pairing["levels_by_record"]
        observations = [{**row, "session_id": levels[row["recording_id"]]} for row in observations]
        population = [{**row, "session_id": levels[row["id"]]} for row in population]
    family = [settings.band, *settings.extra_bands]
    outcomes = []
    for band in family:
        try:
            item = clinical_statistics(
                observations, settings.model_copy(update={"band": band}), population
            )
        except ClinicalError as exc:
            notes.append(str(exc))
            _trace_record(
                trace,
                "aggregate_subjects",
                "skipped",
                {"band": band, "reason": str(exc)},
            )
            _review(trace, "aggregate_subjects", "skipped", str(exc))
            continue
        outcomes.append(item)
    measured = sorted(
        (item for item in outcomes if item["p_value"] is not None),
        key=lambda item: item["p_value"],
    )
    adjusted = 0.0
    for index, item in enumerate(measured):
        adjusted = max(adjusted, min(1.0, item["p_value"] * (len(family) - index)))
        item["p_adjusted"] = adjusted if len(family) > 1 else None
    for index, item in enumerate(outcomes, 1):
        name = "statistics.png" if index == 1 else f"statistics-{index}.png"
        item["chart"] = name if plot_statistics(item, output / name) else None
        item["multiplicity"] = (
            f"Holm · {len(family)} planned comparisons" if len(family) > 1 else None
        )
        _trace_record(
            trace,
            "aggregate_subjects",
            "warning" if item["warning"] else "complete",
            {
                "unit": "Subject",
                "comparison": item["comparison"],
                "band": item["band"],
                "n": item["effective_counts"],
                "effective_subjects": item["effective_subjects"],
                "effect": item["effect"],
                "effect_ci95": item["effect_ci95"],
                "p_adjusted": item.get("p_adjusted"),
                "excluded_subjects": item["excluded_subjects"],
                "warning": item["warning"],
            },
        )
        _review(
            trace,
            "aggregate_subjects",
            "warning" if item["warning"] else "complete",
            f"该比较纳入 {item['effective_subjects']} 名患者。"
            + (item["warning"] or ""),
        )
    return outcomes


def _table_value(value):
    if value is None:
        return "未计算"
    return str(value).replace("|", "／").replace("\n", " ")


def _report(result):
    data = result["config"]
    purpose = data.get("conversation", {}).get("purpose")
    title = TITLES.get(result.get("word_fields", {}).get("template")) or {
        "followup": "患者脑电随访复核报告",
        "research": "多患者脑电科研分析报告",
    }.get(purpose, "研究脑电分析报告")
    lines = [
        f"# {title}",
        "",
        f"生成时间（UTC） {data['generated_at']}",
        "",
        "## 请求与执行说明",
        "",
        f"> {data['instruction'].replace(chr(10), ' ')}",
        "",
        *(
            ["请结合功能量表和临床随访复核本报告中的 EEG 指标变化。", ""]
            if purpose == "followup"
            else []
        ),
        *[f"- {note}" for note in result["notes"]],
        "",
        "## 记录和质量控制",
        "",
    ]
    for row in result["records"]:
        lines += [
            f"### {row['subject_id'] or '未登记'} · {row['session_id'] or '未标注'}",
            "",
        ]
        if row.get("error"):
            lines += [f"- {row['error']}", ""]
            continue
        canonical = row["canonical"]
        lines += [
            f"- {canonical['sfreq']:g} Hz · {canonical['signal_unit']} · 参考 {canonical['reference']}",
            f"- 原始通道数 {len(canonical['channels'])} · 事件数 {len(canonical['events'])}",
        ]
        for title, audit in [("首选协议", row["qc"])] + (
            [("替代协议", row["fallback_run"]["qc"])] if row.get("fallback_run") else []
        ):
            line = audit.get("line_noise", {})
            marked = [entry for entry in line.get("channels", []) if entry["flagged"]]
            lines += [
                (
                    f"- {title}：保留 EEG 通道 {audit['retained_channels']}/{audit['raw_channels']}，片段 "
                    f"{audit['retained_trials']}/{audit['raw_trials']}，有效时长 {audit['retained_duration_s']:.2f} s（原始 {audit['raw_duration_s']:.2f} s）。"
                ),
                *[
                    f"  - {entry['channel']} · {line['frequency_hz']:g} Hz 原始工频比 {entry['before_ratio']:.2f} · 残余工频比 {_table_value(entry['residual_ratio'])}"
                    for entry in marked
                ],
                *[
                    f"  - {entry['channel']} · {entry['action']} · {entry['reason']}"
                    for entry in audit["channel_actions"]
                ],
                *[
                    f"  - Trial #{entry['trial']} · {entry['reason']}"
                    for entry in audit["trial_exclusions"]
                ],
                *[
                    f"  - Trial #{entry['trial']} 细查 · {detail['channel']} · {detail['start_s']:.2f}–{detail['end_s']:.2f} s · 峰峰值 {detail['peak_to_peak_uv']:.1f} µV"
                    for entry in audit["trial_exclusions"]
                    if (detail := entry.get("refinement"))
                ],
                *[f"  - {warning}" for warning in audit["warnings"]],
            ]
        lines += [
            *[
                f"- {DISPLAY.get(name, name)}：{reason}"
                for name, reason in row["skipped"].items()
            ],
            *[
                f"- {DISPLAY.get(name, name)}：{reason}"
                for name, reason in (row.get("fallback") or {})
                .get("unavailable_alternatives", {})
                .items()
            ],
            *([f"- {row['fallback']['description']}"] if row.get("fallback") else []),
            "",
            "| 指标 | 条件 | 导联 | 频段 | 值 | 单位 |",
            "| --- | --- | --- | --- | ---: | --- |",
        ]
        for outcome in row["features"].values():
            for metric in outcome["rows"]:
                values = [
                    _table_value(metric[key])
                    for key in ("metric", "condition", "channel", "band")
                ]
                lines.append(
                    "| "
                    + " | ".join([*values, f"{metric['value']:.6g}", metric["unit"]])
                    + " |"
                )
        lines.append("")
    for stats in [
        item for item in [result["statistics"], *result["other_statistics"]] if item
    ]:
        lines += [
            "## 受试者级统计",
            "",
            f"- 统计独立单元：受试者（Subject）。有效 n = {stats['effective_subjects']} 名受试者。",
            f"- 比较：{stats['difference_direction']}；指标 {stats['metric']}；频段 {_table_value(stats['band'])}。",
            f"- 分母（可测、纳入）：{stats['available_counts']}，{stats['effective_counts']}。",
            f"- 检验：{stats['test']}；p = {_table_value(stats['p_value'])}。",
            *(
                [
                    f"- {stats['multiplicity']}；校正 p = {_table_value(stats.get('p_adjusted'))}。"
                ]
                if stats.get("multiplicity")
                else []
            ),
            f"- 均值差 {_table_value(stats['mean_difference'])}；95% CI {_table_value(stats['difference_ci95'])}。",
            f"- 效应量 {stats['effect']} = {_table_value(stats['effect_value'])}；95% CI {_table_value(stats['effect_ci95'])}。",
            f"- 聚合规则：{stats['aggregation']}。置信区间：{stats['ci_method']}。",
            *[
                f"- 排除 {item['subject_id']}：{item['reason']}。"
                for item in stats["excluded_subjects"]
            ],
            *[
                f"- 排除记录（{item['subject_id']} / {item['level']}）：{item['reason']}。"
                for item in stats["excluded_recordings"]
            ],
            *([f"- {stats['warning']}"] if stats["warning"] else []),
            "",
        ]
        if stats["chart"]:
            lines += [f"![受试者级统计图]({stats['chart']})", ""]
    lines += [
        "## 复现材料",
        "",
        "- [完整配置与源文件哈希](pipeline-config.json)",
        "- [结构化执行轨迹（含参数及 QC 排除）](trace.json)",
        "- [质控规则](qc-rules.json)",
        "- [结构化分析结果](results.json)",
        "",
    ]
    return "\n".join(lines)
