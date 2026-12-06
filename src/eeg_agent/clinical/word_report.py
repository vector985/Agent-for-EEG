"""Render a reviewable Word report from validated local results."""

from collections import defaultdict
from io import BytesIO
from pathlib import Path
import re
from statistics import mean, median
from uuid import uuid4

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

from .report_profiles import TITLES, report_candidates

WORD_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
FINDINGS = {
    "comparison": "下表按受试者汇总可比较的脑电指标。请同时核对有效人数和比较方向。",
    "descriptive": "下表列出已得到的脑电指标。各项结果对应指定记录、导联及分析协议。",
    "quality_only": "本次保留采集与质控记录。当前资料未产生可报告的指标。",
    "inventory": "现对当前范围内的患者、采集记录及登记完整性进行汇总。",
    "quality": "本次按确认规则开展信号预处理与质量核查，结果如下。",
}
REVIEWS = {
    "followup": "请结合相同疗程的临床随访和功能量表复核脑电变化。",
    "coverage": "请先核对各访视或分组的覆盖，以及未纳入记录的原因。",
    "quality": "请核对滤波、参考方式、有效片段和排除原因后签阅。",
    "inventory": "请核对缺失日期及访视登记，必要时追溯采集台账。",
}
METRICS = {
    "absolute_power": "绝对频段功率",
    "relative_power": "相对频段功率",
    "peak_amplitude_uv": "ERP 波幅",
    "peak_latency_ms": "ERP 潜伏期",
    "erd_ers_percent": "ERD/ERS",
    "coherence": "相干性",
    "plv": "相位锁定值",
    "wpli": "wPLI",
    "bsi": "脑对称指数",
    "li": "侧化指数",
}


def _stats(result):
    return [item for item in (result.get("statistics"), *result.get("other_statistics", [])) if item]


def select_word_fields(result, planner=None):
    candidates = candidates_for(result)
    compared = any(row.get("mean_difference") is not None for row in _stats(result))
    has_features = any(row.get("features") for row in result["records"])
    finding = "comparison" if compared else "descriptive" if has_features else "quality_only"
    followup = result["config"].get("conversation", {}).get("purpose") == "followup"
    review = "followup" if followup else "coverage" if _stats(result) else "quality"
    if candidates[0] in {"inventory", "quality"}:
        finding = review = candidates[0]
    if candidates[0] == "coverage":
        review = "coverage"
    choices = {"template": candidates, "finding": [finding], "review": [review]}
    if review == "coverage":
        choices["review"].append("quality")
    elif review == "followup" and has_features:
        choices["review"].append("coverage")
    fields = planner.report_fields(choices) if planner and any(len(values) > 1 for values in choices.values()) else None
    if fields and all(fields.get(key) in values for key, values in choices.items()):
        return {**{key: fields[key] for key in choices}, "source": "model"}
    return {"template": candidates[0], "finding": finding, "review": review, "source": "local"}


def candidates_for(result, date_by_record=None):
    dates = date_by_record or result.get("record_dates", {})
    config = result["config"]
    return report_candidates(
        [{**row, "acq_date": dates.get(row["id"])} for row in result["records"]],
        config.get("resolved_pipeline", {}), purpose=config.get("conversation", {}).get("purpose"),
    )


def report_template(result, date_by_record=None):
    candidates = candidates_for(result, date_by_record)
    chosen = (result.get("word_fields") or {}).get("template")
    return chosen if chosen in candidates else candidates[0]


def word_filename(result, run_id):
    days = sorted(set(result.get("record_dates", {}).values()))
    days = [day for day in days if re.fullmatch(r"\d{4}-\d{2}-\d{2}", day)]
    scope = ""
    if days:
        scope = "_" + (days[0] if len(days) == 1 else f"{days[0]}至{days[-1]}")
    suffix = re.sub(r"[^a-zA-Z0-9]", "", str(run_id))[:8]
    return f"{TITLES[report_template(result)]}{scope}{f'_{suffix}' if suffix else ''}.docx"


def _number(value):
    if value is None:
        return "—"
    if isinstance(value, (tuple, list)):
        return " 至 ".join(_number(part) for part in value)
    return f"{value:.5g}" if isinstance(value, float) else str(value)


def _visit_label(value):
    return {
        "baseline": "登记基线", "admission": "入院基线", "followup": "复测",
        "pre": "治疗前", "post": "治疗后",
    }.get(value.split("-", 1)[0], value)


def _fmt_counts(counts, *, visits=False):
    return "、".join(f"{_visit_label(name) if visits else name} {n}" for name, n in counts.items()) or "—"


def _direction(stats):
    if stats.get("design") != "paired_visit":
        return stats["difference_direction"]
    first, second = stats["comparison"]
    return f"{_visit_label(second)}减{_visit_label(first)}"


def _descriptive_observation(result, template):
    if template not in {"individual_record", "individual_day", "individual_longitudinal", "cohort_day"}:
        return ""
    config = result["config"].get("resolved_pipeline", {})
    minimum = (config.get("protocol") or {}).get("min_valid_trials", 1)
    wanted_tools = config.get("features", [])
    dates = result.get("record_dates", {})
    series = defaultdict(lambda: defaultdict(list))
    for record in result["records"]:
        reference = (record.get("snapshot") or {}).get("applied_reference")
        if template == "individual_longitudinal":
            level = dates.get(record["id"])
        elif template == "cohort_day":
            level = record.get("subject_id")
        else:
            level = record["id"]
        if not level:
            continue
        for tool in wanted_tools:
            outcome = record.get("features", {}).get(tool)
            if not outcome:
                continue
            groups = outcome.get("qc_condition_counts", {})
            for row in outcome["rows"]:
                if groups and groups.get(row["condition"], 0) < minimum:
                    continue
                if template != "individual_record" and (
                    not reference or reference.startswith("未标注") or row["condition"] in {None, "", "未标注"}
                ):
                    continue
                key = (tool, row["metric"], row["channel"], row["band"], row["unit"], row["condition"],
                       outcome.get("protocol_mode"), reference)
                series[key][level].append(row["value"])
    if not series:
        return "当前资料不足以核对跨记录可比性，请逐份查看指标与登记条件。" if template != "individual_record" else ""
    key, values = max(series.items(), key=lambda pair: (
        len(pair[1]), -wanted_tools.index(pair[0][0]), pair[0][1] == "relative_power",
    ))
    _, metric, channel, band, unit, *_ = key
    metric_name = " ".join(part for part in (channel, band, METRICS.get(metric, metric)) if part)
    observed = {level: mean(points) for level, points in values.items()}
    if template == "individual_record":
        return f"所选记录的{metric_name}为 {_number(next(iter(observed.values())))} {unit}。"
    if len(observed) < 2:
        if template == "individual_day":
            return "当日仅一份记录可作指标描述，同日重复采集的一致性无法核对。"
        return ""
    if template == "individual_longitudinal":
        first, last = min(observed), max(observed)
        return (f"在 {len(observed)} 个可比采集日中，{metric_name}由 {first} 的 "
                f"{_number(observed[first])} 变为 {last} 的 {_number(observed[last])} {unit}。")
    values = list(observed.values())
    measurement_unit = "位患者" if template == "cohort_day" else "份记录"
    return (f"{len(values)} {measurement_unit}有可比的{metric_name}，"
            f"中位数为 {_number(median(values))} {unit}，范围 {_number(min(values))} 至 {_number(max(values))} {unit}。")


def clinical_review(result, template):
    records = result["records"]
    if template == "inventory":
        undated = sum(row["id"] not in result.get("record_dates", {}) for row in records)
        return f"已核对 {len(records)} 份采集登记，其中 {undated} 份缺日期。复核访视时请以采集台账与疗程记录为依据。"
    usable = [row for row in records if row.get("features")]
    qc = [row["qc"] for row in records if row.get("qc")]
    blocked = sum(audit["retained_trials"] == 0 for audit in qc)
    scope = (
        f"{len(records)} 份记录中，{len(qc)} 份已完成质控，"
        f"其中 {blocked} 份未保留分析片段。"
    )
    off_target = sum(len(audit.get("artifact_audit", {}).get("retained_with_off_target_artifact", [])) for audit in qc)
    if off_target:
        scope += f"保留窗中有 {off_target} 个窗存在非分析导联超阈，详见质控。"
    if template == "quality":
        return scope + "请结合质控明细核对零保留记录和工频残余，再确认分析范围。"
    stats = _stats(result)
    pairing = result.get("pairing") or {}
    comparison = ""
    if pairing:
        comparison = (f"登记显示 {pairing['scope_subjects']} 位患者中，"
                      f"{pairing['matched_subjects']} 位具备访视对照。")
    if not usable and not stats:
        windows = (f"质控保留 {sum(a['retained_trials'] for a in qc)}/"
                   f"{sum(a['raw_trials'] for a in qc)} 个分析窗。" if qc else "")
        reasons = dict.fromkeys(reason for row in records for reason in row.get("skipped", {}).values() if reason)
        explanation = "；".join(reasons)
        return (scope + comparison + windows + "当前未得到可复核的脑电指标。"
                + (explanation.rstrip("。") + "。" if explanation else "") + "请结合原始波形复核。")
    if stats:
        first = stats[0]
        paired = first.get("paired_subjects")
        comparison += f"日期、条件、参考方式及质控核验后，{paired} 位形成有效配对。" if paired is not None else (
            f"可用于本次比较的受试者共 {first['effective_subjects']} 人。"
        )
        delta = first.get("mean_difference")
        if delta is not None:
            band = f"{first['band']} " if first.get("band") else ""
            outcome = METRICS.get(first["metric"], first["metric"])
            unit = first.get("unit") or ""
            change = f"{delta*100:+.2f} 个百分点" if unit == "ratio" and first["metric"] == "relative_power" else f"{_number(delta)} {unit}".strip()
            comparison += f"{band}{outcome}的平均差值为 {change}（{_direction(first)}）。"
        if first.get("warning"):
            comparison += first["warning"]
    if not stats:
        subjects = {row["subject_id"] for row in usable if row.get("subject_id")}
        comparison += f"{len(usable)} 份记录获得指标，覆盖 {len(subjects)} 位已登记患者。"
        comparison += _descriptive_observation(result, template)
    ending = (
        "脑电变化请结合相同疗程的功能量表和临床随访复核。"
        if template in {"individual_longitudinal", "cohort_longitudinal"} or pairing else
        "请结合采集条件、参考方式和质控结果复核上述指标。"
    )
    return scope + comparison + ending


def _table(doc, titles, widths, rows, *, numeric=()):
    table = doc.add_table(rows=1, cols=len(titles))
    table.style = "Table Grid"
    table.autofit = False
    for column, width in zip(table.columns, widths):
        column.width = Mm(width)
    for index, values in enumerate((titles, *rows)):
        row = table.add_row() if index else table.rows[0]
        props = row._tr.get_or_add_trPr()
        props.append(OxmlElement("w:cantSplit"))
        if index == 0:
            props.append(OxmlElement("w:tblHeader"))
        for position, (cell, value, width) in enumerate(zip(row.cells, values, widths)):
            cell.width = Mm(width)
            para = cell.paragraphs[0]
            para.style = "Report Table"
            para.paragraph_format.keep_with_next = index == 0
            if position in numeric:
                para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            para.add_run(str(value)).bold = index == 0
            if index == 0:
                shade = OxmlElement("w:shd")
                shade.set(qn("w:fill"), "F2F2F2")
                cell._tc.get_or_add_tcPr().append(shade)


def _layout(doc):
    from docx.enum.style import WD_STYLE_TYPE

    section = doc.sections[0]
    section.page_width, section.page_height = Mm(210), Mm(297)
    section.top_margin = section.bottom_margin = Mm(23)
    section.left_margin = section.right_margin = Mm(24)
    table_style = doc.styles.add_style("Report Table", WD_STYLE_TYPE.PARAGRAPH)
    table_style.base_style = doc.styles["Normal"]
    for name, size in (("Normal", 12), ("Title", 19), ("Heading 1", 15), ("Report Table", 11), ("Footer", 10)):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string("171717")
        fonts = style.element.get_or_add_rPr().rFonts
        for attr in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            fonts.attrib.pop(qn(f"w:{attr}"), None)
        fonts.set(qn("w:eastAsia"), "FangSong")
        style.paragraph_format.line_spacing = 1.1
        style.paragraph_format.space_after = Pt(5)
    doc.styles["Title"].paragraph_format.keep_with_next = True
    doc.styles["Title"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.styles["Heading 1"].paragraph_format.space_before = Pt(11)
    for border in doc.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")
    doc.styles["Report Table"].paragraph_format.space_before = Pt(2)
    doc.styles["Report Table"].paragraph_format.space_after = Pt(2)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("第 ")
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    footer.add_run(" 页")


def _scope_table(doc, records, dates, *, inventory=False):
    grouped = {}
    for row in records:
        grouped.setdefault(row.get("subject_id") or "未登记", []).append(row)
    rows = []
    for subject, entries in sorted(grouped.items()):
        days = sorted({dates[row["id"]] for row in entries if row["id"] in dates})
        span = (days[0] if len(days) == 1 else f"{days[0]} 至 {days[-1]}") if days else "未登记"
        if inventory:
            missing_dates = sum(row["id"] not in dates for row in entries)
            admission = any(row.get("visit_role") == "admission" or
                            (row.get("session_id") or "").casefold() in {"admission", "入院", "入院基线", "入院时"}
                            for row in entries)
            status = f"缺日期 {missing_dates} 份，入院基线{'已登记' if admission else '缺登记'}"
        else:
            status = (f"{sum(bool(row.get('features')) for row in entries)} 份已产出指标"
                      f" / {sum(row['id'] not in dates for row in entries)} 份缺日期")
        rows.append((subject, span, len(days), len(entries), status))
    if rows:
        _table(doc, ("患者编号", "采集日期范围", "天数", "份数", "核对状态"),
               (24, 51, 16, 16, 55), rows, numeric=(2, 3))


def render_word_report(result, run_id, date_by_record=None):
    date_by_record = date_by_record or result.get("record_dates", {})
    doc = Document()
    doc.core_properties.author = "Agent4EEG"
    _layout(doc)
    config = result["config"]
    purpose = config.get("conversation", {}).get("purpose")
    fields = result.get("word_fields") or select_word_fields(result)
    template = report_template(result, date_by_record)
    title = TITLES[template]
    doc.core_properties.title = title
    doc.add_paragraph(title, "Title")
    doc.add_paragraph("科室 ____________________    报告状态 待审核")
    records = result["records"]
    subjects = {r["subject_id"] for r in records if r.get("subject_id")}
    doc.add_paragraph(f"分析范围 {len(subjects)} 位已登记患者，{len(records)} 份记录")
    doc.add_paragraph(f"生成时间（UTC） {config['generated_at']}    运行编号 {run_id}")
    def heading(section):
        section_number = len([p for p in doc.paragraphs if p.style.name == "Heading 1"])
        doc.add_heading(f"{'一二三四五六七八'[section_number]}、{section}", level=1)

    if template in {"inventory", "coverage", "cohort_longitudinal", "cohort_day", "individual_longitudinal"}:
        heading("采集覆盖与资料核对")
        _scope_table(doc, records, date_by_record, inventory=template == "inventory")
        if template in {"cohort_longitudinal", "individual_longitudinal"}:
            doc.add_paragraph("同日多份 EEG 保留为多条记录，纵向日期数按实际采集日计算。训练首日参照与已登记入院基线分别核对。")
        if template == "coverage":
            doc.add_paragraph("当前登记不足以确认同日横向或群体纵向结构。需核对采集日期与患者归属。")
    visit_exclusions = list(dict.fromkeys((result.get("pairing") or {}).get("reasons", [])))
    if visit_exclusions:
        doc.add_paragraph("访视登记阶段未纳入")
        for reason in visit_exclusions:
            doc.add_paragraph(reason)
    heading({
        "inventory": "登记情况",
        "quality": "质控事项",
        "individual_record": "单次检查结果",
        "individual_day": "同日多记录指标",
        "individual_longitudinal": "历次指标与受试者内变化",
        "cohort_day": "同日指标与比较分母",
        "cohort_longitudinal": "受试者级配对与变化",
        "cohort_group": "分组、纳入分母与效应",
        "condition_comparison": "实验条件及指标比较",
        "coverage": "现有结果与缺项",
    }[template])
    doc.add_paragraph(FINDINGS["inventory" if template == "inventory" else
                               "quality" if template == "quality" and fields["finding"] == "quality_only" else fields["finding"]])
    stats = _stats(result)
    if stats:
        for item in stats:
            metric = METRICS.get(item["metric"], item["metric"])
            doc.add_paragraph(f"{metric}  {_number(item.get('band'))}  {_direction(item)}")
            visits = item.get("design") == "paired_visit"
            _table(doc, ("统计项目", "结果"), (55, 107), [
                ("有效受试者", f"{item['effective_subjects']} 人"),
                ("可测与纳入", f"可测（{_fmt_counts(item.get('available_counts', {}), visits=visits)}）　纳入（{_fmt_counts(item.get('effective_counts', {}), visits=visits)}）"),
                ("差值及 95% CI", f"{_number(item['mean_difference'])} {_number(item.get('unit'))}，{_number(item['difference_ci95'])}"),
                ("效应量及 95% CI", f"{_number(item.get('effect'))} {_number(item.get('effect_value'))}，{_number(item.get('effect_ci95'))}"),
                ("统计检验及 p 值", f"{_number(item.get('test'))}，{_number(item.get('p_value'))}" + (
                    f"（校正后 {_number(item['p_adjusted'])}）" if item.get("p_adjusted") is not None else ""
                )),
            ])
            if item.get("warning"):
                doc.add_paragraph(item["warning"])
            for exclusion in item.get("excluded_subjects", []):
                doc.add_paragraph(f"排除 {exclusion['subject_id']}  {exclusion['reason']}")
    if template == "inventory":
        visits = {}
        for record in records:
            name = record["session_id"] or "未登记"
            visits[name] = visits.get(name, 0) + 1
        doc.add_paragraph(f"按访视登记汇总，共 {len(visits)} 种标签（含可能的未登记项）。")
        if visits:
            _table(doc, ("访视标签", "记录份数"), (110, 52), sorted(visits.items()), numeric=(1,))
    elif template != "quality" and (
        not stats or template in {"individual_longitudinal", "cohort_longitudinal"}
    ):
        rows = []
        for record in sorted(records, key=lambda row: (date_by_record.get(row["id"], ""), row["id"])):
            for outcome in record.get("features", {}).values():
                rows.extend(((record.get("subject_id") or "未登记") + "\n" + record["id"][:8], date_by_record.get(record["id"], "未登记"),
                             METRICS.get(m["metric"], m["metric"]),
                             m["channel"], _number(m["band"]), _number(m["value"]), m["unit"])
                            for m in outcome["rows"][:2])
        if rows:
            if stats:
                heading("分日期记录指标摘录")
            doc.add_paragraph("每份记录的各项指标最多摘录两行，完整指标保存在运行结果。")
            _table(doc, ("患者及记录", "采集日期", "指标", "导联", "频段", "数值", "单位"),
                   (24, 29, 32, 18, 18, 22, 19), rows, numeric=(5,))

    if template != "inventory":
        heading("记录与质量控制")
    data = []
    for record in records:
        qc = record.get("qc", {})
        retained = f"{qc['retained_trials']} / {qc['raw_trials']}" if qc else "—"
        start = date_by_record.get(record["id"]) or "未登记"
        outcome = "已有指标" if record["features"] else "待复核"
        if template == "quality" and qc:
            outcome = f"有效通道 {qc['retained_channels']} / {qc['raw_channels']}，有效时长 {qc['retained_duration_s']:.1f} s"
            reasons = list(dict.fromkeys(entry["reason"] for entry in qc.get("trial_exclusions", [])))
            if reasons:
                outcome += "。首项排除：" + reasons[0]
        outcome = record.get("error") or outcome
        data.append((record["subject_id"] or "未登记", record["id"][:8], start,
                     _visit_label(record["session_id"]) if record["session_id"] else "未标注", retained, outcome))
    if data and template != "inventory":
        _table(doc, ("患者编号", "记录编号", "采集日", "访视", "保留片段", "状态"),
               (22, 25, 30, 24, 24, 37), data, numeric=(4,))
    heading("复核意见与签阅")
    review = doc.add_paragraph(clinical_review(result, template))
    review.paragraph_format.keep_with_next = True
    if template != "inventory" and fields["review"] == "coverage":
        doc.add_paragraph(REVIEWS["coverage"])
    protocol = config.get("resolved_pipeline", {}).get("protocol", {})
    provenance = doc.add_paragraph(
        "统计依据为导出时所选工作区的采集目录与登记字段。"
        if template == "inventory" else
        f"切窗协议 {_number((protocol or {}).get('mode'))}。参数、排除原因和原始记录校验值见同次运行的配置、结果及轨迹。"
    )
    provenance.paragraph_format.keep_with_next = True
    doc.add_paragraph("审核医师 ____________________    审核日期 ____________________")
    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer


def save_word_report(output, result, date_by_record):
    output = Path(output)
    data = render_word_report(result, output.name, date_by_record)
    temporary = output / f".report-{uuid4().hex}.tmp"
    try:
        temporary.write_bytes(data.getbuffer())
        temporary.replace(output / word_filename(result, output.name))
    finally:
        temporary.unlink(missing_ok=True)
