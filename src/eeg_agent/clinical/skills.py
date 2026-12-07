"""Bounded skills for ordinary dialogue and evidence-based EEG workflows."""

import json
import operator
import re
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from hashlib import sha256

from .contracts import TOOL_CONTRACTS

from .ingest import ingest_metadata

# Bump the skill version when its routing, inputs or execution policy changes.
SKILLS = {
    "utility": {
        "version": "1.0.0",
        "effects": "none",
        "tools": [],
        "name": "日常问答",
        "input": "日期、时间、问候或基本算式",
        "time": "当前",
        "space": "无",
        "mode": "answer",
    },
    "knowledge": {
        "version": "1.0.0",
        "effects": "none",
        "tools": [],
        "name": "脑电概念",
        "input": "EEG、PSD、ERP、ERD/ERS 等方法概念",
        "time": "无",
        "space": "无",
        "mode": "answer",
    },
    "catalog": {
        "version": "1.2.0",
        "effects": "read_workspace",
        "tools": [],
        "name": "目录盘点",
        "input": "工作区及记录索引",
        "time": "完整记录范围",
        "space": "受试者与访视",
        "mode": "read",
    },
    "coverage": {
        "version": "1.0.0",
        "effects": "read_workspace",
        "tools": [],
        "name": "访视覆盖",
        "input": "受试者、访视与分组登记",
        "time": "访视",
        "space": "受试者",
        "mode": "read",
    },
    "perception": {
        "version": "1.1.0",
        "effects": "read_workspace",
        "tools": ["ingest_recording"],
        "name": "记录感知",
        "input": "选定记录的文件头及标注",
        "time": "全段时长和标注事件",
        "space": "有效导联",
        "mode": "read",
    },
    "exploration": {
        "version": "1.2.0",
        "effects": "write_managed_artifacts",
        "tools": list(TOOL_CONTRACTS),
        "name": "信号探索",
        "input": "指定记录、导联、指标和切窗",
        "time": "连续、滑窗或事件对齐",
        "space": "单通道、导联对或多通道",
        "mode": "compute",
    },
    "quality": {
        "version": "1.0.0",
        "effects": "read_run",
        "tools": ["preprocess", "audit_epochs"],
        "name": "技术质控",
        "input": "质控规则、排除区间和导联",
        "time": "原分析窗与细查时间窗",
        "space": "单导联与全记录",
        "mode": "read",
    },
    "report": {
        "version": "1.0.0",
        "effects": "read_run",
        "tools": [],
        "name": "证据报告",
        "input": "已完成的本地分析与复现配置",
        "time": "原运行范围",
        "space": "记录与受试者级证据",
        "mode": "read",
    },
}


@lru_cache(maxsize=len(SKILLS))
def _skill_digest(name):
    spec = SKILLS[name]
    definition = {**spec, "contracts": {
        tool: TOOL_CONTRACTS[tool].describe() for tool in spec["tools"]
    }}
    return sha256(json.dumps(definition, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def skill_snapshot(name):
    if name not in SKILLS:
        return None
    return {"id": name, "version": SKILLS[name]["version"], "digest": _skill_digest(name)}


BEIJING = timezone(timedelta(hours=8))
CALENDAR = re.compile(
    r"(?:星期几|周几|周几呀|礼拜几|几月几号|什么日期|几号|什么日子|几点|什么时间|what(?:'s| is)?\s+(?:the\s+)?(?:day|date|time))",
    re.IGNORECASE,
)
SYMBOLS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "×": operator.mul,
    "/": operator.truediv,
    "÷": operator.truediv,
}


def utility_reply(text, now=None):
    normalized = text.strip().rstrip("？?。. !！").strip()
    if re.fullmatch(r"你是谁|您是谁|你叫什么(?:名字)?|你是什么(?:助手|系统)", normalized):
        return "我是 Agent4EEG，本地脑电分析助手。可以帮你查看患者记录、安排脑电分析和生成报告。"
    if re.fullmatch(r"who\s+(?:are\s+you|r\s+u|are\s+u|u|you)|what(?:'s| is) your name", normalized, re.IGNORECASE):
        return "I'm Agent4EEG, your local EEG assistant. I can help you review patient records, run EEG analyses, and generate reports."
    if re.fullmatch(r"test|testing|ping", normalized, re.IGNORECASE):
        return "Test received. The chat is responding."
    if re.fullmatch(r"测试(?:一下)?|收得到吗|能收到吗", normalized):
        return "测试已收到，对话正常。"
    if CALENDAR.search(normalized) and not re.search(
        r"访视|记录|报告|采集|开会|面试|训练|分析", normalized
    ):
        actual = (now or datetime.now(BEIJING)).astimezone(BEIJING)
        named = re.search(
            r"\b(\d{4})\s*(?:年|[-/])\s*(\d{1,2})\s*(?:月|[-/])\s*(\d{1,2})(?:日|号)?",
            normalized,
        )
        if named:
            try:
                target = datetime(*map(int, named.groups()), tzinfo=BEIJING)
            except ValueError:
                return "这个日期无效，请核对年月日。"
            return f"{target.year} 年 {target.month} 月 {target.day} 日是星期{'一二三四五六日'[target.weekday()]}。"
        offset = next(
            (
                days
                for word, days in (
                    ("前天", -2),
                    ("昨天", -1),
                    ("后天", 2),
                    ("明天", 1),
                    ("yesterday", -1),
                    ("tomorrow", 1),
                )
                if word in normalized.lower()
            ),
            0,
        )
        if (
            re.search(r"几点|什么时间|\btime\b", normalized, re.IGNORECASE)
            and not offset
        ):
            return f"现在是北京时间 {actual:%H:%M}。"
        target = actual + timedelta(days=offset)
        day = "一二三四五六日"[target.weekday()]
        relative = {-2: "前天", -1: "昨天", 0: "今天", 1: "明天", 2: "后天"}[offset]
        return f"{relative}是 {target.year} 年 {target.month} 月 {target.day} 日，星期{day}（北京时间）。"
    if re.fullmatch(
        r"(?:hi|hello|你好|您好|早上好|上午好|中午好|下午好|晚上好|嗨)[，,\s]*",
        normalized,
        re.IGNORECASE,
    ):
        return "你好。"
    if re.fullmatch(
        r"(?:谢谢(?:你|了)?|多谢|thanks|thank you)[，,\s]*", normalized, re.IGNORECASE
    ):
        return "不客气。"
    calculation = re.fullmatch(
        r"(?:请算一下|算一下|计算)?\s*(-?\d{1,9}(?:\.\d{1,6})?)\s*([+\-*/×÷])\s*(-?\d{1,9}(?:\.\d{1,6})?)\s*(?:=|等于)?\s*(?:多少|是多少)?",
        normalized,
    )
    if calculation:
        left, symbol, right = calculation.groups()
        try:
            value = SYMBOLS[symbol](float(left), float(right))
        except ZeroDivisionError:
            return "除数为零，结果未定义。"
        return f"{left} {symbol} {right} = {value:.12g}。"
    return None


KNOWLEDGE = {
    r"\beeg\b|脑电图|脑电": "EEG（脑电图）记录随时间变化的电信号。头皮 EEG 通常通过电极记录，结合导联、采样率和参考方式解释。",
    r"\bpsd\b|功率谱(?:密度)?|频段功率": "PSD（功率谱密度）描述信号功率随频率的分布。频段功率可由频段内的谱密度积分得到。",
    r"\berp\b|事件相关电位": "ERP（事件相关电位）通常把信号与事件标记对齐，进行基线校正，再对多个可用试次求平均。",
    r"\ber[ds]\b|去同步": "ERD/ERS 表示相对基准的频段功率下降或上升，需要明确事件、基准区间与分析频段。",
    r"功能连接|相干性|\bplv\b|\bwpli\b": "功能连接指标量化信号间的统计关联。例如相干性随频率刻画联系，PLV 反映相位差的一致性。",
}


def knowledge_reply(text):
    if not re.search(
        r"是什么|什么意思|什么是|解释一下|区别|定义|what is", text, re.IGNORECASE
    ) or re.search(r"给我算|计算|这份|这段|上次|结果", text):
        return None
    definitions = [
        reply
        for pattern, reply in KNOWLEDGE.items()
        if re.search(pattern, text, re.IGNORECASE)
    ]
    return "\n".join(definitions) or None


def perception_request(text):
    return bool(
        re.search(
            r"采样率|采样频率|多少\s*(?:个)?(?:通道|导联)|(?:导联|通道).{0,5}(?:名单|列表|有哪些)|有哪些(?:通道|导联|事件)|记录(?:信息|详情|时长|有多长)|事件(?:标签|标记有哪些)|元数据|sample rate|recording metadata",
            text,
            re.IGNORECASE,
        )
        and not re.search(r"频段功率|计算|对比|比较|时频|\berp\b", text, re.IGNORECASE)
    )


def recording_facts(records):
    if len(records) > 3:
        return [
            {
                "label": "待缩小数据范围",
                "value": f"当前有 {len(records)} 份记录。可选择最多 3 份，或在对话中指定受试者和访视。",
            }
        ]
    if not records:
        return [{"label": "记录数", "value": 0}]
    facts = []
    for record in records:
        item = ingest_metadata(record)
        name = " · ".join(
            x for x in (record.subject_id or record.id[:6], record.session_id) if x
        )
        labels = list(dict.fromkeys(event.label for event in item.events))
        facts.extend(
            {"label": f"{name} {label}", "value": value}
            for label, value in (
                ("采样率", f"{item.sfreq:g} Hz"),
                ("时长", f"{item.duration:.2f} s"),
                ("有效导联", f"{len(item.channels)} 个 · " + "、".join(item.channels)),
                (
                    "事件标注",
                    f"{len(item.events)} 条 · " + ("、".join(labels[:16]) or "无标签"),
                ),
            )
        )
    return facts
