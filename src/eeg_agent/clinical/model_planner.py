"""OpenAI-compatible intent planning with a data-free outbound request."""

import ipaddress
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Literal
from urllib.error import HTTPError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import ProxyHandler, Request, build_opener

from dotenv import dotenv_values
from flask import jsonify, request
from pydantic import Field, ValidationError

from ..engine import encode, write_atomic
from ..model import PROVIDERS, NoRedirect
from .contracts import ClinicalError, Feature, Params

BAIDU_DEFINITION = PROVIDERS["qianfan-token-plan"]
BAIDU_HOST = "qianfan.baidubce.com"
QWEN_URL = "http://127.0.0.1:8781/v1"
QWEN_MODEL = "qwen3-8b"
ENV_PATH = Path("D:/AAResearch/Tools/Deepseek/.env")
TOOLS = {
    "compute_psd": "频域、节律和波段功率",
    "compute_erp": "事件锁定后的诱发电位波幅和潜伏期",
    "compute_timefreq_erd_ers": "任务相关的功率增强或抑制与时频变化",
    "compute_connectivity": "不同电极间信号的同步或连接",
    "compute_lateralization": "左右半球或对称导联的不对称性",
}
TOOL_CUES = {
    "compute_psd": "频段功率、节律或功率谱",
    "compute_erp": "事件相关电位或诱发波",
    "compute_timefreq_erd_ers": "任务中的功率抑制或增强",
    "compute_connectivity": "通道之间的同步、相位关系或连接",
    "compute_lateralization": "左右半球不对称或偏侧",
}
QUERY_CUES = {
    "catalog": "查看目录、清点现有数据",
    "coverage": "缺少记录或标签",
    "help": "报告或分析能力",
}
# Only the fixed values below may cross the local data boundary. No matched text is copied.
INTENT_CUES = {
    "查看目录、清点现有数据": r"目录|清单|概览|盘点|库存|有多少|有哪些|多少份|多少名|多少个|列出|一览|catalog|inventory",
    "访视、治疗前后的覆盖或配对": r"访视|治疗前|治疗后|前后|配对|复测|随访|visit|pre[- /]?post|paired",
    "缺少记录或标签": r"缺[失少项]|不完整|齐不齐|覆盖|漏采|missing|coverage",
    "比较或差异": r"比较|对比|差异|变化|有无改善|compare|difference",
    "组间或队列比较": r"分组|组间|不同组|两组|队列|group|cohort",
    "被试内、不同实验条件": r"被试内|条件|患侧|健侧|任务间|condition",
    "分析、计算、画图或汇总": r"分析|计算|画[个一]?图|出图|汇总|统计|评估|看看|看一下|看下|试试|analy[sz]e|compute|plot",
    "频段功率、节律或功率谱": r"功率|频谱|频域|频段|节律|振荡|能量|主频|psd|频率成分",
    "关注 Alpha/Beta 等 EEG 频带": r"alpha|beta|delta|theta|gamma|阿尔法|贝塔|脑波|频带",
    "事件相关电位或诱发波": r"事件相关电位|诱发|波幅|潜伏期|刺激[以之]?后.*波|时锁|\berp\b",
    "任务中的功率抑制或增强": r"时频|去同步|同步化|功率.*[降涨升抑]|[降低抑制增强].*节律|任务.*节律|\ber[ds]\b",
    "通道之间的同步、相位关系或连接": r"连接|相干|相位|同频|一起波动|协同|同步程度|\bplv\b|\bwpli\b",
    "左右半球不对称或偏侧": r"侧化|两侧|左右|不对称|偏[向侧]|\bbsi\b|\bli\b",
    "静息态、睁眼或闭眼": r"静息|安静|休息|睁眼|闭眼|resting",
    "运动任务、刺激或事件对齐": r"想象|动作|任务|刺激|事件|对齐|stimulus|motor",
    "连续信号、滑窗分段": r"连续|滑窗|分段|sliding",
    "质控、伪迹、坏道或剔除": r"质控|噪声|伪迹|坏道|剔除|排除|参考|滤波|阈值|artifact|\bqc\b",
    "报告或分析能力": r"报告|总结|能做什么|怎么用|帮忙|如何|report|help",
    "追加一项分析": r"加上|再加|也算|同时加|add",
}


class Suggestion(Params):
    action: Literal["analysis", "catalog", "coverage", "help", "unknown"]
    features: list[Feature] = Field(default_factory=list, max_length=5)
    comparison: Literal["paired_visit", "between_group", "within_condition"] | None = (
        None
    )
    protocol: Literal["event_locked", "resting", "sliding"] | None = None


class OfflineRoute(Params):
    route: Feature | Literal["catalog", "coverage", "help", "unknown"]


class Reply(Params):
    text: str = Field(min_length=1, max_length=700)


class ReportDraft(Params):
    template: str = Field(max_length=40)
    finding: Literal["comparison", "descriptive", "quality_only", "inventory", "quality"]
    review: Literal["followup", "coverage", "quality", "inventory"]


class Preference(Params):
    enabled: bool = True
    api_url: str = Field(default=BAIDU_DEFINITION[0], max_length=700)
    model: str = Field(default=BAIDU_DEFINITION[1], max_length=160)


class ConnectionForm(Preference):
    api_key: str = Field(default="", max_length=4096, repr=False)
    clear_key: bool = False


@dataclass(frozen=True)
class Connection:
    preference: Preference
    key: str = field(repr=False)
    source: str
    offline: bool = False


def _normalize(address):
    try:
        parsed = urlsplit(address.strip())
        host = parsed.hostname
        port = parsed.port
    except ValueError as error:
        raise ClinicalError("API 地址格式无效。") from error
    loopback = host in {"localhost", "127.0.0.1", "::1"}
    if (
        not host
        or parsed.scheme not in ({"http", "https"} if loopback else {"https"})
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or re.search(r"[\s\\]", address)
        or port == 0
    ):
        raise ClinicalError("请填写 HTTPS API 地址。本机服务也可使用回环 HTTP 地址。")
    if not loopback:
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ip = None
        if (ip and not ip.is_global) or (ip is None and "." not in host):
            raise ClinicalError("自定义 API 地址需使用公网 HTTPS 或本机回环地址。")
    path = (
        parsed.path.rstrip("/")
        .removesuffix("/chat/completions")
        .removesuffix("/models")
    )
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def _provider_json(connection, path, data=None):
    headers = {"Accept": "application/json"}
    if connection.key:
        headers["Authorization"] = "Bearer " + connection.key
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = Request(
        connection.preference.api_url + path,
        data=encode(data).encode("utf-8") if data is not None else None,
        headers=headers,
    )
    try:
        with build_opener(ProxyHandler({}), NoRedirect).open(req, timeout=13) as reply:
            body = reply.read(512 * 1024 + 1)
        if len(body) > 512 * 1024:
            raise ClinicalError("模型服务响应超过大小限制。")
        return json.loads(body)
    except HTTPError as error:
        raise ClinicalError(
            f"模型服务返回 HTTP {error.code}。请检查地址、Key 与模型权限。"
        ) from None
    except (OSError, ValueError) as error:
        raise ClinicalError("无法读取模型服务响应。请检查 API 地址和网络。") from error


def _completion(connection, data, observe, on_request):
    if connection.offline:
        data["cache_prompt"] = True
    if on_request:
        on_request()
    try:
        payload = _provider_json(connection, "/chat/completions", data)
    except ClinicalError:
        if observe:
            observe(None)
        raise
    if observe:
        observe(payload)
    return payload


def _message_content(payload):
    content = payload["choices"][0]["message"]["content"].strip()
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE)


def _local_constraints(connection, model, routes=None):
    if not connection.offline:
        return {}
    schema = model.model_json_schema()
    if routes is not None:
        schema["properties"]["route"] = {"type": "string", "enum": routes}
    return {
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": model.__name__,
                "schema": schema,
            },
        },
    }


def _cues(text):
    return [
        name
        for name, pattern in INTENT_CUES.items()
        if re.search(pattern, text, re.IGNORECASE)
    ]


def _interpret_offline(connection, text, observe, on_request):
    cues = _cues(text)
    if not cues:
        return None
    candidates = [key for key, evidence in TOOL_CUES.items() if evidence in cues]
    routes = [*candidates, "catalog", "coverage", "help", "unknown"]
    labels = [f"{key}: {TOOLS[key]}" for key in candidates]
    labels.append("意图词条：" + "；".join(cues))
    system = (
        "把用户意图归到一个 EEG 工具或查询。只输出 JSON，键 route。"
        "同一对导联的同步性用连接；左右谁更强用侧化；"
        "刺激后平均波形用 ERP；任务中节律相对基线升降用 ERD/ERS；"
        "仅想看频率成分和功率用 PSD。"
        "同时出现任务和节律变化时，ERD/ERS 优先于 PSD。"
        "同时出现功率和左右不对称时，侧化优先于 PSD。"
        "一般查看用 catalog，检查缺少哪些访视用 coverage，询问用法用 help。"
        "意图不足或无关时选 unknown。"
    )
    payload = _completion(
        connection,
        {
            "model": connection.preference.model,
            "temperature": 0,
            "max_tokens": 48,
            **_local_constraints(connection, OfflineRoute, routes),
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": "\n".join(labels)},
            ],
        },
        observe,
        on_request,
    )
    try:
        route = OfflineRoute.model_validate_json(_message_content(payload)).route
    except (AttributeError, IndexError, KeyError, TypeError, ValidationError):
        raise ClinicalError("模型未返回可校验的规划。") from None
    if route not in routes:
        raise ClinicalError("模型选择了当前指令不支持的工具。")
    if route in TOOLS:
        return Suggestion(action="analysis", features=[route])
    return Suggestion(action=route) if QUERY_CUES.get(route) in cues else None


def _interpret(connection, text, previous_features, observe, on_request):
    if connection.offline:
        return _interpret_offline(connection, text, observe, on_request)
    cues = _cues(text)
    if not cues:
        return None
    context = {
        "normalized_request_cues": cues,
        "previous_tools": [name for name in previous_features if name in TOOLS],
        "tools": TOOLS,
    }
    system = (
        "你是 EEG 工作台的意图规划器，仅输出一个 JSON 对象。"
        "action 只能为 analysis（分析）、catalog（目录）、coverage（检查访视覆盖或数据缺项）、help（帮助）、unknown。"
        "features 是所需工具名数组，工具只能来自 tools。比较、统计、出图属于 analysis；盘点或检查覆盖优先区分。"
        "只选直接回答问题的工具。运动或刺激任务中，相对任务前基线的节律增强或减弱只选 "
        "compute_timefreq_erd_ers，并使用 event_locked；只有用户明确另要独立功率谱时才再选 compute_psd。"
        "comparison 为 null 或 paired_visit、between_group、within_condition，仅在明确要求比较时指定。"
        "protocol 为 null 或 event_locked、resting、sliding。不要输出说明、事实、参数值、记录标识或执行决定。"
        '格式示例 {"action":"analysis","features":["compute_psd"],"comparison":null,"protocol":null}。'
    )
    payload = _completion(
        connection,
        {
            "model": connection.preference.model,
            "temperature": 0,
            "max_tokens": 1280,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            ],
        },
        observe,
        on_request,
    )
    try:
        return Suggestion.model_validate_json(_message_content(payload))
    except (AttributeError, IndexError, KeyError, TypeError, ValidationError):
        raise ClinicalError("模型未返回可校验的规划。") from None


TOKEN = re.compile(r"\{\{([a-z_]+)\}\}")
REPLY_TASKS = {
    "catalog": "回答用户对当前数据目录的盘点，概括记录、访视和分组。",
    "coverage": "回答用户对访视及登记字段覆盖的询问，区分记录数与受试者数。",
    "qc": "回答用户询问的质控结果，说明保留量与可用的剔除示例。",
    "result": "回答用户对结果或报告的询问，总结本地已有的结果。",
    "explain": "解释本地分析或计划的信息和限制。",
    "help": "简要介绍可用的数据盘点、访视检查、分析和报告功能。",
    "clarify": "当前意图不足以生成分析计划，请简短请用户说明数据范围或目标指标。",
}


def _write_reply(connection, kind, facts, observe, on_request):
    # Only fixed labels and placeholders reach the provider. Values are bound after validation.
    context = {
        "task": REPLY_TASKS[kind],
        "placeholders": {"{{" + key + "}}": label for key, (label, _) in facts.items()},
    }
    system = (
        "你是服务于临床医生的 EEG 分析助手，只输出 JSON 对象，字段 text 为自然、简短的中文纯文本。"
        "把可读取的结果放在开头，再说明数据限制或下一处可核对的依据。语气平实，使用短句。"
        "每个提供的占位符必须原样使用且恰好一次。占位值在本地填充；你不知道具体数字、姓名、数据和结论。"
        "只用占位符表达实际事实，不要补充数字、方向性判断、康复等级、诊断或治疗建议，不要输出 Markdown。"
        "可用功能仅限数据盘点、检查访视、频段功率、ERP、时频、功能连接、侧化、质控和本地报告。"
        '没有占位符时只按任务提示写一两句。格式 {"text":"中文答复"}。'
    )
    payload = _completion(
        connection,
        {
            "model": connection.preference.model,
            "temperature": 0.3,
            "max_tokens": 300 if connection.offline else 1000,
            **_local_constraints(connection, Reply),
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            ],
        },
        observe,
        on_request,
    )
    try:
        text = Reply.model_validate_json(_message_content(payload)).text.strip()
    except (AttributeError, IndexError, KeyError, TypeError, ValidationError):
        raise ClinicalError("模型未返回可校验的答复。") from None
    tokens = TOKEN.findall(text)
    plain = TOKEN.sub("", text)
    if (
        set(tokens) != facts.keys()
        or len(tokens) != len(facts)
        or re.search(
            r"[{}\d]|[零一二两三四五六七八九十百千万]+\s*(?:份|名|组|段)", plain
        )
        or not plain.strip()
    ):
        raise ClinicalError("模型答复与本地事实字段不匹配。")
    return TOKEN.sub(lambda match: str(facts[match[1]][1]), text)


class ChatPlanner:
    def __init__(self, path, env_path=None, default=None, *, offline=False):
        self.path = Path(path)
        self.offline = offline
        self.env_path = None if offline else env_path
        self.lock = Lock()
        self.custom_keys = {}
        launched_model = offline and default is not None
        if default is None:
            default = (
                Preference(api_url=QWEN_URL, model=QWEN_MODEL)
                if offline
                else Preference()
            )
        default = default.model_copy(update={"api_url": self.endpoint(default.api_url)})
        self.local_preset = default if offline else Preference(api_url=QWEN_URL, model=QWEN_MODEL)
        self.preference = default
        if self.path.is_file():
            try:
                self.preference = Preference.model_validate_json(
                    self.path.read_text(encoding="utf-8")
                )
                if launched_model:
                    self.preference = default.model_copy(update={"enabled": self.preference.enabled})
                else:
                    self.preference.api_url = self.endpoint(self.preference.api_url)
            except (OSError, ValidationError, ClinicalError):
                self.preference = default

    def endpoint(self, address):
        endpoint = _normalize(address)
        if not self.offline:
            return endpoint
        parsed = urlsplit(endpoint)
        if parsed.hostname == "localhost":
            netloc = f"127.0.0.1:{parsed.port}" if parsed.port else "127.0.0.1"
            return parsed._replace(netloc=netloc).geturl()
        if parsed.hostname not in {"127.0.0.1", "::1"}:
            raise ClinicalError("离线模式只允许本机回环模型地址。")
        return endpoint

    def _connection(self, preference, given="", clear=False):
        key = given.strip() or (
            "" if clear else self.custom_keys.get(preference.api_url, "")
        )
        if key:
            if not key.isascii() or re.search(r"[\x00-\x20\x7F]", key):
                raise ClinicalError("API Key 格式无效。")
            return Connection(preference, key, "input", self.offline)
        address = urlsplit(preference.api_url)
        if address.hostname == BAIDU_HOST and address.port in {None, 443}:
            key = (
                dotenv_values(self.env_path, interpolate=False).get("baidu_api_key")
                if self.env_path and self.env_path.is_file()
                else None
            )
            if key and key.isascii() and not re.search(r"[\x00-\x20\x7F]", key):
                return Connection(preference, key, "env")
        return Connection(preference, "", "none", self.offline)

    def _form(self, body):
        preference = Preference(
            enabled=body.enabled,
            api_url=self.endpoint(body.api_url),
            model=body.model.strip(),
        )
        if preference.enabled and not re.fullmatch(
            r"[^\s\x00-\x1f\x7f]+", preference.model
        ):
            raise ClinicalError("请填写或选择模型 ID。")
        return preference, self._connection(preference, body.api_key, body.clear_key)

    def public(self):
        with self.lock:
            connection = self._connection(self.preference)
        return {
            **connection.preference.model_dump(),
            "offline": self.offline,
            "key_source": connection.source,
            "presets": {
                "qwen": {
                    "api_url": self.local_preset.api_url,
                    "model": self.local_preset.model,
                },
                **(
                    {}
                    if self.offline
                    else {
                        "baidu": {
                            "api_url": BAIDU_DEFINITION[0],
                            "model": BAIDU_DEFINITION[1],
                        },
                    }
                ),
            },
        }

    def save(self, body):
        with self.lock:
            preference, connection = self._form(body)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_atomic(self.path, encode(preference.model_dump()))
            self.preference = preference
            if body.clear_key:
                self.custom_keys.pop(preference.api_url, None)
            if body.api_key.strip():
                self.custom_keys[preference.api_url] = connection.key
        return self.public()

    def available(self, body):
        with self.lock:
            preference, connection = self._form(
                body.model_copy(update={"enabled": False})
            )
        data = _provider_json(connection, "/models")
        rows = data.get("data", []) if isinstance(data, dict) else []
        if not isinstance(rows, list):
            raise ClinicalError("模型列表格式无效，可手工填写模型 ID。")
        names = {
            row.get("id")
            for row in rows
            if isinstance(row, dict)
            and isinstance(row.get("id"), str)
            and row["id"] != connection.key
            and re.fullmatch(r"[^\s\x00-\x1f\x7f]{1,160}", row["id"])
        }
        if not names:
            raise ClinicalError("此服务没有返回模型列表，可手工填写模型 ID。")
        return {
            "models": sorted(
                names, key=lambda name: (not name.startswith("deepseek"), name)
            )[:250],
            "current": preference.model,
        }

    def suggest(self, text, previous_features=(), *, observe=None, on_request=None):
        with self.lock:
            if not self.preference.enabled:
                return None, None
            connection = self._connection(self.preference)
        if connection.source == "none" and urlsplit(
            connection.preference.api_url
        ).hostname not in {"127.0.0.1", "localhost", "::1"}:
            return None, None
        try:
            return _interpret(connection, text, previous_features, observe, on_request), None
        except ClinicalError as error:
            return None, f"{error} 已使用本地规则。"

    def answer(self, kind, facts, *, observe=None, on_request=None):
        with self.lock:
            if not self.preference.enabled:
                return None, "模型已关闭"
            connection = self._connection(self.preference)
        if connection.source == "none" and urlsplit(
            connection.preference.api_url
        ).hostname not in {"127.0.0.1", "localhost", "::1"}:
            return None, "模型尚未配置"
        try:
            return _write_reply(connection, kind, facts, observe, on_request), None
        except ClinicalError as error:
            return None, str(error)

    def report_fields(self, choices):
        with self.lock:
            if not self.preference.enabled:
                return None
            connection = self._connection(self.preference)
        if connection.source == "none" and urlsplit(connection.preference.api_url).hostname not in {
            "127.0.0.1", "localhost", "::1",
        }:
            return None
        try:
            concise = (
                {"thinking": {"type": "disabled"}}
                if urlsplit(connection.preference.api_url).hostname == BAIDU_HOST
                and connection.preference.model.startswith("deepseek-v4")
                else {}
            )
            payload = _completion(
                connection,
                {
                    "model": connection.preference.model,
                    "temperature": 0,
                    "max_tokens": 120 if connection.offline else 1280,
                    **concise,
                    **_local_constraints(connection, ReportDraft),
                    "messages": [
                        {"role": "system", "content": (
                            "你为脑电分析复核单选择模板和编辑字段。只返回 JSON，字段 template、finding 和 review。"
                            "每个字段必须在提供的允许值内。template 是已验证候选，优先使用首个专用模板。"
                            "finding 概括报告有比较、描述性结果、目录统计或质控。"
                            "review 选择优先提醒随访、资料覆盖或质控。不要添加解释、患者资料、数字或诊断。"
                        )},
                        {"role": "user", "content": json.dumps(choices)},
                    ],
                },
                None,
                None,
            )
            fields = ReportDraft.model_validate_json(_message_content(payload)).model_dump()
        except (ClinicalError, AttributeError, IndexError, KeyError, TypeError, ValidationError):
            return None
        return fields if all(value in choices[key] for key, value in fields.items()) else None


def register_model_settings(api, planner):
    def form():
        request.max_content_length = 16 * 1024
        try:
            return ConnectionForm.model_validate(request.get_json())
        except ValidationError:
            raise ClinicalError("模型设置字段无效。") from None

    @api.get("/planner")
    def get_planner():
        return jsonify(planner.public())

    @api.post("/planner")
    def save_planner():
        return jsonify(planner.save(form()))

    @api.post("/planner/models")
    def planner_models():
        return jsonify(planner.available(form()))
