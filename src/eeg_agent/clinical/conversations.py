"""Local conversations and the reviewed-plan execution boundary."""

import json
import re
from hashlib import sha256
from pathlib import Path
from queue import Empty, Queue
from threading import BoundedSemaphore, Thread
from time import perf_counter
from uuid import UUID, uuid4

from filelock import FileLock, Timeout
from flask import Response, abort, current_app, jsonify, request, send_file
from pydantic import Field, ValidationError
from werkzeug.exceptions import HTTPException

from ..engine import encode, write_atomic
from .agent import utc_now
from .contracts import TOOL_CONTRACTS, ClinicalError, Params, PipelineConfig
from .followup import AVAILABLE_METRICS, COHORT, DATE_SCOPE, EEG_LIMIT, FOLLOWUP, select_followup
from .model_usage import TurnUsage
from .patients import patient_catalog
from .pipeline import DISPLAY
from .planning import (
    CHANNEL,
    COMPARISONS,
    QUALITY_ONLY,
    QC_THRESHOLD,
    SUBJECT,
    _feature_intent,
    acquisition_dates,
    build_plan,
    catalog_facts,
    explanation_facts,
    read_only_intent,
    recording_window,
    result_facts,
    result_intro,
    scope,
    suggested_comparison,
    validate_plan,
)
from .skill_evidence import plan_evidence
from .skills import knowledge_reply, perception_request, recording_facts, skill_snapshot, utility_reply
from .report_profiles import TITLES, report_candidates
from .word_report import WORD_MIME, render_word_report, word_filename
from .workflow import task_policy, workflow_steps
from .workspaces import checked_path


class Conflict(ClinicalError):
    """A newer conversation revision already exists."""


class Selection(Params):
    revision: int
    source: str | None = None
    record_ids: list[str] = Field(max_length=100)


class NewChat(Params):
    source: str | None = "real"


class Turn(Params):
    revision: int
    text: str = Field(min_length=1, max_length=4000)
    action: str | None = None
    plan_id: str | None = None
    turn_id: UUID | None = None


class Revision(Params):
    revision: int


class Approval(Revision):
    plan_id: str


class CopySelection(Params):
    revision: int
    record_ids: list[str] = Field(min_length=1, max_length=100)


class PatientSelection(Params):
    revision: int
    patient_ids: list[str] = Field(max_length=100)


class AnalysisSettings(Params):
    revision: int
    config: PipelineConfig | None


REPEAT_CONFIG = re.compile(
    r"(?:请)?(?:(?:按|用|沿用)(?:刚才|上一轮|上次|之前|原来)(?:的)?(?:设置|配置|参数)(?:再)?"
    r"(?:跑|算|执行|分析)(?:一遍|一次)?|(?:再|重新)(?:跑|算|分析)(?:一遍|一次))[。！!]*"
)
RESULT_PANES = {"报告": "report", "复核单": "report", "复核报告": "report",
                "结果": "chart", "图表": "chart", "质控": "qc", "轨迹": "trace"}
WORKSPACE_QUERY = re.compile(r"(?:哪个|哪一个|什么)工作区|工作区(?:在哪|是什么|路径|位置)")
QC_RESULT = re.compile(
    r"(?:上一轮|上次|刚才|这次|本次|此前|最近一次).{0,32}(?:质控|伪迹|剔除|排除|保留|坏道)"
    r"|(?:剔除|排除|保留)了?(?:多少|几)(?:个|段|次|份)?(?:试次|片段|分析窗|窗|记录)"
)
RESULT_NAVIGATION = re.compile(
    r"(?:(?:请|麻烦|能不能|能否|可以|能|帮我|给我|我想)\s*)*"
    r"(?:(?:查看|打开|看一下|看看|看|读一下|找一下|展示|调出)|(?P<reverse>把|将))\s*"
    r"(?:(?:刚生成|刚出的?|刚才|上次|本次|这次|上一轮|当前|最近|之前|刚刚)(?:的|那份|这份)?\s*)?"
    r"(?:分析|方法)?(?P<target>复核报告|复核单|报告|结果|图表|质控|轨迹)"
    r"(?(reverse)(?:打开|调出(?:来)?|展开|展示))(?:吗|呢|吧)?[。?？!！]*"
)


def _within_patients(records, patient_ids):
    if not patient_ids:
        return records
    allowed = set(patient_ids)
    scoped = [row for row in records if row.subject_id in allowed]
    if {row.subject_id for row in scoped} != allowed:
        raise ClinicalError("已加入的患者记录发生变化，请在患者栏重新选择。")
    return scoped


def _message(state, kind, text="", **detail):
    now = utc_now()
    if "skill_snapshot" not in detail:
        snapshot = skill_snapshot(detail.get("skill"))
        if snapshot:
            detail["skill_snapshot"] = snapshot
    state["messages"].append(
        {"id": uuid4().hex, "kind": kind, "text": text, "time": now, **detail}
    )
    state["updated"] = now
    return state["messages"][-1]


def _display_scope(records):
    return "、".join(
        dict.fromkeys(
            (item.subject_id or item.id[:6])
            + (
                " · "
                + {"pre": "治疗前", "post": "治疗后"}.get(
                    item.session_id, item.session_id
                )
                if item.session_id
                else ""
            )
            for item in records
        )
    )


def _read_json(path):
    for _ in range(3):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            continue
    return json.loads(path.read_text(encoding="utf-8"))


def _public_plan(plan):
    return {key: val for key, val in plan.items() if key != "versions"}


def _rows(facts):
    return [{"label": label, "value": value} for label, value in facts.values()]


def register_conversations(
    api,
    directory,
    catalog,
    catalog_view,
    enqueue,
    status_for,
    result_for,
    *,
    cancel_run,
    model=None,
    registry,
):
    root = Path(directory)
    stream_slots = BoundedSemaphore(4)

    @api.errorhandler(Conflict)
    def conflicted(error):
        return jsonify(error=str(error)), 409

    @api.errorhandler(Timeout)
    def busy(_error):
        return jsonify(error="当前对话还有一项操作正在处理，请稍后重试。"), 409

    def decode(schema):
        request.max_content_length = 128 * 1024
        try:
            return schema.model_validate(request.get_json())
        except ValidationError as exc:
            raise ClinicalError("请求字段不符合对话契约。") from exc

    def file_for(identifier):
        return checked_path(root / str(identifier) / "conversation.json")

    def save(state):
        state["revision"] += 1
        write_atomic(file_for(state["id"]), encode(state))

    def load(identifier):
        file = file_for(identifier)
        if not file.is_file():
            abort(404)
        return _read_json(file)

    def lock_for(identifier):
        file = file_for(identifier)
        if not file.is_file():
            abort(404)
        return FileLock(str(checked_path(file.with_suffix(".lock"))), timeout=3)

    def verify(state, revision):
        if state["revision"] != revision:
            raise Conflict("对话已更新，请刷新后重试。")
        if state["active_run"]:
            raise Conflict("当前分析仍在执行，完成后可以继续调整。")

    def public_state(state):
        data = {**state}
        data.setdefault("patient_ids", [])
        data["draft"] = _public_plan(state["draft"]) if state["draft"] else None
        messages = []
        prior_steps = None
        for item in state["messages"]:
            message = {key: value for key, value in item.items() if key != "request_digest"}
            if message["kind"] == "user":
                prior_steps = message.pop("steps", None)
            elif prior_steps is not None:
                # Project existing transcripts onto the same layout without rewriting them.
                message["agent"] = True
                if any(step["stage"] not in {"route", "local_reply"} for step in prior_steps):
                    message.setdefault("steps", prior_steps)
                prior_steps = None
            messages.append(message)
        data["messages"] = messages
        return data

    def view(state):
        return jsonify(public_state(state))

    def require_source(state):
        source = state["source"]
        if source is None:
            raise ClinicalError("请先为这段对话选择工作区，再查阅或分析 EEG 数据。")
        return source

    def answer(state, topic, facts, usage, step, **detail):
        reply, _ = (
            model.answer(topic, facts, observe=usage.observe,
                         on_request=lambda: step("model_reply", "调用模型整理答复"))
            if model else (None, None)
        )
        if reply:
            _message(state, "assistant", reply, origin="model", skill=topic, **detail)
        else:
            _message(
                state,
                "status",
                "可以先查看记录和质控，也可以选择一位患者做随访分析，或选择多名患者做科研比较。"
                if topic == "help"
                else "",
                facts=_rows(facts),
                skill=topic,
                **detail,
            )

    @api.get("/conversations")
    def list_chats():
        rows = []
        for file in root.glob("*/conversation.json") if root.exists() else []:
            try:
                state = _read_json(checked_path(file))
                rows.append({
                    **{key: state[key] for key in ("id", "updated", "title", "source")},
                    "has_messages": bool(state["messages"]),
                })
            except (OSError, ValueError, TypeError, KeyError):
                current_app.logger.warning("Skipped an unreadable conversation index row")
        return jsonify(
            conversations=sorted(rows, key=lambda item: item["updated"], reverse=True)
        )

    @api.post("/conversations")
    def new_chat():
        source = decode(NewChat).source if request.is_json else "real"
        if source is not None:
            registry.managed(source, create=True)
        identifier = str(uuid4())
        file_for(identifier).parent.mkdir(parents=True)
        when = utc_now()
        created = {
            "id": identifier,
            "revision": 0,
            "updated": when,
            "title": "新对话",
            "source": source,
            "record_ids": [],
            "patient_ids": [],
            "analysis_settings": None,
            "config": None,
            "draft": None,
            "active_run": None,
            "last_run_id": None,
            "messages": [],
        }
        save(created)
        return view(created), 201

    @api.get("/conversations/<uuid:identifier>/catalog")
    def chat_catalog(identifier):
        with lock_for(identifier):
            state = load(identifier)
            revision = request.args.get("revision", type=int)
            if revision is not None and revision != state["revision"]:
                raise Conflict("对话已更新，请重新打开数据范围。")
            source = require_source(state)
            return catalog_view(source, request.args.get("refresh") == "1", include_patients=True)

    @api.get("/conversations/<uuid:identifier>/inventory-report")
    def inventory_report(identifier):
        with lock_for(identifier):
            state = load(identifier)
            if request.args.get("revision", type=int) != state["revision"]:
                raise Conflict("对话范围已更新，请刷新后重新导出。")
            source = require_source(state)
            available = _within_patients(catalog(source, refresh=True)[0], state.get("patient_ids", []))
            records = scope(available, state["record_ids"], "", default_all=True)
            result = {
                "records": [{**row.public(), "features": {}} for row in records],
                "record_dates": {row.id: row.acq_date for row in records if row.acq_date},
                "config": {"generated_at": utc_now(), "conversation": {"purpose": "inventory"}},
            }
        return send_file(
            render_word_report(result, str(identifier)),
            mimetype=WORD_MIME, as_attachment=True, download_name=word_filename(result, identifier),
        )

    @api.post("/conversations/<uuid:identifier>/cancel")
    def cancel_chat_run(identifier):
        query = decode(Revision)
        with lock_for(identifier):
            state = load(identifier)
            if state["revision"] != query.revision:
                raise Conflict("对话已更新，请刷新后重试。")
            run = state.get("active_run")
            return jsonify(accepted=bool(run and cancel_run(run["id"])))

    @api.get("/conversations/<uuid:identifier>")
    def get_chat(identifier):
        with lock_for(identifier):
            state = load(identifier)
            if state["active_run"]:
                run = state["active_run"]
                status = status_for(run["id"])
                if status["state"] not in {"pending", "running"}:
                    state["active_run"] = None
                    data = result_for(run["id"]) if status["state"] in {"complete", "needs_review"} else None
                    if data:
                        state["last_run_id"] = run["id"]
                        _message(
                            state,
                            "result",
                            result_intro(data) + (EEG_LIMIT if data.get("config", {}).get("conversation", {}).get("purpose") == "followup" else ""),
                            facts=_rows(result_facts(data)),
                            workflow=data.get("workflow", [])
                            if run.get("task_mode") == "planned"
                            else [],
                            run_stages=list(dict.fromkeys(item["stage"] for item in status.get("trace", []))),
                            skill_evidence=data.get("skill_evidence"),
                            run_id=run["id"],
                            plan_id=run["plan_id"],
                        )
                    else:
                        if state["draft"] and state["draft"]["id"] == run["plan_id"]:
                            state["draft"].pop("run_id", None)
                        _message(
                            state,
                            "status",
                            status.get("error")
                            or "分析未生成结果。当前计划可再次运行。",
                            skill_evidence=status.get("skill_evidence"),
                        )
                    save(state)
            return view(state)

    @api.post("/conversations/<uuid:identifier>/selection")
    def select(identifier):
        query = decode(Selection)
        ids = list(dict.fromkeys(query.record_ids))
        with lock_for(identifier):
            state = load(identifier)
            verify(state, query.revision)
            source = query.source if query.source is not None else require_source(state)
            workspace = registry.get(source)
            if query.source is not None:
                registry.managed(source, create=True)
            changed = state["source"] != source
            patient_ids = [] if changed else state.get("patient_ids", [])
            available = _within_patients(catalog(source)[0], patient_ids) if ids or patient_ids else []
            records = scope(available, ids, "") if ids else []
            if not changed and set(ids) == set(state["record_ids"]):
                return view(state)
            state.update(source=source, record_ids=ids, patient_ids=patient_ids,
                         config=None, last_run_id=None, draft=None)
            if changed:
                if state.get("model_usage"):
                    state["model_usage"]["last"] = None
                if state["messages"]:
                    _message(
                        state, "status",
                        f"此对话已绑定工作区「{workspace.name}」。后续查询与分析使用此目录。",
                    )
            label = _display_scope(records)
            if label:
                state["title"] = " / ".join(
                    dict.fromkeys((row.subject_id or row.id[:6]) for row in records)
                )[:56]
            state["updated"] = utc_now()
            save(state)
            return view(state)

    @api.get("/analysis/defaults")
    def analysis_defaults():
        return jsonify(PipelineConfig(fallback=False).model_dump(mode="json"))

    @api.post("/conversations/<uuid:identifier>/analysis-settings")
    def save_analysis_settings(identifier):
        query = decode(AnalysisSettings)
        with lock_for(identifier):
            state = load(identifier)
            verify(state, query.revision)
            config = query.config.model_dump(mode="json") if query.config else None
            if config != state.get("analysis_settings"):
                state.update(analysis_settings=config, config=None, draft=None, updated=utc_now())
                save(state)
            return view(state)

    @api.post("/conversations/<uuid:identifier>/patients")
    def attach_patients(identifier):
        query = decode(PatientSelection)
        ids = list(dict.fromkeys(query.patient_ids))
        with lock_for(identifier):
            state = load(identifier)
            verify(state, query.revision)
            source = require_source(state)
            rows = {item["id"]: item for item in patient_catalog(catalog(source)[0])}
            if any(patient not in rows for patient in ids):
                raise ClinicalError("所选患者已不在当前工作区，请刷新列表。")
            recordings = [record["id"] for patient in ids for record in rows[patient]["records"]]
            if len(recordings) > 100:
                raise ClinicalError("一次对话范围最多纳入 100 份记录，请减少患者或按记录选择。")
            if ids == state.get("patient_ids", []) and recordings == state["record_ids"]:
                return view(state)
            state.update(patient_ids=ids, record_ids=recordings, config=None, draft=None, last_run_id=None)
            facts = []
            if ids:
                names = [rows[patient]["name"] or rows[patient]["registered_id"] or "目录患者" for patient in ids]
                shown = "、".join(names[:5]) + ("等" if len(names) > 5 else "")
                text = f"已将 {shown} 加入对话（{len(ids)} 位患者，{len(recordings)} 份记录）。"
                for identifier, name in zip(ids[:5], names):
                    patient = rows[identifier]
                    label = f"{name} · {patient['registered_id']}" if patient["name"] and patient["registered_id"] else name
                    visits = patient["records"]
                    latest = next((item["date"] for item in visits if item["date"]), None)
                    facts.append({"label": label, "value": f"{len(visits)} 份记录" + (f" · 最近采集 {latest}" if latest else "")})
            else:
                text = "已清除患者选择。后续查询将使用当前工作区。"
            _message(state, "status", text, facts=facts, skill="patient_scope")
            save(state)
            return view(state)

    @api.post("/conversations/<uuid:identifier>/copies")
    def copy_selection(identifier):
        query = decode(CopySelection)
        with lock_for(identifier):
            state = load(identifier)
            verify(state, query.revision)
            source = require_source(state)
            available = _within_patients(catalog(source, refresh=True)[0], state.get("patient_ids", []))
            records = scope(available, list(dict.fromkeys(query.record_ids)), "")
            return jsonify(registry.copy_records(source, records)), 201

    @api.post("/conversations/<uuid:identifier>/messages")
    def send(identifier):
        query = decode(Turn)
        if request.args.get("stream") != "1":
            return jsonify(handle_turn(identifier, query))
        if not stream_slots.acquire(blocking=False):
            raise Conflict("已有多轮消息正在处理，请稍后重试。")
        app = current_app._get_current_object()
        events = Queue()

        def run():
            try:
                with app.app_context():
                    state = handle_turn(identifier, query, events.put)
                events.put({"type": "complete", "state": state})
            except (Conflict, Timeout) as error:
                events.put({"type": "error", "status": 409, "error": str(error) if isinstance(error, Conflict) else "当前对话正在处理另一项操作。"})
            except ClinicalError as error:
                events.put({"type": "error", "status": 400, "error": str(error)})
            except HTTPException as error:
                events.put({"type": "error", "status": error.code, "error": "该对话不可用。"})
            except Exception:
                app.logger.exception("Streaming turn failed")
                events.put({"type": "error", "status": 500, "error": "消息处理未完成，请重试。"})
            finally:
                stream_slots.release()

        worker = Thread(target=run, name="clinical-chat-turn", daemon=True)
        try:
            worker.start()
        except RuntimeError:
            stream_slots.release()
            raise

        def stream_turn():
            while True:
                try:
                    event = events.get(timeout=8)
                except Empty:
                    yield "\n"
                    continue
                yield encode(event) + "\n"
                if event["type"] != "stage":
                    return

        return Response(stream_turn(), content_type="application/x-ndjson; charset=utf-8")

    def handle_turn(identifier, query, emit=lambda event: None):
        text = query.text.strip()
        if not text:
            raise ClinicalError("请输入分析指令或补充参数。")
        with lock_for(identifier):
            state = load(identifier)
            turn_id = str(query.turn_id) if query.turn_id else None
            fingerprint = sha256(encode([text, query.action, query.plan_id]).encode("utf-8")).hexdigest()
            if turn_id:
                recorded = next((item for item in state["messages"] if item.get("turn_id") == turn_id), None)
                if recorded:
                    if recorded.get("request_digest") != fingerprint:
                        raise Conflict("消息编号已被另一条指令使用。")
                    return public_state(state)
            verify(state, query.revision)
            previous = state["draft"]
            if query.action not in {None, "use_psd", "choose_event"}:
                raise ClinicalError("未知的计划操作。")
            if query.action and (
                not previous
                or previous["id"] != query.plan_id
                or not previous["blockers"]
            ):
                raise Conflict("这个问题已被新的计划替代。")
            if query.action == "choose_event" and not any(
                text in item["options"]
                for item in previous["blockers"]
                if item["field"] == "event_label"
            ):
                raise ClinicalError("请选择计划中列出的事件。")
            if query.action == "use_psd":
                text = "先用当前病例查看频段功率。"
            usage = TurnUsage()
            steps = []
            started = perf_counter()
            _message(state, "user", text, turn_id=turn_id, request_digest=fingerprint)
            reply_index = len(state["messages"])

            def finish():
                replies = state["messages"][reply_index:]
                for reply in replies:
                    reply["agent"] = True
                if replies and any(item["stage"] != "route" for item in steps):
                    replies[0]["steps"] = steps
                state["model_usage"] = usage.record(state.get("model_usage"))
                save(state)
                return public_state(state)

            def step(stage, label):
                event = {"stage": stage, "label": label, "elapsed_ms": round((perf_counter() - started) * 1000)}
                steps.append(event)
                emit({"type": "stage", **event})

            if not query.action:
                if re.match(
                    r"^(?:请)?(?:先别|别|不要|无需|暂停|停止|取消)(?:再|先|自动)?\s*(?:分析|计算|运行|执行|计划|任务)",
                    text,
                ):
                    state["draft"] = None
                    _message(
                        state,
                        "assistant",
                        "当前没有启动新的分析。",
                        origin="local",
                        skill="abstain",
                    )
                    return finish()
                if re.fullmatch(r"(?:请\s*)?(?:你|您)?(?:有(?:哪[些类]|什么)功能|能做(?:什么|哪些事)|可以做(?:什么|哪些事)|(?:能|可以)(?:进行|使用|调用|支持)?(?:哪些|什么)工具(?:调用)?|(?:列举|列出|查看|展示)(?:一下)?(?:全面的|所有|全部|可用的|你支持的)?工具(?:清单)?|工具清单)[？?。！!\s]*", text):
                    labels = {
                        "ingest_recording": "读取并标准化 BDF、EDF、BrainVision、HS Stroke 与 Wang EEG MAT",
                        "preprocess": "滤波、重参考与坏道处理",
                        "epoch_recording": "按事件、连续滑窗或静息协议切段",
                        "audit_epochs": "审计有效片段及剔除原因",
                        "compute_psd": "功率谱及绝对、相对频段功率",
                        "compute_erp": "事件相关电位、峰值和潜伏期",
                        "compute_timefreq_erd_ers": "时频分析与任务相关功率变化",
                        "compute_connectivity": "导联功能连接（Coherence、PLV、wPLI）",
                        "compute_lateralization": "左右对称性与侧化（BSI、LI）",
                        "clinical_statistics": "被试内、访视配对及组间统计",
                    }
                    _message(
                        state, "assistant",
                        f"当前有 {len(TOOL_CONTRACTS)} 项分析工具。也可以查看患者清单、访视覆盖、质控和已有报告。",
                        origin="local", skill="help",
                        facts=[{"label": name, "value": labels.get(name, "分析工具")} for name in TOOL_CONTRACTS],
                    )
                    return finish()
                for skill, reply in (
                    ("utility", utility_reply(text)),
                    ("knowledge", knowledge_reply(text)),
                ):
                    if reply:
                        if state["title"] in {"新分析", "新对话"}:
                            state["title"] = text[:42]
                        _message(state, "assistant", reply, origin="local", skill=skill)
                        return finish()
            step("route", "识别任务")
            try:
                if not query.action and WORKSPACE_QUERY.search(text) and not _feature_intent(text):
                    workspace = registry.get(state["source"]) if state["source"] else None
                    _message(state, "assistant",
                             f"当前对话已绑定「{workspace.name}」。" if workspace else "当前对话尚未绑定工作区。",
                             origin="local", skill="workspace", workspace_action=True)
                    return finish()
                patient = re.sub(
                    r"^(?:选择|切换到|只看)\s*(?:患者|病例|受试者)?\s*", "", text
                ).rstrip("。！! ")
                if not query.action and SUBJECT.fullmatch(patient):
                    step("catalog", "查找当前工作区内的记录")
                    records = [
                        row
                        for row in catalog(require_source(state))[0]
                        if row.subject_id
                        and row.subject_id.casefold() == patient.casefold()
                    ]
                    if not records:
                        raise ClinicalError(
                            "当前工作区找不到这个患者编号。请核对编号或调整数据范围。"
                        )
                    ids = [row.id for row in records]
                    if ids != state["record_ids"]:
                        state.update(
                            record_ids=ids, patient_ids=[], draft=None, config=None, last_run_id=None
                        )
                    if state["title"] in {"新分析", "新对话"}:
                        state["title"] = records[0].subject_id
                    _message(
                        state,
                        "assistant",
                        f"已选择 {records[0].subject_id} 的 {len(records)} 份记录。",
                        origin="local",
                        skill="selection",
                        catalog=True,
                    )
                    return finish()
                followup = not query.action and bool(FOLLOWUP.search(text))
                repeat_config = not query.action and bool(REPEAT_CONFIG.fullmatch(text))
                if repeat_config and not state["config"]:
                    raise ClinicalError("当前数据范围还没有可沿用的分析配置。请先说明要分析的指标。")
                navigation = RESULT_NAVIGATION.fullmatch(text)
                asking_result = bool(
                    re.search(
                        r"^(?:为什么|为啥|解释|报告(?:在哪|是什么)|查看报告|看报告|查看质控|看质控|质控(?:怎么|怎么样|剔除|排除|保留)|上次结果|结果(?:如何|怎么样))",
                        text,
                    )
                    or QC_RESULT.search(text) and not re.search(r"再|重新|改成|调整", text)
                )
                if not query.action and (
                    navigation
                    or asking_result
                    or followup
                    and re.search(r"上次|这次|刚才|本次结果", text)
                ):
                    step("result", "查找本对话的计划或已有结果")
                    data = (
                        result_for(state["last_run_id"])
                        if state["last_run_id"]
                        else None
                    )
                    if navigation:
                        target = navigation["target"]
                        _message(
                            state, "assistant",
                            f"这是本对话最近一次分析的{target}。" if data
                            else f"当前对话还没有已完成的分析，暂时没有可打开的{target}。",
                            origin="local", skill="result_navigation",
                            **({"run_id": state["last_run_id"], "pane": RESULT_PANES[target], "auto_open": True} if data else {}),
                        )
                        return finish()
                    topic, facts, pane = explanation_facts(data, text, previous)
                    anchors = {
                        "run_id": state["last_run_id"] if pane else None,
                        "pane": pane,
                    }
                    if followup and data:
                        _message(
                            state,
                            "assistant",
                            result_intro(data)
                            + "康复进展需结合功能量表和临床随访复核。",
                            facts=_rows(facts),
                            origin="local",
                            skill="result",
                            **anchors,
                        )
                    else:
                        answer(state, topic, facts, usage, step, **anchors)
                else:
                    intent = (
                        (
                            "perception"
                            if perception_request(text)
                            else read_only_intent(text)
                        )
                        if not query.action and not followup
                        else None
                    )
                    pending = previous["blockers"] if previous else []
                    tools = _feature_intent(text)
                    quality_only = bool(QUALITY_ONLY.search(text)) and not tools
                    suggestion, model_note = None, None
                    parameter_turn = not tools and (
                        QC_THRESHOLD.search(text)
                        or (previous or state["config"]) and recording_window(text) is not None
                        or pending
                        and (
                            re.search(
                                r"基线|基准|分析窗|事件标签|对齐|[-+]?\d(?:\.\d+)?\s*[,，]",
                                text,
                            )
                            or any(text in item["options"] for item in pending)
                        )
                        or state["config"]
                        and CHANNEL.search(text)
                        and not re.search(r"计算|分析|对比|比较|画图|汇总", text)
                    )
                    if (
                        model
                        and not query.action
                        and not intent
                        and not followup
                        and not quality_only
                        and not repeat_config
                        and not parameter_turn
                        and (not model.offline or not tools)
                    ):
                        suggestion, model_note = model.suggest(
                            text, (state["config"] or {}).get("features", []),
                            observe=usage.observe,
                            on_request=lambda: step("model_plan", "调用模型识别分析意图"),
                        )
                    if (
                        not intent
                        and not tools
                        and suggestion
                        and suggestion.action in {"catalog", "coverage", "help"}
                    ):
                        intent = suggestion.action
                    if intent == "help":
                        answer(state, "help", {}, usage, step)
                        return finish()
                    analysis = bool(
                        query.action
                        or followup
                        or repeat_config
                        or tools
                        or parameter_turn
                        or quality_only
                        or suggestion
                        and suggestion.action == "analysis"
                        or re.search(
                            r"分析|统计|计算|对比|比较|质控|滤波|静息|滑窗|分段|频带|基准窗|分析窗|阈值|取消统计",
                            text,
                            re.IGNORECASE,
                        )
                    )
                    if (
                        model
                        and model.offline
                        and analysis
                        and not intent
                        and not (
                            tools
                            or suggestion
                            or query.action
                            or parameter_turn
                            or quality_only
                            or state["config"]
                            or (state.get("analysis_settings") or {}).get("features")
                            or followup
                        )
                    ):
                        _message(
                            state,
                            "assistant",
                            "请说明要分析的指标，例如频段功率、ERP 或功能连接。",
                            origin="local",
                            skill="clarify",
                        )
                        return finish()
                    if not (intent or analysis):
                        if state["title"] in {"新分析", "新对话"}:
                            state["title"] = text[:42]
                        _message(
                            state,
                            "assistant",
                            "我可以回答日期、时间、基本算式和脑电概念，也可以查数据目录。你想问哪一类？",
                            origin="local",
                            skill="unsupported",
                        )
                        return finish()
                    source = require_source(state)
                    step("catalog", "读取当前工作区与数据范围")
                    all_records, _ = catalog(source)
                    all_records = _within_patients(all_records, state.get("patient_ids", []))
                    if (
                        not query.action
                        and (intent or analysis)
                        and not followup and DATE_SCOPE.search(text) and not acquisition_dates(text)[0]
                    ):
                        raise ClinicalError(
                            "请选择本次分析的患者与记录。随访查询可以使用「近一个月」或「最近 28 天」。"
                        )
                    scope_text = text if not query.action else ""
                    if not intent and (
                        followup
                        or suggested_comparison(text, suggestion) == "paired_visit"
                    ):
                        scope_text += " " + COMPARISONS["paired_visit"]
                    records = scope(
                        all_records,
                        state["record_ids"],
                        scope_text,
                        default_all=True,
                        followup=followup,
                    )
                    if intent == "perception":
                        step("metadata", "读取记录头和事件标注")
                        if state["title"] in {"新分析", "新对话"}:
                            state["title"] = "记录感知"
                        _message(
                            state,
                            "assistant",
                            facts=recording_facts(records),
                            origin="local",
                            skill="perception",
                            catalog=True,
                        )
                        return finish()
                    if intent in {"catalog", "coverage"}:
                        step("summary", "汇总记录和访视")
                        if intent == "catalog" and re.search(r"(?:哪些|什么|所有|全部)(?:位)?患者|患者(?:清单|名单|都有谁)", text):
                            entries = patient_catalog(records)
                            shown = entries[:12]
                            summary = f"当前范围识别到 {len(entries)} 位患者。"
                            if len(entries) > len(shown):
                                summary += "下面列出前 12 位，完整名单可在「患者清单」查看。"
                            _message(
                                state, "assistant", summary, origin="local", skill="catalog", catalog=True,
                                facts=[
                                    {"label": row["name"] or row["registered_id"] or row["id"],
                                     "value": f"{len(row['records'])} 份记录"}
                                    for row in shown
                                ],
                            )
                            return finish()
                        if state["title"] in {"新分析", "新对话"}:
                            state["title"] = (
                                "数据概览" if intent == "catalog" else "访视覆盖"
                            )
                        answer(
                            state,
                            intent,
                            catalog_facts(records, intent),
                            usage,
                            step,
                            catalog=True,
                        )
                        return finish()
                    if not records:
                        raise ClinicalError(
                            "当前范围没有 EEG 记录。可打开「患者」刷新目录。"
                        )
                    paired = None
                    if followup:
                        subjects = {row.subject_id for row in records if row.subject_id}
                        if len(subjects) > 1 and not (COHORT.search(text) or state["record_ids"]):
                            raise ClinicalError(
                                "请在「患者」中选择一位或多位患者，或明确说明要查看当前工作区的多患者随访。"
                            )
                        step("followup", "核对基线、随访日期与可配对患者")
                        paired = select_followup(records, text)
                        if not paired.records:
                            _message(state, "assistant", AVAILABLE_METRICS + "当前缺少可核对的基线与随访对照。" + EEG_LIMIT,
                                     origin="local", skill="followup_availability",
                                     facts=[{"label": "可用性", "value": note} for note in paired.notes()])
                            return finish()
                        records = paired.records
                    if len(records) > 100:
                        raise ClinicalError(
                            "每次分析最多选择 100 份记录，请缩小病例范围。"
                        )
                    ids = [item.id for item in records]
                    old_ids = set(state["record_ids"])
                    old_subjects = {
                        item.subject_id or item.id
                        for item in all_records
                        if item.id in old_ids
                    }
                    new_subjects = {item.subject_id or item.id for item in records}
                    scope_changed = bool(old_ids) and old_subjects != new_subjects
                    missing = (
                        "baseline_window"
                        if any(item["field"] == "baseline_window" for item in pending)
                        else next((item["field"] for item in pending), None)
                    )
                    step("validate", "检查文件头、参数和工具前置条件")
                    pairing = paired.provenance() if paired else (
                        previous.get("pairing")
                        if previous and (parameter_turn or repeat_config)
                        and set(ids) == set(previous["record_ids"]) else None
                    )
                    plan = build_plan(
                        records,
                        text,
                        (None if scope_changed else state["config"]) or state.get("analysis_settings"),
                        action=query.action,
                        resolving=None if scope_changed else missing,
                        suggestion=suggestion
                        if suggestion and suggestion.action == "analysis"
                        else None,
                        model_note="沿用本对话的数据范围和分析配置。" if repeat_config else model_note,
                        followup=followup,
                        followup_levels=paired.levels if paired else None,
                        followup_notes=paired.notes() if paired else (),
                        visit_levels=pairing["levels_by_record"] if pairing else None,
                    )
                    inherited_goal = (
                        previous.get("objective")
                        if previous
                        and not scope_changed
                        and not _feature_intent(text)
                        and query.action != "use_psd"
                        else None
                    )
                    plan["objective"] = inherited_goal or text
                    if pairing and (plan["config"].get("statistics") or paired):
                        plan["pairing"] = pairing
                    plan.update(
                        source=source,
                        record_ids=ids,
                        parent_run_id=None if scope_changed else state["last_run_id"],
                        skill="exploration",
                        purpose="followup"
                        if followup
                        else "research"
                        if len({row.subject_id for row in records}) > 1
                        else "analysis",
                    )
                    plan["skill_snapshot"] = skill_snapshot(plan["skill"])
                    plan["skill_evidence"] = plan_evidence(plan["skill_snapshot"], plan["blockers"])
                    plan["task"] = task_policy(
                        plan,
                        explicit_tool=bool(tools) and plan["routing"] != "provider_model_with_schema",
                        revised=bool(
                            parameter_turn or query.action or repeat_config or QC_THRESHOLD.search(text)
                        ),
                    )
                    plan["report_templates"] = [
                        TITLES[name] for name in report_candidates(
                            [{"subject_id": row.subject_id, "acq_date": row.acq_date, "group": row.group}
                             for row in records],
                            plan["config"], purpose=plan["purpose"],
                        )
                    ]
                    simple = plan["task"]["mode"] == "quick"
                    if not simple:
                        plan["steps"] = workflow_steps(plan["config"], DISPLAY)
                    state.update(record_ids=ids, config=plan["config"], draft=plan)
                    if scope_changed:
                        state["last_run_id"] = None
                    if state["title"] in {"新分析", "新对话"}:
                        state["title"] = text[:42]
                    if (
                        simple
                        and re.search(
                            r"计算|运行|执行|\bcompute\b", text, re.IGNORECASE
                        )
                    ):
                        step("enqueue", "提交本地频段功率计算")
                        try:
                            start_reviewed(state, plan, automatic=True)
                        except Conflict as error:
                            _message(state, "recipe", plan=_public_plan(plan), skill="exploration")
                            _message(state, "status", str(error))
                    else:
                        step("plan", "列出待补充参数" if plan["blockers"] else "生成待确认方案")
                        _message(
                            state,
                            "recipe" if simple else "plan",
                            "可比较" + "、".join(plan["features"]) + "。" + EEG_LIMIT if paired else "",
                            facts=[{"label": "随访核对", "value": note} for note in paired.notes()] if paired else [],
                            plan=_public_plan(plan),
                            skill="exploration",
                        )
            except (ClinicalError, OSError) as exc:
                if previous and not previous["blockers"]:
                    state["draft"] = None
                reason = (
                    str(exc)
                    if isinstance(exc, ClinicalError)
                    else "病例文件读取失败，请刷新病例目录。"
                )
                _message(state, "status", reason, workspace_action=not state["source"])
            except ValidationError as exc:
                if previous and not previous["blockers"]:
                    state["draft"] = None
                message = exc.errors(
                    include_input=False, include_context=False, include_url=False
                )[0]["msg"]
                _message(state, "status", f"参数需要修正。{message}")
            return finish()

    def start_reviewed(state, plan, *, automatic=False):
        source = require_source(state)
        if plan["source"] != source:
            raise Conflict("此计划所属的工作区已变化，请重新规划。")
        all_records, _ = catalog(source, refresh=source != "demo")
        records = scope(_within_patients(all_records, state.get("patient_ids", [])), plan["record_ids"], "")
        snapshot = skill_snapshot(plan.get("skill", "exploration"))
        if plan.get("skill_snapshot") and plan["skill_snapshot"] != snapshot:
            raise Conflict("该计划使用的分析技能版本已变化，请重新生成计划。")
        config = validate_plan(plan, records)
        provenance = {
            "id": state["id"],
            "plan_id": plan["id"],
            "parent_run_id": plan["parent_run_id"],
            "notes": plan["notes"],
            "routing": plan["routing"],
            "skill": plan.get("skill", "exploration"),
            "skill_snapshot": snapshot,
            "approval": "direct" if automatic else "confirmed",
            "task_mode": plan.get("task", {}).get("mode", "planned"),
            "purpose": plan.get("purpose", "analysis"),
            "steps": plan.get("steps", []),
            "versions": dict(zip(plan["record_ids"], plan["versions"])),
            "pairing": plan.get("pairing"),
        }
        instruction = plan["objective"]
        if instruction != plan["instruction"]:
            instruction = f"{instruction}\n本轮补充 {plan['instruction']}"
        run_id = enqueue(source, instruction, config, records, approved=provenance)
        plan["run_id"] = run_id
        state["active_run"] = {
            "id": run_id,
            "plan_id": plan["id"],
            "task_mode": provenance["task_mode"],
        }
        _message(
            state,
            "running",
            "正在本机计算频段功率。"
            if automatic
            else "正在按确认范围逐份分析，并核对每项结果。",
            run_id=run_id,
            plan_id=plan["id"],
            skill="exploration",
        )

    @api.post("/conversations/<uuid:identifier>/execute")
    def execute(identifier):
        query = decode(Approval)
        with lock_for(identifier):
            state = load(identifier)
            verify(state, query.revision)
            plan = state["draft"]
            if not plan or plan["id"] != query.plan_id or plan.get("run_id"):
                raise Conflict("请选择当前尚未执行的计划。")
            start_reviewed(state, plan)
            save(state)
            return view(state), 202
