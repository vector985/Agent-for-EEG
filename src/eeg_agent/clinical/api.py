"""Loopback routes for the clinical workbench."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from threading import Event, Lock
from time import perf_counter, sleep
from uuid import uuid4

from flask import Blueprint, abort, current_app, jsonify, request, send_file
from pydantic import Field, ValidationError

from ..engine import encode, write_atomic
from .agent import select_records
from .contracts import TOOL_CONTRACTS, ClinicalError, Params, PipelineConfig
from .conversations import Conflict, register_conversations
from .demo import demo_catalog
from .ingest import catalog_summary, ingest_metadata, scan_catalog
from .model_planner import ChatPlanner, Preference, register_model_settings
from .patients import patient_catalog
from .pipeline import RunCancelled, execute_pipeline
from .skill_evidence import run_evidence
from .skills import SKILLS, skill_snapshot
from .waveform import read_waveforms
from .word_report import WORD_MIME, render_word_report, word_filename
from .workflow import review_summary
from .workspaces import Workspaces, checked_path, register_workspaces


class Request(Params):
    source: str = "real"
    record_ids: list[str] = Field(default_factory=list, max_length=100)
    instruction: str = Field(default="", max_length=4000)
    config: PipelineConfig = Field(default_factory=PipelineConfig)


class WaveformQuery(Params):
    channel: str = Field(min_length=1, max_length=120)
    start_s: float = Field(0, ge=0)
    span_s: float = Field(10, ge=0.25, le=30)


PUBLIC_OUTPUTS = {
    "pipeline-config.json",
    "qc-rules.json",
    "results.json",
    "trace.json",
    "report.md",
    "report.docx",
    "statistics.png",
    "statistics.svg",
}


def create_blueprint(
    dataset_root,
    output_root,
    planner=None,
    *,
    planner_env=None,
    extra_workspaces=(),
    offline=False,
):
    api = Blueprint("clinical", __name__, url_prefix="/api/clinical")
    root = Path(output_root).resolve()
    queue = ThreadPoolExecutor(max_workers=1, thread_name_prefix="eeg-clinical")
    catalog_lock = Lock()
    sources = {}
    run_locations = {}
    active = {}
    active_lock = Lock()
    status_lock = Lock()
    registry = Workspaces(root / "workspaces.json", dataset_root, extra_workspaces)
    register_workspaces(api, registry)

    def catalog(source, refresh=False):
        path = registry.input_root(source)
        with catalog_lock:
            if refresh or source not in sources:
                sources[source] = (
                    scan_catalog(path)
                    if source != "demo"
                    else (
                        demo_catalog(registry.managed(source, "fixtures", create=True)),
                        ["合成记录包含两次访视和两个模拟组，用于演示。"],
                    )
                )
            return sources[source]

    def run_directory(run_id):
        identifier = str(run_id)
        if identifier in run_locations:
            folder = registry.managed(run_locations[identifier], "runs")
            return checked_path(folder / identifier)
        for source in registry.keys():
            try:
                folder = checked_path(registry.managed(source, "runs") / identifier)
            except ClinicalError:
                continue
            if folder.is_dir():
                run_locations[identifier] = source
                return folder
        return checked_path(root / identifier)  # Older runs remain readable.

    def run_file(run_id, name):
        return checked_path(run_directory(run_id) / name)

    def persist(run_id, **state):
        with status_lock:
            for attempt in range(4):
                try:
                    write_atomic(run_file(run_id, "status.json"), encode(state))
                except PermissionError:
                    if attempt == 3:
                        raise
                    sleep(0.02 * (attempt + 1))
                else:
                    return

    def read_status(path):
        # The worker replaces the status file while clients poll it. On Windows,
        # a read can hit a sharing violation during that replacement.
        with status_lock:
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return {
                    "state": "missing",
                    "trace": [],
                    "error": "本地运行记录已不可用。",
                }

    @api.errorhandler(ClinicalError)
    def input_error(error):
        return jsonify(error=str(error)), 400

    def catalog_view(source, refresh=False, *, include_patients=False, period=(None, None)):
        records, notes = catalog(source, refresh)
        start, end = period
        if start or end:
            records = [
                row for row in records
                if row.acq_date and (not start or row.acq_date >= start)
                and (not end or row.acq_date <= end)
            ]
        return jsonify(
            records=[{**record.public(), "acq_date": record.acq_date} for record in records],
            summary=catalog_summary(records),
            notes=notes,
            **({"patients": patient_catalog(records)} if include_patients else {}),
        )

    @api.get("/catalog")
    def get_catalog():
        try:
            period = tuple(request.args.get(key) for key in ("date_from", "date_to"))
            if any(day is not None and day != date.fromisoformat(day).isoformat() for day in period):
                raise ValueError("noncanonical date")
        except ValueError:
            raise ClinicalError("采集日期须使用有效的 YYYY-MM-DD。") from None
        if all(period) and period[0] > period[1]:
            raise ClinicalError("采集日期范围的起点需早于或等于终点。")
        return catalog_view(
            request.args.get("source", "real"), request.args.get("refresh") == "1", period=period,
        )

    @api.get("/recordings/<identifier>")
    def inspect(identifier):
        records, _ = catalog(request.args.get("source", "real"))
        record = next((item for item in records if item.id == identifier), None)
        if record is None:
            abort(404)
        return jsonify(ingest_metadata(record).metadata())

    @api.get("/skills")
    def skills():
        return jsonify(skills=[{**entry, **skill_snapshot(key)} for key, entry in SKILLS.items()])

    @api.get("/contracts")
    def contracts():
        return jsonify(
            {name: contract.describe() for name, contract in TOOL_CONTRACTS.items()}
        )

    def perform(run_id, output_dir, instruction, config, records, approved, stop, queued_at):
        queue_ms = round((perf_counter() - queued_at) * 1000)
        trace = []
        steps = (approved or {}).get("steps", [])
        reviews = review_summary(steps, [])

        def update(step):
            nonlocal reviews
            trace.append(step)
            if steps and step["stage"] == "review_step":
                reviews = review_summary(steps, trace)
            persist(
                run_id,
                state="running",
                queue_ms=queue_ms,
                trace=trace,
                workflow=reviews,
            )

        try:
            outcome = execute_pipeline(
                records,
                instruction,
                config,
                checked_path(output_dir),
                update,
                planner,
                approved=approved,
                report_planner=chat_planner if approved else None,
                cancelled=stop.is_set,
            )
            persist(
                run_id,
                state=outcome["state"],
                queue_ms=queue_ms,
                timing_ms=outcome["timing_ms"],
                trace=trace,
                workflow=outcome["workflow"],
                skill_evidence=outcome["skill_evidence"],
            )
        except RunCancelled:
            persist(run_id, state="cancelled", queue_ms=queue_ms, trace=trace,
                    workflow=review_summary(steps, trace, final=True),
                    error="分析已停止。可以修改参数或重新运行。")
        except Exception:
            persist(
                run_id,
                state="failed",
                trace=trace,
                workflow=review_summary(steps, trace, final=True) if steps else [],
                error="分析未完成，请检查配置或本地服务日志。",
                skill_evidence=run_evidence(
                    "failed", trace, (approved or {}).get("skill_snapshot") or skill_snapshot("exploration")
                ),
            )
            current_app.logger.exception("Local analysis failed")
        finally:
            with active_lock:
                active.pop(run_id, None)

    def enqueue(source, instruction, config, selected, *, approved=None):
        if len(selected) > 100:
            raise ClinicalError("请缩小批次，每次最多处理 100 份记录。")
        with active_lock:
            if len(active) >= 3:
                raise Conflict("已有任务等待运行，请稍后重试。")
            run_id = str(uuid4())
            output_dir = checked_path(registry.managed(source, "runs", create=True) / run_id)
            output_dir.mkdir()
            run_locations[run_id] = source
            steps = (approved or {}).get("steps", [])
            persist(
                run_id, state="pending", trace=[], workflow=review_summary(steps, [])
            )
            stop = Event()
            queued_at = perf_counter()
            app = current_app._get_current_object()

            def execute():
                with app.app_context():
                    perform(run_id, output_dir, instruction, config, selected, approved, stop, queued_at)

            active[run_id] = (stop, queue.submit(execute))
        return run_id

    def cancel_run(run_id):
        with active_lock:
            entry = active.get(run_id)
            if entry is None:
                return False
            stop, future = entry
            stop.set()
            if future.cancel():
                persist(run_id, state="cancelled", trace=[], workflow=[],
                        error="排队任务已取消。可以修改参数或重新运行。")
                active.pop(run_id, None)
            return True

    @api.post("/runs")
    def start():
        request.max_content_length = 128 * 1024
        try:
            query = Request.model_validate(request.get_json())
        except ValidationError as exc:
            return jsonify(
                error="配置不符合契约",
                details=exc.errors(
                    include_input=False, include_url=False, include_context=False
                ),
            ), 400
        current, _ = catalog(query.source)
        selected = select_records(current, query.record_ids, query.instruction)
        return jsonify(id=enqueue(query.source, query.instruction, query.config, selected)), 202

    def status_for(run_id):
        path = run_file(run_id, "status.json")
        state = read_status(path)
        if state["state"] in {"pending", "running"}:
            with active_lock:
                entry = active.get(str(run_id))
                if entry:
                    state["cancel_requested"] = entry[0].is_set()
                else:
                    state = read_status(path)
                    if state["state"] in {"pending", "running"}:
                        state.update(
                            state="interrupted",
                            error="本地服务已重启，可使用原配置重新运行。",
                        )
        return state

    @api.get("/runs/<uuid:run_id>")
    def event_status(run_id):
        state = status_for(run_id)
        if state["state"] == "missing":
            abort(404)
        return jsonify(state)

    def result_for(run_id):
        path = run_file(run_id, "results.json")
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    @api.get("/runs/<uuid:run_id>/waveform/<record_id>")
    def waveform(run_id, record_id):
        if not re.fullmatch(r"[a-zA-Z0-9-]{1,64}", record_id):
            abort(404)
        path = run_file(run_id, f"waveform-{record_id}.npz")
        if not path.is_file():
            abort(404)
        try:
            view = WaveformQuery.model_validate(request.args.to_dict())
        except ValidationError:
            raise ClinicalError("波形预览要求有效导联与时间范围。") from None
        return jsonify(read_waveforms(path, **view.model_dump()))

    @api.get("/runs/<uuid:run_id>/files/<name>")
    def output(run_id, name):
        if name not in PUBLIC_OUTPUTS and not re.fullmatch(
            r"statistics-[2-5]\.(?:png|svg)", name
        ):
            abort(404)
        file = run_file(run_id, name)
        if name == "report.docx":
            result = result_for(run_id)
            if result is not None:
                filename = word_filename(result, run_id)
                named = run_file(run_id, filename)
                if named.is_file() or file.is_file():
                    return send_file(
                        named if named.is_file() else file,
                        mimetype=WORD_MIME, as_attachment=True, download_name=filename,
                    )
                return send_file(
                    render_word_report(result, str(run_id), result.get("record_dates")),
                    mimetype=WORD_MIME, as_attachment=True, download_name=filename,
                )
        if not file.is_file():
            abort(404)
        attachment = name != "results.json" and file.suffix != ".png"
        return send_file(file, as_attachment=attachment, download_name=name)

    default_planner = (
        Preference(api_url=planner[0], model=planner[1]) if planner else None
    )
    if offline:
        planner = None
    chat_planner = ChatPlanner(
        root / ("planner-offline.json" if offline else "planner.json"),
        planner_env,
        default_planner,
        offline=offline,
    )
    register_model_settings(api, chat_planner)
    register_conversations(
        api,
        root / "conversations",
        catalog,
        catalog_view,
        enqueue,
        status_for,
        result_for,
        cancel_run=cancel_run,
        model=chat_planner,
        registry=registry,
    )
    return api
