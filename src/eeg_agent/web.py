"""Loopback-only web workbench for the existing EEG workflows."""

import argparse
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Condition, Lock
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np
from flask import Flask, abort, jsonify, redirect, request, send_file
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .cli import constraints_for, execute, make_config
from .engine import Run
from .fixtures import make_bdf
from .model import PROVIDERS, Chat
from .science import EEGError, read_power
from .workflow import erp_reference, reference

ASSETS = Path(__file__).with_name("web_assets")
MAX_UPLOAD = 512 * 1024 * 1024
MODEL_ORIGINS = sorted(
    {f"https://{urlsplit(url).netloc}" for url, _, _ in PROVIDERS.values()}
)
ORIGIN_PATTERN = re.compile(
    r"(?:https://(?:[a-z\d.-]+|\[[a-f\d:]+\])|http://(?:127\.0\.0\.1|localhost))(?::[0-9]{1,5})?",
    re.IGNORECASE | re.ASCII,
)
ASSET_MIME = {
    "app.css": "text/css",
    "app.js": "text/javascript",
    "chart.js": "text/javascript",
    "demo-agent.js": "text/javascript",
    "provider.js": "text/javascript",
    "provider-worker.js": "text/javascript",
    "clinical.js": "text/javascript",
    "clinical.css": "text/css",
    "clinical-chat.js": "text/javascript",
    "analysis-settings.js": "text/javascript",
    "clinical-chat.css": "text/css",
    "cuhksz-mark.svg": "image/svg+xml",
    "cuhksz-crest.png": "image/png",
    "cuhksz-medicine.png": "image/png",
}
EXPORT_MIME = {".png": "image/png", ".csv": "text/csv"}


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    mode: Literal["spectrum", "erp", "agent"] = "spectrum"
    demo: bool = False
    band: tuple[float, float] = (8, 13)
    notch: float | None = 50
    channels: list[str] = Field(default_factory=list, max_length=256)
    conditions: list[str] = Field(default_factory=list, max_length=2)
    window: tuple[float, float] = (-0.2, 0.5)
    baseline: tuple[float, float] | None = (-0.2, 0)
    channel: str | None = None
    provider: Literal["custom", "deepseek", "qianfan", "qianfan-token-plan"] = (
        "deepseek"
    )
    model: str | None = Field(default=None, max_length=200)
    instruction: str = Field(default="", max_length=4000)

    def configuration(self):
        if self.mode == "agent":
            instruction = self.instruction.strip()
            if not instruction:
                raise EEGError(
                    "missing_instruction", "请输入希望 Agent 完成的分析任务。"
                )
            model = (self.model or "").strip()
            if self.provider == "custom" and not model:
                raise EEGError("missing_model", "自定义连接需要填写模型 ID。")
            return {
                "strategy": "verified",
                "instruction": instruction,
                "constraints": constraints_for(instruction),
                "model_options": {"provider": self.provider, "model": model or None},
            }
        if self.mode == "spectrum":
            recipe = reference(self.notch, *self.band, self.channels or None)
            outputs = ["bandpower", "bar"]
        else:
            conditions = self.conditions or (["synthetic marker"] if self.demo else [])
            if not conditions:
                raise EEGError("missing_conditions", "请输入记录中完整的事件注释标签。")
            recipe = erp_reference(
                conditions, *self.window, self.baseline, self.channel
            )
            outputs = ["epochs", "erp", "erp_waveform"]
        return {
            "strategy": "reference",
            "recipe": recipe,
            "constraints": {"outputs": outputs},
        }


class BrowserReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    completion: dict | None = None
    error: (
        Literal[
            "connection",
            "invalid_response",
            "missing_key",
            "missing_connection",
            "http_error",
        ]
        | None
    ) = None
    status: int | None = Field(default=None, ge=400, le=599)


class BrowserTransport:
    """Let the browser execute completions while the local executor owns the tool loop."""

    def __init__(self):
        self.condition = Condition()
        self.pending = None
        self.reply = None

    def __call__(self, payload):
        with self.condition:
            self.pending = {"id": uuid4().hex, "payload": payload}
            self.reply = None
            if not self.condition.wait_for(lambda: self.reply is not None, timeout=75):
                self.pending = None
                raise EEGError(
                    "browser_timeout", "网页未返回模型响应，请保持标签页打开后重试。"
                )
            reply = self.reply
            self.pending = None
        if reply.completion is not None:
            return reply.completion
        errors = {
            "connection": "浏览器无法直连模型服务，请检查网络和服务商的 CORS 支持。",
            "invalid_response": "模型服务返回了无法识别的响应。",
            "missing_key": "当前标签页未配置此模型服务商的 API Key。",
            "missing_connection": "当前标签页未配置模型服务地址。",
            "http_error": f"模型服务返回 HTTP {reply.status or '错误'}，请检查服务配置。",
        }
        raise EEGError("browser_model_error", errors[reply.error])

    def submit(self, call_id, reply):
        with self.condition:
            if (
                self.pending is None
                or self.pending["id"] != call_id
                or self.reply is not None
            ):
                return False
            self.reply = reply
            self.pending = None
            self.condition.notify_all()
            return True


def run_summary(run):
    records = run.artifacts()
    source = next(
        (r["metadata"] for r in records.values() if r["tool"] == "import_recording"),
        {},
    )
    outcome = run.get("outcome", {})
    return {
        "id": run.directory.name,
        "recording": run.config["recording_name"],
        "mode": run.config["web_mode"],
        "provider": run.config.get("model_options", {}).get("provider"),
        "demo": run.config.get("web_demo", False),
        "state": run.get("status"),
        "error": outcome.get("error"),
        "recording_info": {
            key: source.get(key) for key in ("sfreq", "channels", "duration")
        },
        "events": [
            {
                key: event[key]
                for key in ("event", "tool", "elapsed_ms", "error")
                if key in event
            }
            for event in run.events()
            if event["event"]
            in {"attempt", "commit", "reuse", "error", "fault", "resume", "model_request"}
        ],
    }


def visualization(run):
    records = list(run.artifacts().values())
    result = {"power": [], "line": None, "files": []}
    for record in records:
        folder = run.path(record)
        for filename in record["files"]:
            if Path(filename).suffix in EXPORT_MIME:
                result["files"].append({"name": filename, "artifact": record["id"]})
        if record["kind"] == "bandpower":
            result["power"] = [
                {
                    "channel": row["channel"],
                    "power": float(row["power"]),
                    "unit": row["unit"],
                    "band": [float(row["low_hz"]), float(row["high_hz"])],
                }
                for row in read_power(folder)
            ]
        if record["kind"] == "welch":
            with np.load(folder / "psd.npz") as data:
                freq = data["freq"]
                grid = np.flatnonzero(freq <= 100)
                grid = grid[:: max(1, math.ceil(len(grid) / 1024))]
                density = data["density"][:6, grid] * 1e12
                result["line"] = {
                    "kind": "spectrum",
                    "x": freq[grid].tolist(),
                    "series": (10 * np.log10(np.maximum(density, 1e-20))).tolist(),
                    "labels": data["channels"][:6].tolist(),
                    "channel_count": len(data["channels"]),
                }
        if record["kind"] == "erp":
            with np.load(folder / "erp.npz") as data:
                times = data["times"]
                values = data["amplitude"][:, 0, :]
                stride = max(1, math.ceil(len(times) / 1024))
                labels = list(record["metadata"]["conditions"])
                if len(labels) == 2:
                    labels.append(f"{labels[0]} − {labels[1]}")
                result["line"] = {
                    "kind": "erp",
                    "x": (1000 * times[::stride]).tolist(),
                    "series": (1e6 * values[:, ::stride]).tolist(),
                    "labels": labels,
                    "channel": str(data["channels"][0]),
                    "trial_counts": record["metadata"]["trial_counts"],
                }
    return result


def create_app(run_root, dataset_root=None, planner=None, *, planner_env=None, extra_workspaces=(), offline=False):
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD
    app.json.ensure_ascii = False
    workspace = Path(run_root).resolve()
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="eeg-web")
    transports = {}
    active_runs = set()
    active_lock = Lock()
    if dataset_root is not None:
        from .clinical.api import create_blueprint

        app.register_blueprint(
            create_blueprint(dataset_root, workspace / "clinical", planner, planner_env=planner_env, extra_workspaces=extra_workspaces, offline=offline)
        )

    @app.before_request
    def local_origin():
        if request.host.split(":", 1)[0] not in {"localhost", "127.0.0.1"}:
            abort(403)
        origin = request.headers.get("Origin")
        if request.method == "POST" and origin != f"http://{request.host}":
            abort(403)

    @app.after_request
    def response_headers(response):
        origins = MODEL_ORIGINS
        if offline or (dataset_root is not None and (request.endpoint in {"index", "workbench"} or request.blueprint == "clinical")):
            origins = []
        custom_origin = request.args.get("model-origin", "")
        if (
            not offline
            and request.endpoint == "asset"
            and request.view_args.get("filename") == "provider-worker.js"
            and ORIGIN_PATTERN.fullmatch(custom_origin)
        ):
            origins = [custom_origin]
        response.headers["Content-Security-Policy"] = (
            f"default-src 'self'; connect-src 'self' {' '.join(origins)}; img-src 'self'; "
            "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        )
        response.headers["Cache-Control"] = "no-store"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.errorhandler(413)
    def oversized(_error):
        return jsonify(error="单次导入大小上限为 512 MiB（含表单开销）。"), 413

    def existing_run(run_id):
        folder = workspace / str(run_id)
        if not (folder / "run.sqlite3").is_file():
            abort(404)
        return Run(folder)

    def perform(run):
        run_id = run.directory.name
        try:
            chat = None
            if run.config["web_mode"] == "agent":
                chat = Chat(run.config["model_options"], transport=transports[run_id])
            execute(run, chat=chat)
        except Exception:
            app.logger.exception("Web analysis failed")
            with run.lock:
                run.finish(
                    "failed",
                    {
                        "code": "local_error",
                        "message": "本地分析失败，请检查终端日志。",
                    },
                )
        finally:
            with active_lock:
                transports.pop(run_id, None)
                active_runs.discard(run_id)

    def enqueue(run, *, resuming=False):
        run_id = run.directory.name
        with active_lock:
            if run_id in active_runs or (
                resuming and run.get("status") not in {"pending", "running", "interrupted"}
            ):
                return False
            if run.config["web_mode"] == "agent":
                transports[run_id] = BrowserTransport()
            active_runs.add(run_id)
            worker.submit(perform, run)
        return True

    @app.get("/")
    def index():
        if dataset_root is not None:
            return send_file(ASSETS / "clinical-chat.html", mimetype="text/html")
        return send_file(ASSETS / "index.html", mimetype="text/html")

    @app.get("/workbench")
    def workbench():
        if dataset_root is None:
            abort(404)
        return redirect("/?settings=analysis")

    @app.get("/classic")
    def classic():
        return send_file(ASSETS / "index.html", mimetype="text/html")

    @app.get("/assets/<filename>")
    def asset(filename):
        if filename not in ASSET_MIME or not (ASSETS / filename).is_file():
            abort(404)
        return send_file(ASSETS / filename, mimetype=ASSET_MIME[filename])

    @app.get("/api/providers")
    def model_providers():
        if offline:
            return jsonify({})
        return jsonify(
            {
                name: {"url": f"{url}/chat/completions", "model": model}
                for name, (url, model, _) in PROVIDERS.items()
            }
        )

    @app.post("/api/runs")
    def start():
        if set(request.form) != {"options"} or set(request.files) - {"recording"}:
            return jsonify(error="请求仅接受分析参数和脑电文件。"), 400
        try:
            options = Options.model_validate_json(request.form["options"])
            if offline and options.mode == "agent":
                return jsonify(error="离线模型请从对话工作台调用。"), 403
            config = options.configuration()
        except ValidationError:
            return jsonify(error="分析参数格式有误，请检查表单。"), 400
        except EEGError as exc:
            return jsonify(error=exc.info["message"]), 400

        upload = request.files.get("recording")
        name = Path((upload.filename or "").replace("\\", "/")).name if upload else ""
        suffix = Path(name).suffix.lower()
        if not options.demo and suffix not in {".bdf", ".edf"}:
            return jsonify(error="请选择 BDF 或 EDF 文件。"), 400
        if options.demo and upload:
            return jsonify(error="每次运行可选择示例或一个本地文件。"), 400

        directory = workspace / str(uuid4())
        directory.mkdir(parents=True)
        if options.demo:
            name = "alpha256.bdf"
            source = make_bdf(directory / name)
        else:
            source = directory / f"recording{suffix}"
            upload.save(source)
        run = Run(
            directory,
            make_config(
                source,
                recording_name=name,
                web_mode=options.mode,
                web_demo=options.demo,
                **config,
            ),
        )
        enqueue(run)
        return jsonify(id=directory.name), 202

    @app.get("/api/runs/<uuid:run_id>")
    def status(run_id):
        run = existing_run(run_id)
        with active_lock:
            summary = run_summary(run)
            active = str(run_id) in active_runs
            transport = transports.get(str(run_id))
            if active and summary["state"] not in {"pending", "running"}:
                summary["state"] = "running"
            elif not active and summary["state"] in {"pending", "running"}:
                summary["state"] = "interrupted"
                summary["error"] = {"message": "本地服务曾中断，可从检查点继续分析。"}
        if transport and summary["state"] == "running":
            summary["request"] = transport.pending
        return jsonify(summary)

    @app.post("/api/runs/<uuid:run_id>/resume")
    def resume(run_id):
        run = existing_run(run_id)
        if offline and run.config["web_mode"] == "agent":
            return jsonify(error="离线模型请从对话工作台调用。"), 403
        if not enqueue(run, resuming=True):
            return jsonify(error="此次分析正在运行或已结束。"), 409
        return jsonify(id=str(run_id)), 202

    @app.post("/api/runs/<uuid:run_id>/model/<call_id>")
    def model_reply(run_id, call_id):
        transport = transports.get(str(run_id))
        if not transport:
            abort(404)
        request.max_content_length = 512 * 1024
        try:
            reply = BrowserReply.model_validate(request.get_json())
        except ValidationError:
            return jsonify(error="模型响应格式有误。"), 400
        if (reply.completion is None) == (reply.error is None):
            return jsonify(error="模型回执必须包含响应或错误。"), 400
        if not transport.submit(call_id, reply):
            abort(409)
        return "", 204

    @app.get("/api/runs/<uuid:run_id>/visualization")
    def charts(run_id):
        run = existing_run(run_id)
        if run.get("status") != "success":
            abort(409)
        return jsonify(visualization(run))

    @app.get("/api/runs/<uuid:run_id>/report")
    def report(run_id):
        path = existing_run(run_id).directory / "report.md"
        if not path.is_file():
            abort(404)
        return send_file(
            path,
            mimetype="text/markdown",
            as_attachment=True,
            download_name="report.md",
        )

    @app.get("/api/runs/<uuid:run_id>/files/<artifact_id>/<filename>")
    def export(run_id, artifact_id, filename):
        run = existing_run(run_id)
        record = run.artifacts().get(artifact_id)
        mimetype = EXPORT_MIME.get(Path(filename).suffix)
        if not record or filename not in record["files"] or not mimetype:
            abort(404)
        path = run.path(record) / filename
        if not path.is_file():
            abort(404)
        return send_file(
            path, mimetype=mimetype, as_attachment=True, download_name=filename
        )

    return app


def main(argv=None):
    from .clinical.ingest import DEFAULT_DATASET
    from .clinical.model_planner import ENV_PATH

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/web"))
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--planner-url", help="Optional loopback OpenAI-compatible API base")
    parser.add_argument("--planner-model", help="Model ID for optional local planning")
    parser.add_argument("--planner-env", type=Path, default=ENV_PATH, help="Local .env containing baidu_api_key")
    parser.add_argument("--offline", action="store_true", help="Only allow a loopback model endpoint")
    args = parser.parse_args(argv)
    if any(not (ASSETS / filename).is_file() for filename in ASSET_MIME):
        parser.error(
            "Run npm run build from the project root before starting the workbench"
        )
    if bool(args.planner_url) != bool(args.planner_model):
        parser.error("--planner-url and --planner-model must be provided together")
    planner = (args.planner_url, args.planner_model) if args.planner_url else None
    create_app(
        args.run_dir, args.dataset, planner, planner_env=args.planner_env, offline=args.offline,
        extra_workspaces=(("eeg-public", "F 盘公开 EEG", Path("F:/EEG/Public Data")),),
    ).run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
