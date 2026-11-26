"""Command-line entry points for local workflows and DeepSeek requests."""

import argparse
import json
import re
from pathlib import Path

from filelock import Timeout

from .engine import Run, digest
from .fixtures import make_bdf
from .model import PROVIDERS, Chat, run_agent
from .science import EEGError
from .workflow import (
    erp_reference,
    execute_recipe,
    reference,
    restore_artifacts,
    verify_completion,
)


def make_config(source, **options):
    source = Path(source).resolve()
    if not source.is_file() or source.suffix.lower() not in {".bdf", ".edf"}:
        raise EEGError("missing_source", "Choose an existing BDF or EDF recording")
    return {"source": str(source), "sha256": digest(source), **options}


def execute(run, env_file=None, chat=None):
    with run.lock:
        if run.get("status") == "interrupted" or (
            run.get("status") == "running" and run.events()
        ):
            run.event("resume", previous_status=run.get("status"))
            if run.config.get("strategy") in {"react", "plan"} or not run.config.get(
                "recover", True
            ):
                return run.finish(
                    "failed",
                    {
                        "code": "checkpoint_disabled",
                        "message": "Checkpoint recovery is disabled",
                    },
                )
        run.set("status", "running")
        try:
            run.source()
            clarification = run.config.get("constraints", {}).get("clarification")
            if clarification:
                return run.finish(
                    "clarification",
                    {"code": "needs_clarification", "message": clarification},
                )
            if run.config["strategy"] == "reference":
                return execute_recipe(run, run.config["recipe"])
            if run.get("outcome", {}).get("status") == "success":
                targets = run.get("outcome")["artifacts"]
                if run.config["strategy"] == "verified" and run.config.get(
                    "recover", True
                ):
                    targets = restore_artifacts(run, targets)
                verify_completion(run, targets)
                return run.finish("success", targets=targets)
            return run_agent(run, chat or Chat(run.config["model_options"], env_file))
        except InterruptedError:
            return run.finish(
                "interrupted",
                {
                    "code": "interrupted",
                    "message": "Execution stopped at an injected checkpoint",
                },
            )
        except EEGError as exc:
            return run.finish("failed", exc.info)
        except KeyboardInterrupt:
            return run.finish(
                "interrupted",
                {"code": "interrupted", "message": "Execution interrupted"},
            )


def constraints_for(text):
    lowered = text.lower()
    outputs = []
    if re.search(
        r"band.?power|(?:absolute|relative) power|频段.*功率|绝对功率|相对功率|α.*功率|alpha.*power",
        lowered,
    ):
        outputs.append("bandpower")
    for terms, kind in [
        (("柱状图", "bar chart"), "bar"),
        (("波形", "waveform"), "waveform"),
        (("时频图", "spectrogram"), "time_frequency"),
        (("地形图", "topomap"), "topography"),
        (("频谱图", "spectrum plot"), "spectrum"),
        (("功率谱", "power spectrum", "psd"), "welch"),
        (
            ("检查记录", "inspect recording", "列出通道", "list channels", "采样率"),
            "inspection",
        ),
    ]:
        if any(term in lowered for term in terms):
            outputs.append(kind)
    forbidden, required, parameters = [], [], {}
    clarification = None
    if re.search(r"\berp\b|事件相关电位|\b(?:n400|ern|mmn|p300)\b", lowered):
        clarification = (
            "Use erp or --constraints to specify exact event labels, an epoch window "
            "and the ordered contrast. The ERP tools return descriptive results."
        )
    if re.search(
        r"仅用|只用|仅分析|只分析|\bonly\s+(?:use\s+|analy[sz]e\s+)?", lowered
    ):
        channels = re.search(
            r"(?:仅用|只用|仅分析|只分析|\bonly\s+(?:use\s+|analy[sz]e\s+)?)[ \t]*"
            r"((?:[a-zA-Z]{1,4}(?:\d{1,2}|[zZ])\b[ \t]*(?:[,，、/+]|和|\band\b)?[ \t]*)+)",
            text,
            flags=re.IGNORECASE,
        )
        if channels:
            required.append("select")
            parameters["select"] = {
                "channels": re.findall(r"[A-Za-z]{1,4}(?:\d{1,2}|[zZ])\b", channels[1])
            }
    if re.search(
        r"不(?:要|做|使用|进行)?陷波|保留原频谱|不滤波|without (?:a )?notch|no notch|preserve the original spectrum",
        lowered,
    ):
        forbidden.append("notch")
        if re.search(r"保留原频谱|不滤波|preserve the original spectrum", lowered):
            forbidden.append("bandpass")
    elif re.search(r"(?:去除|抑制|remove|suppress|notch).{0,14}?(50|60)\s*hz", lowered):
        required.append("notch")
        parameters["notch"] = {
            "hz": float(
                re.search(
                    r"(?:去除|抑制|remove|suppress|notch).{0,14}?(50|60)\s*hz", lowered
                )[1]
            )
        }
    bands = list(
        re.finditer(r"(\d+(?:\.\d+)?)\s*[-–—~至到]\s*(\d+(?:\.\d+)?)\s*hz", lowered)
    )
    if "bandpower" in outputs or any(kind in outputs for kind in ("bar", "topography")):
        power = {}
        relative = "相对功率" in lowered or re.search(r"\brelative\b", lowered)
        if relative:
            if len(bands) == 2 and (
                re.search(
                    r"分母|参考频段|denominator|reference (?:band|range)",
                    lowered[bands[0].end() : bands[1].start()],
                )
                or re.match(r"\s*(?:为|作|作为)分母", lowered[bands[1].end() :])
            ):
                power = {
                    "low": float(bands[0][1]),
                    "high": float(bands[0][2]),
                    "relative": [float(bands[1][1]), float(bands[1][2])],
                }
            else:
                clarification = clarification or (
                    "Specify the target band and the denominator band for relative power, "
                    "or provide --constraints."
                )
        elif len(bands) == 1:
            power.update(low=float(bands[0][1]), high=float(bands[0][2]))
        if "绝对" in lowered or "absolute" in lowered:
            if relative:
                clarification = (
                    "Use --constraints to specify absolute and relative outputs."
                )
            else:
                power["relative"] = None
        if power:
            parameters["bandpower"] = power
    constraints = {
        "outputs": outputs,
        "forbidden": forbidden,
        "required_processing": required,
        "parameters": parameters,
    }
    if not outputs:
        clarification = clarification or (
            "Specify a supported output, such as a power table, spectrum, waveform, "
            "or recording inspection, or provide --constraints."
        )
    if clarification:
        constraints["clarification"] = clarification
    return constraints


def model_args(parser):
    parser.add_argument("--provider", choices=PROVIDERS, default="deepseek")
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--key-var")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument(
        "--knowledge", choices=("off", "references", "graph"), default="off"
    )
    parser.add_argument(
        "--max-turns", type=int, choices=range(1, 31), default=22, metavar="1–30"
    )


def parser():
    root = argparse.ArgumentParser(prog="eeg-agent")
    sub = root.add_subparsers(dest="command", required=True)
    synth = sub.add_parser("synth", help="Write a deterministic BDF+ fixture")
    synth.add_argument("destination", type=Path)
    synth.add_argument("--sfreq", choices=(80, 128, 256, 512), type=int, default=256)
    analyze = sub.add_parser(
        "analyze", help="Execute the deterministic EEG reference workflow"
    )
    analyze.add_argument("source", type=Path)
    analyze.add_argument("--run-dir", type=Path, required=True)
    notch = analyze.add_mutually_exclusive_group()
    notch.add_argument("--notch", type=float, default=50)
    notch.add_argument("--no-notch", action="store_true")
    analyze.add_argument("--band", type=float, nargs=2, default=(8.0, 13.0))
    analyze.add_argument("--channels", nargs="+")
    analyze.add_argument("--window", type=float, default=2.0)
    analyze.add_argument("--montage")
    analyze.add_argument(
        "--interrupt",
        choices=("before", "after_publish", "after_commit"),
        help="Inject one interruption into plotting for recovery testing",
    )
    erp = sub.add_parser("erp", help="Compute a descriptive event-related potential")
    erp.add_argument("source", type=Path)
    erp.add_argument("--run-dir", type=Path, required=True)
    erp.add_argument("--condition", action="append", required=True, dest="conditions")
    erp.add_argument(
        "--window", type=float, nargs=2, required=True, metavar=("START", "STOP")
    )
    erp.add_argument("--baseline", type=float, nargs=2, metavar=("START", "STOP"))
    erp.add_argument("--channel")
    ask = sub.add_parser(
        "ask", help="Plan and execute EEG analysis from natural language"
    )
    ask.add_argument("source", type=Path)
    ask.add_argument("instruction")
    ask.add_argument("--run-dir", type=Path, required=True)
    ask.add_argument(
        "--strategy", choices=("react", "plan", "verified"), default="verified"
    )
    ask.add_argument(
        "--constraints",
        type=Path,
        help="JSON file with an explicit scientific task contract",
    )
    model_args(ask)
    resume = sub.add_parser("resume", help="Recover or verify a persisted execution")
    resume.add_argument("run_dir", type=Path)
    resume.add_argument("--env-file", type=Path)
    status = sub.add_parser("status", help="Read execution state and artifact index")
    status.add_argument("run_dir", type=Path)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "synth":
            if args.destination.exists():
                raise EEGError("existing_file", "Choose a new fixture path")
            fixture = make_bdf(args.destination, args.sfreq)
            print(json.dumps({"status": "success", "fixture": str(fixture)}))
            return 0
        if args.command in {"status", "resume"}:
            run = Run(args.run_dir)
            if args.command == "status":
                print(
                    json.dumps(
                        {
                            "status": run.get("status"),
                            "outcome": run.get("outcome"),
                            "artifacts": run.artifacts(),
                        }
                    )
                )
                return 0
        elif args.command == "analyze":
            recipe = reference(
                None if args.no_notch else args.notch,
                *args.band,
                args.channels,
                args.window,
                args.montage,
            )
            options = {
                "strategy": "reference",
                "recipe": recipe,
                "constraints": {"outputs": ["bandpower", "bar"]},
            }
            if args.interrupt:
                options["fault"] = {
                    "tool": "plot",
                    "point": args.interrupt,
                    "effect": "exit",
                }
            run = Run(args.run_dir, make_config(args.source, **options))
        elif args.command == "erp":
            if not 1 <= len(args.conditions) <= 2:
                raise EEGError(
                    "invalid_conditions", "Specify one or two --condition labels"
                )
            recipe = erp_reference(
                args.conditions, *args.window, args.baseline, args.channel
            )
            run = Run(
                args.run_dir,
                make_config(
                    args.source,
                    strategy="reference",
                    recipe=recipe,
                    constraints={"outputs": ["epochs", "erp", "erp_waveform"]},
                ),
            )
        else:
            constraints = (
                json.loads(args.constraints.read_text(encoding="utf-8-sig"))
                if args.constraints
                else constraints_for(args.instruction)
            )
            if not isinstance(constraints, dict):
                raise EEGError(
                    "invalid_constraints", "Task constraints must be a JSON object"
                )
            options = {
                key: getattr(args, key)
                for key in ("provider", "model", "base_url", "key_var")
            }
            run = Run(
                args.run_dir,
                make_config(
                    args.source,
                    strategy=args.strategy,
                    instruction=args.instruction,
                    constraints=constraints,
                    model_options=options,
                    knowledge=args.knowledge,
                    max_turns=args.max_turns,
                ),
            )
        result = execute(run, getattr(args, "env_file", None))
        print(json.dumps({**result, "report": str(run.directory / "report.md")}))
        return {"success": 0, "interrupted": 3, "clarification": 4}.get(
            result["status"], 2
        )
    except (EEGError, Timeout, ValueError, OSError) as exc:
        result = (
            exc.info
            if isinstance(exc, EEGError)
            else {"code": "execution_error", "message": str(exc)}
        )
        print(json.dumps({"status": "failed", "error": result}))
        return 2
