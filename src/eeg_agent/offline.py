"""Start the local Agent4EEG workbench with portable Qwen GGUF weights."""

import argparse
import json
import subprocess
from pathlib import Path
from time import monotonic, sleep
from urllib.request import ProxyHandler, build_opener

from .clinical.ingest import DEFAULT_DATASET
from .model import NoRedirect
from .web import main as web_main

MODEL_NAMES = {
    "0.8": "Qwen3.5-0.8B",
    "2": "Qwen3.5-2B",
    "4": "Qwen3.5-4B",
    "8": "Qwen3-8B",
    "9": "Qwen3.5-9B",
}


def model_weights(bundle, size):
    return bundle / "models" / f"{MODEL_NAMES[size]}-Q4_K_M.gguf"


def preferred_size(bundle):
    try:
        size = (bundle / "preferred-model.txt").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return "2"
    return size if size in MODEL_NAMES and model_weights(bundle, size).is_file() else "2"


def local_json(port, path):
    try:
        with build_opener(ProxyHandler({}), NoRedirect).open(
            f"http://127.0.0.1:{port}{path}", timeout=0.75
        ) as reply:
            return json.load(reply)
    except (OSError, ValueError):
        return {}


def matches_model(port, model_id):
    response = local_json(port, "/v1/models")
    rows = response.get("data") if isinstance(response, dict) else None
    return isinstance(rows, list) and any(
        isinstance(row, dict) and row.get("id") == model_id for row in rows
    )


def stop(process):
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=4)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def start_model(executable, weights, args, mode, model_id):
    if not executable.is_file() or not weights.is_file():
        return None
    flags = [
        str(executable), "--model", str(weights), "--offline", "--no-mmproj",
        "--host", "127.0.0.1", "--port", str(args.model_port),
        "--alias", model_id, "--ctx-size", "2048", "--parallel", "1",
        "--reasoning", "off", "--no-ui", "--cors-origins", "localhost",
        "--n-gpu-layers", "auto" if mode == "gpu" else "0",
    ]
    if mode == "gpu" and args.device:
        flags.extend(("--device", args.device))
    if mode == "gpu" and model_id in {"qwen3-8b", "qwen3.5-9b"}:
        flags.extend(("--fit-target", "512", "--batch-size", "256", "--ubatch-size", "128"))
    if mode == "cpu":
        flags.extend(("--threads", str(args.threads)))
    logfile = args.bundle / f"launcher-{args.model_port}-{mode}.log"
    with logfile.open("w", encoding="utf-8") as log:
        try:
            process = subprocess.Popen(
                flags, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as error:
            print(f"{mode.upper()} runtime could not start: {error}")
            return None
    deadline = monotonic() + 40
    try:
        while process.poll() is None and monotonic() < deadline:
            if matches_model(args.model_port, model_id):
                runtime = "Vulkan" if mode == "gpu" else "CPU"
                print(f"Qwen ready ({runtime}). Log: {logfile}", flush=True)
                return process
            sleep(0.25)
    except BaseException:
        stop(process)
        raise
    stop(process)
    print(f"{mode.upper()} runtime did not become ready. Log: {logfile}", flush=True)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("runs/offline-models"))
    parser.add_argument("--size", choices=MODEL_NAMES, help="Override the model selected on this computer")
    parser.add_argument("--cpu", action="store_true", help="Use the CPU fallback immediately")
    parser.add_argument("--threads", type=int, default=4, help="CPU inference threads")
    parser.add_argument("--device", help="GPU device from llama-server --list-devices")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model-port", type=int, default=8781)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/web"))
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args()
    args.bundle = args.bundle.resolve()
    size = args.size or ("2" if args.cpu else preferred_size(args.bundle))
    model_name = MODEL_NAMES[size]
    model_id = model_name.lower()
    weights = model_weights(args.bundle, size)
    gpu = args.bundle / "runtime" / "llama-server.exe"
    cpu = args.bundle / "runtime-cpu" / "llama-server.exe"
    process = None
    try:
        if matches_model(args.model_port, model_id):
            if args.cpu:
                parser.error("A matching model is already running. Use a free --model-port to force CPU inference.")
            print(f"Using {model_id} already listening on loopback.", flush=True)
        else:
            if not args.cpu:
                process = start_model(gpu, weights, args, "gpu", model_id)
            if process is None:
                if args.size is None and size != "2" and model_weights(args.bundle, "2").is_file():
                    print("Using Qwen3.5-2B for CPU fallback.", flush=True)
                    model_id = MODEL_NAMES["2"].lower()
                    weights = model_weights(args.bundle, "2")
                process = start_model(cpu if cpu.is_file() else gpu, weights, args, "cpu", model_id)
            if process is None:
                print("Qwen is unavailable. The workbench will use local rules and structured findings.", flush=True)
        print(f"Open the local workbench at http://127.0.0.1:{args.port}/", flush=True)
        web_main([
            "--offline", "--port", str(args.port), "--run-dir", str(args.run_dir),
            "--dataset", str(args.dataset),
            "--planner-url", f"http://127.0.0.1:{args.model_port}/v1",
            "--planner-model", model_id,
        ])
    finally:
        stop(process)


if __name__ == "__main__":
    main()
