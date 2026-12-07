"""Offline acceptance tasks using recorded EEG and a controlled date fixture."""

import argparse
import csv
import json
import shutil
from collections import defaultdict
from datetime import date, datetime, timedelta
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from zipfile import BadZipFile, ZipFile

import numpy as np
import pyedflib
from scipy.io import loadmat, whosmat

from eeg_agent.clinical.contracts import ERPConfig, PipelineConfig, ProtocolConfig, PSDConfig, StatsConfig
from eeg_agent.clinical.demo import demo_catalog
from eeg_agent.clinical.ingest import ingest_recording, scan_catalog
from eeg_agent.clinical.pipeline import execute_pipeline
from eeg_agent.clinical.qc import preprocess
from eeg_agent.web import create_app

from .dialogue import API, ORIGIN, Dialogue, configured_model_available

PARDO = "PardoGarcia2026_nemarnm000309_v1.0.0"
HS = "HS_Stroke_figshare30747806"
WANG = "Wang2026_figshare30509165"
CHANNELS = ("C3", "C4", "F3", "F4", "O1", "O2")
CLIP_SECONDS = 120


class Gap(Exception):
    """The current app lacks a capability verified as absent by a case."""


class RoutingMismatch(AssertionError):
    """The local route differs from the registered task expectation."""


def read_tsv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def save_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def write_tsv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def write_index(root, rows):
    save_json(root / "clinical_manifest.json", {"recordings": rows})
    write_tsv(
        root / "benchmark-acquisitions.tsv",
        ("path", "subject_id", "session_id", "acq_date", "date_source"),
        [
            {
                key: row[key]
                for key in (
                    "path",
                    "subject_id",
                    "session_id",
                    "acq_date",
                    "date_source",
                )
            }
            for row in rows
        ],
    )


def pardo_workspace(public, dest):
    dest.mkdir(parents=True, exist_ok=True)
    manifest = []
    for session, visit in (("ses-0pre", "pre"), ("ses-1post", "post")):
        original = public / PARDO / "sub-1" / session
        signal_path = next((original / "eeg").glob("*.edf"), None)
        if signal_path is None:
            raise FileNotFoundError(f"PardoGarcia {session} completed EDF is required")
        scan = read_tsv(next(original.glob("*scans.tsv")))[0]
        captured = datetime.fromisoformat(scan["acq_time"].replace("Z", "+00:00"))
        events = read_tsv(next((original / "eeg").glob("*events.tsv")))
        start = max(0, int(float(events[0]["onset"])) - 3)
        end = start + CLIP_SECONDS
        target_dir = dest / "P001" / captured.date().isoformat()
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"{visit}.edf"
        event_file = target_dir / f"{visit}_events.tsv"
        kept = [
            {
                "onset": round(float(event["onset"]) - start, 6),
                "duration": event["duration"],
                "trial_type": event["trial_type"],
            }
            for event in events
            if start <= float(event["onset"])
            and float(event["onset"]) + float(event["duration"]) <= end
        ]
        with pyedflib.EdfReader(str(signal_path)) as reader:
            labels = [label.upper() for label in reader.getSignalLabels()]
            indexes = [labels.index(channel) for channel in CHANNELS]
            headers = [reader.getSignalHeader(i) for i in indexes]
            frequencies = {reader.getSampleFrequency(i) for i in indexes}
            if end > reader.file_duration or len(frequencies) != 1:
                raise ValueError(
                    "Public source changed or selected channels have different sampling grids"
                )
            sfreq = int(frequencies.pop())
            samples = [
                reader.readSignal(i, start * sfreq, CLIP_SECONDS * sfreq, digital=True)
                for i in indexes
            ]
        temp = target.with_suffix(".tmp")
        try:
            with pyedflib.EdfWriter(
                str(temp), len(headers), file_type=pyedflib.FILETYPE_EDFPLUS
            ) as writer:
                writer.setSignalHeaders(headers)
                writer.setStartdatetime(
                    captured.replace(tzinfo=None) + timedelta(seconds=start)
                )
                writer.writeSamples(samples, digital=True)
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
        write_tsv(event_file, ("onset", "duration", "trial_type"), kept)
        manifest.append(
            {
                "path": target.relative_to(dest).as_posix(),
                "subject_id": "P001",
                "session_id": visit,
                "events_file": event_file.relative_to(dest).as_posix(),
                "condition": "imagery",
                "event_roles": {"stimulus_onset": ["pinch", "fist"]},
                "acq_date": captured.date().isoformat(),
                "date_source": "public BIDS scans.tsv",
                "source_file": signal_path.relative_to(public).as_posix(),
                "source_window_s": [start, end],
                "sample_rate_hz": sfreq,
                "events_in_clip": len(kept),
            }
        )
    write_index(dest, manifest)
    (dest / "README.md").write_text(
        "# 公开 EEG 波形评测\n\nPardoGarcia2026 nm000309 的两个公开访视片段。保留原始数字样本、导联校准和对应事件，公开时间来自 BIDS 元数据。仅作软件验证。\n",
        encoding="utf-8",
    )
    return manifest


def date_workspace(dest, seed):
    first_day = date(2026, 1, 1)
    dates = {
        ("D01", "pre"): 0,
        ("D01", "post"): 27,
        ("D02", "pre"): 0,
        ("D02", "post"): 28,
    }
    manifest = []
    for row in demo_catalog(seed):
        key = (row.subject_id, row.session_id)
        if key not in dates:
            continue
        acquired = (first_day + timedelta(days=dates[key])).isoformat()
        target = dest / row.subject_id / acquired / row.path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(row.path, target)
        manifest.append(
            {
                "path": target.relative_to(dest).as_posix(),
                "subject_id": row.subject_id,
                "session_id": row.session_id,
                "event_roles": row.event_roles,
                "condition": row.condition,
                "reference": row.reference,
                "acq_date": acquired,
                "date_source": "synthetic date boundary fixture",
            }
        )
    write_index(dest, manifest)
    (dest / "README.md").write_text(
        "# 日期边界评测\n\n波形和日期均为合成。D01、D02 同日基线，随访分别落在 28 天范围最后一天和范围外第一天。\n",
        encoding="utf-8",
    )
    return manifest


def qc_checks(eeg):
    from dataclasses import replace

    index = [eeg.channels.index(channel) for channel in ("C3", "F3")]
    wave = eeg.data_uv.copy()
    wave[index[1]].fill(0)
    line = np.sin(2 * np.pi * 50 * np.arange(wave.shape[1]) / eeg.sfreq)
    wave[index[0]] += 80 * line
    contaminated = replace(eeg, data_uv=wave)
    config = PipelineConfig().qc.model_copy(update={"line_noise_ratio": None})
    cleaned, audit = preprocess(contaminated, config)
    interior = slice(int(eeg.sfreq), -int(eeg.sfreq))
    before = abs(np.dot(wave[index[0], interior], line[interior]))
    after = abs(
        np.dot(cleaned.data_uv[cleaned.channels.index("C3"), interior], line[interior])
    )
    assert after / before < 0.2, "injected 50 Hz was not attenuated"
    assert any(
        row["channel"] == "F3" and row["action"] == "excluded"
        for row in audit["channel_actions"]
    ), audit
    assert eeg.data_uv[index[1]].std() > 0, "original samples were altered"
    return {
        "remaining_50hz_fraction": round(after / before, 4),
        "excluded_flat_channel": "F3",
    }


def assess_hs(public):
    sessions = defaultdict(set)
    archive = public / HS / "sourcedata_v6.zip"
    with ZipFile(archive) as source:
        members = [name for name in source.namelist() if name.endswith("_eeg.mat")]
        for member in members:
            subject, visit, *_ = member.split("/")
            sessions[subject].add(visit)
        first = {
            name: shape for name, shape, _ in whosmat(BytesIO(source.read(members[0])))
        }
    assert len(sessions) == 14 and sum(map(len, sessions.values())) == 278, dict(
        sessions
    )
    assert first["EEGdata"][-1] == first["EEGdatalabel"][0], first
    return {
        "subjects": len(sessions),
        "sessions": sum(map(len, sessions.values())),
        "example_shape": first["EEGdata"],
    }


def assess_wang(public):
    import h5py

    rows = {}
    for path in sorted((public / WANG / "extracted" / "sub-01").glob("*/*.mat")):
        with h5py.File(path) as source:
            eeg = source["EEG"]
            channels = int(np.asarray(eeg["nbchan"]).item())
            rate = int(np.asarray(eeg["srate"]).item())
            assert channels in eeg["data"].shape and rate == 250, path.name
            rows[path.parent.name] = {"channels": channels, "sampling_hz": rate}
    assert set(rows) == {"pre", "post", "follow"}, rows
    return rows


MAT_FEATURES = ["compute_psd", "compute_erp", "compute_timefreq_erd_ers"]


def run_mat_workbench(output, workspace, records, baseline):
    channels = ["C3", "C4"]
    config = PipelineConfig(
        protocol=ProtocolConfig(
            mode="event_locked", alignment="stimulus_onset",
            baseline_window=baseline, analysis_window=(0, 2),
        ),
        features=MAT_FEATURES, fallback=False,
        psd=PSDConfig(channels=channels), erp=ERPConfig(channels=channels),
    )
    client = create_app(output / "runtime", workspace, offline=True).test_client()
    ids = {record.id for record in records}
    catalog = client.get(API + "/catalog?source=real").get_json()
    assert ids == {row["id"] for row in catalog["records"]}
    assert all(row["format"] == "MAT" for row in catalog["records"])
    for record in records:
        response = client.get(API + f"/recordings/{record.id}?source=real")
        assert response.status_code == 200, response.get_json()
        metadata = response.get_json()
        assert metadata["signal_unit"] == "µV" and metadata["boundary_samples"], metadata
        assert set(channels) <= set(metadata["channels"]) and metadata["reference"], metadata
    response = client.post(API + "/runs", headers=ORIGIN, json={
        "source": "real", "record_ids": sorted(ids), "config": config.model_dump(mode="json"),
    })
    assert response.status_code == 202, response.get_json()
    path = API + "/runs/" + response.get_json()["id"]
    deadline = perf_counter() + 60
    while True:
        status = client.get(path).get_json()
        if status["state"] not in {"pending", "running"} or perf_counter() >= deadline:
            break
        sleep(0.1)
    assert status["state"] in {"complete", "needs_review"}, status.get("error", status["state"])
    with client.get(path + "/files/results.json") as response:
        assert response.status_code == 200
        result = response.get_json()
    assert {row["id"] for row in result["records"]} == ids
    report = {}
    for record in result["records"]:
        qc = record["qc"]
        snapshot = record["snapshot"]
        assert len(snapshot["record_sha256"]) == 64
        assert qc["source_blocks"] == len(snapshot["canonical"]["boundary_samples"]) + 1
        assert qc["raw_trials"] == qc["retained_trials"] + len(qc["trial_exclusions"]), qc
        assert qc["line_noise"]["notch_applied"] and qc["raw_channels"] == qc["retained_channels"]
        assert all(
            np.isfinite(value["value"]) and value["unit"]
            for feature in record["features"].values() for value in feature["rows"]
        ), record["skipped"]
        report[f"{record['subject_id']}/{record['session_id']}"] = {
            "source_sha256": snapshot["record_sha256"],
            "source_unit": snapshot["canonical"]["source_unit"],
            "channels": qc["retained_channels"],
            "candidate_trials": qc["raw_trials"],
            "retained_trials": qc["retained_trials"],
            "condition_counts": qc["condition_counts"],
            "results": {key: len(value["rows"]) for key, value in record["features"].items()},
            "skipped": record["skipped"],
        }
    for name in ("trace.json", "report.md", "report.docx"):
        with client.get(path + "/files/" + name) as response:
            assert response.status_code == 200 and response.get_data(), name
    preview = client.get(path + f"/waveform/{records[0].id}?channel=C3&start_s=8&span_s=5")
    assert preview.status_code == 200 and preview.get_json()["processed"]
    return {
        "state": result["state"], "visits": report, "execution_evidence": result["skill_evidence"],
        "run": str(workspace / "EEGAGENT" / "runs" / path.rsplit("/", 1)[-1]),
    }


def check_hs_ingestion(public, output):
    source = public / HS
    original, _ = scan_catalog(source)
    assert len(original) == 1169
    assert len({row.subject_id for row in original}) == 14
    assert len({(row.subject_id, row.session_id) for row in original}) == 278
    workspace = output / "hs-mat"
    workspace.mkdir(parents=True)
    selected = [
        row for row in original if row.subject_id in {"sub-01", "sub-02", "sub-03"}
        and row.session_id in {"ses-01", "ses-02"} and "_run-01_" in row.archive_member
    ]
    assert len(selected) == 6
    hashes = {}
    with ZipFile(selected[0].path) as archive, ZipFile(workspace / "sourcedata_v6.zip", "w") as subset:
        for row in selected:
            member = archive.read(row.archive_member)
            subset.writestr(row.archive_member, member)
            hashes[f"{row.subject_id}/{row.session_id}"] = sha256(member).hexdigest()
    with ZipFile(selected[0].path) as archive:
        reference = loadmat(BytesIO(archive.read(selected[0].archive_member)), variable_names=["EEGdata"])["EEGdata"]
    sample = ingest_recording(selected[0])
    np.testing.assert_allclose(sample.data_uv[:, [0, 4352]], reference[:, 0, :2] * 1e6)
    assert sample.sfreq == 256 and sample.sample_breaks[0] == 4352
    records, _ = scan_catalog(workspace)
    result = run_mat_workbench(output, workspace, records, (-2, -1))
    assert result["state"] == "needs_review", result["state"]
    for visit, details in result["visits"].items():
        assert details["source_sha256"] == hashes[visit]
        assert details["source_unit"] == "V" and details["channels"] == 11
        assert details["candidate_trials"] == 20
        expected = {"compute_psd"} if visit == "sub-01/ses-01" else (
            set() if visit == "sub-01/ses-02" else set(MAT_FEATURES)
        )
        assert set(details["results"]) == expected, details
        if not expected:
            assert details["retained_trials"] == 0
    return {"catalog_records": len(original), "validated_records": len(selected), **result}


def check_wang_ingestion(public, output):
    import h5py

    source = public / WANG / "extracted"
    original, _ = scan_catalog(source)
    selected = [
        row for row in original if row.subject_id == "sub-01" and row.path.name.endswith("_01_eeg.mat")
    ]
    assert {row.session_id for row in selected} == {"pre", "post", "follow"}
    workspace = output / "wang-mat"
    hashes = {}
    for row in selected:
        target = workspace / row.path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(row.path, target)
        hashes[row.session_id] = sha256(row.path.read_bytes()).hexdigest()
        with h5py.File(row.path) as raw:
            assert np.array_equal(ingest_recording(row).data_uv[:, 0], raw["EEG/data"][0])
    records, _ = scan_catalog(workspace)
    result = run_mat_workbench(output, workspace, records, (-1, 0))
    assert result["state"] == "complete", result["state"]
    for visit, details in result["visits"].items():
        assert details["source_sha256"] == hashes[visit.split("/")[-1]]
        assert details["source_unit"] == "µV" and details["channels"] == 43
        assert set(details["results"]) == set(MAT_FEATURES), details
        assert set(details["condition_counts"]) == {"affected-hand-mi", "sixth-finger-mi"}
    return {"catalog_records": len(original), "validated_records": len(selected), **result}


def evaluate(public, output, endpoint=None, model="qwen3-8b"):
    cases = []

    def check(code, name, run):
        start = perf_counter()
        attribution = None
        try:
            status, detail = "PASS", run()
        except RoutingMismatch as exc:
            status, detail = "FAIL", exc.args[0]
            attribution = "routing_error"
        except Gap as exc:
            status, detail = "GAP", str(exc)
            attribution = "capability_gap"
        except (FileNotFoundError, ImportError) as exc:
            status, detail = "SKIP", str(exc)
            attribution = "environment_unavailable"
        except (
            AssertionError,
            BadZipFile,
            KeyError,
            OSError,
            RuntimeError,
            StopIteration,
            TypeError,
            ValueError,
        ) as exc:
            status, detail = "FAIL", f"{type(exc).__name__}: {exc}"
        row = {
            "id": code,
            "name": name,
            "status": status,
            "detail": detail,
            "attribution": attribution or ("review_required" if status == "FAIL" else None),
            "seconds": round(perf_counter() - start, 3),
        }
        cases.append(row)
        print(f"{status} [{code}] {name} ({row['seconds']}s)", flush=True)
        return detail if status == "PASS" else None

    wave_root = output / "workspaces" / "public-eeg"
    date_root = output / "workspaces" / "date-boundaries"
    recorded = check(
        "import-clips",
        "公开 EDF 片段与事件落盘",
        lambda: pardo_workspace(public, wave_root),
    )
    fixtures = check(
        "date-fixture",
        "生成带已知边界的双患者测试工作区",
        lambda: date_workspace(date_root, output / "_fixtures"),
    )
    check(
        "hs-inventory", "核对 HS Stroke 患者、访视和试次轴", lambda: assess_hs(public)
    )
    check("wang-inventory", "核对 Wang 三阶段数据与采样率", lambda: assess_wang(public))
    if (public / HS / "sourcedata_v6.zip").is_file():
        check(
            "hs-adapter", "HS 分试次 MAT 完成导入、质控和指标计算", lambda: check_hs_ingestion(public, output)
        )
    if (public / WANG / "extracted").is_dir():
        check(
            "wang-adapter",
            "Wang MATLAB v7.3 完成三次访视的质控和指标计算",
            lambda: check_wang_ingestion(public, output),
        )

    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        planner = (endpoint, model) if endpoint else None
        app = create_app(root / "runs", wave_root, planner, offline=True)
        client = app.test_client()
        model_unavailable = bool(endpoint and not configured_model_available(client))
        if not endpoint:
            settings = client.get(API + "/planner").get_json()
            client.post(
                API + "/planner",
                headers=ORIGIN,
                json={
                    "enabled": False,
                    "api_url": settings["api_url"],
                    "model": settings["model"],
                },
            )
        if recorded:
            records, _ = scan_catalog(wave_root)
            evaluate_wave(client, public, output, records, recorded, check, model_unavailable=model_unavailable)
        if fixtures:
            evaluate_dates(client, output, date_root, fixtures, check)
    return cases


def evaluate_wave(client, public, output, records, recorded, check, *, model_unavailable=False):
    def catalog():
        rows = client.get(API + "/catalog?source=real").get_json()["records"]
        assert {(row["subject_id"], row["session_id"]) for row in rows} == {
            ("P001", "pre"),
            ("P001", "post"),
        }
        return {"patients": 1, "visits": len(rows)}

    check("patient-scope", "工作台识别同一患者的两次采集", catalog)
    first = next(row for row in records if row.session_id == "pre")

    def read_signal():
        eeg = ingest_recording(first)
        assert (
            eeg.sfreq == recorded[0]["sample_rate_hz"] and eeg.duration == CLIP_SECONDS
        )
        assert set(eeg.channels) == set(CHANNELS) and eeg.signal_unit == "µV"
        assert len(eeg.events) == recorded[0]["events_in_clip"]
        assert {event.label for event in eeg.events} == {"pinch", "fist"}
        start = round(recorded[0]["source_window_s"][0] * eeg.sfreq)
        with (
            pyedflib.EdfReader(str(public / recorded[0]["source_file"])) as source,
            pyedflib.EdfReader(str(first.path)) as snippet,
        ):
            original = source.readSignal(
                source.getSignalLabels().index("C3"), start, 1000, digital=True
            )
            copied = snippet.readSignal(
                snippet.getSignalLabels().index("C3"), 0, 1000, digital=True
            )
        assert np.array_equal(original, copied), "clip changed source digital samples"
        return {
            "channels": len(eeg.channels),
            "event_count": len(eeg.events),
            "seconds": eeg.duration,
        }

    check("signal-events", "校验单位、通道、时长及裁剪后事件", read_signal)
    check(
        "preprocess",
        "真实波形注入 50 Hz 和平坦坏道后核对质控",
        lambda: qc_checks(ingest_recording(first)),
    )

    def confirm_analysis(record=first, require_erp=True):
        chat = Dialogue(client, source="real")
        chat.request("/selection", source="real", record_ids=[record.id])
        chat.send("分析当前记录 C3/C4 的 ERP")
        plan = chat.state["draft"]
        assert not chat.state["active_run"]
        assert {row["field"] for row in plan["blockers"]} >= {
            "event_label",
            "baseline_window",
        }
        chat.request("/execute", status=400, plan_id=plan["id"])
        chat.send("pinch", action="choose_event", plan_id=plan["id"])
        chat.send("-0.5, 0")
        plan = chat.state["draft"]
        assert not plan["blockers"] and plan["record_ids"] == [record.id]
        chat.request("/execute", status=202, plan_id=plan["id"])
        result = chat.finish()
        assert {row["id"] for row in result["records"]} == {record.id}
        analyzed = result["records"][0]
        report = client.get(API + f"/runs/{chat.state['last_run_id']}/files/report.md")
        assert report.status_code == 200 and "P001" in report.get_data(as_text=True)
        filename = (
            "single-patient-example.md" if require_erp else "single-patient-post.md"
        )
        (output / filename).write_text(report.get_data(as_text=True), encoding="utf-8")
        preview = client.get(
            API
            + f"/runs/{chat.state['last_run_id']}/waveform/{record.id}?channel=C3&start_s=0&span_s=10"
        )
        assert preview.status_code == 200 and preview.get_json()["raw"]
        success = "compute_erp" in analyzed["features"]
        if require_erp:
            assert success, analyzed.get("skipped")
        elif not success:
            assert analyzed["skipped"].get("compute_erp")
        return {
            "confirmed": True,
            "record_count": len(result["records"]),
            "erp_available": success,
            "reason": analyzed["skipped"].get("compute_erp"),
            "retained_trials": analyzed["qc"]["retained_trials"],
            "candidate_trials": analyzed["qc"]["raw_trials"],
            "report": filename,
        }

    check(
        "erp-dialogue",
        "从真实病例追问事件与基准窗、确认后运行并取得单患者报告",
        confirm_analysis,
    )
    post = next(row for row in records if row.session_id == "post")
    check(
        "erp-post-review",
        "治疗后 ERP 与剔除依据复核",
        lambda: confirm_analysis(post, require_erp=False),
    )

    def features(notch_first=False):
        expected = ["compute_psd", "compute_connectivity", "compute_lateralization"]
        config = PipelineConfig(protocol=ProtocolConfig(), features=expected)
        folder = "multitool"
        if notch_first:
            folder = "notch-first-sensitivity"
            config = config.model_copy(
                update={
                    "qc": config.qc.model_copy(update={"line_noise_ratio": None}),
                    "statistics": StatsConfig(
                        design="paired_visit",
                        levels=("pre", "post"),
                        channels=["C3", "C4"],
                    ),
                }
            )
        result = execute_pipeline(records, "", config, output / folder)
        assert {row["session_id"] for row in result["records"]} == {"pre", "post"}
        assert result["state"] == "needs_review", result["state"]
        evidence = result["skill_evidence"]
        for row in result["records"]:
            if row["session_id"] == "post":
                assert row["qc"]["raw_trials"] > 0 and row["qc"]["retained_trials"] == 0
                assert not row["features"] and set(row["skipped"]) == set(expected)
                assert any(
                    finding["code"] == "no_qc_windows"
                    and result["trace"][finding["trace_index"]]["recording_id"] == row["id"]
                    for finding in evidence["findings"]
                ), evidence
            else:
                assert row["qc"]["retained_trials"] > 0
                assert set(row["features"]) == set(expected), row.get("skipped")
            assert all(
                np.isfinite(item["value"])
                for value in row["features"].values()
                for item in value["rows"]
            )
        assert all(
            (output / folder / name).is_file()
            for name in (
                "report.md",
                "qc-rules.json",
                "pipeline-config.json",
                "trace.json",
            )
        )
        if notch_first:
            stats = result["statistics"]
            assert stats["effective_subjects"] == 0 and stats["p_value"] is None, stats
            assert any(finding["code"] == "no_comparable_subjects" for finding in evidence["findings"])
            return {
                "effective_subjects": stats["effective_subjects"],
                "artifacts": folder,
                "execution_evidence": evidence,
                "visits": {
                    row["session_id"]: {
                        "valid_trials": row["qc"]["retained_trials"],
                        "retained_channels": row["qc"]["retained_channels"],
                        "features": list(row["features"]),
                    }
                    for row in result["records"]
                },
            }
        return {"features": expected, "visits": 2, "artifacts": folder, "execution_evidence": evidence}

    check(
        "multitool-report", "两次真实访视的频谱、功能连接、侧化与可追溯报告", features
    )
    check(
        "qc-sensitivity",
        "关闭残余工频剔除的参数对照与单人统计防护",
        lambda: features(notch_first=True),
    )

    def interpretation(prompt, expected):
        if model_unavailable:
            raise FileNotFoundError("配置的本地模型未启动，无法评分模型路由。")
        chat = Dialogue(client, source="real")
        chat.request("/selection", source="real", record_ids=[first.id])
        response = chat.send(prompt)
        plan = chat.state["draft"]
        actual = plan["config"]["features"] if plan else []
        if actual != [expected]:
            raise RoutingMismatch({
                "expected": [expected], "actual": actual, "skill": response.get("skill"),
                "plan_created": bool(plan),
            })
        assert plan["record_ids"] == [first.id] and not chat.state["active_run"]
        return {"feature": expected, "source": plan["routing"], "skill": plan["skill_snapshot"]}

    tasks = (
        ("route-spectrum", "看看 C3 哪些频率成分能量最强。", "compute_psd"),
        ("route-phase", "看看 C3/C4 的相位关系稳不稳定。", "compute_connectivity"),
        ("route-evoked", "看看刺激后 C3/C4 平均诱发波的形态。", "compute_erp"),
        (
            "route-suppression",
            "评估运动任务时 C3 节律比任务开始前弱多少。",
            "compute_timefreq_erd_ers",
        ),
    )
    for code, prompt, expected in tasks:
        check(
            code,
            prompt,
            lambda prompt=prompt, expected=expected: interpretation(prompt, expected),
        )

    def elapsed():
        before, after = (date.fromisoformat(row["acq_date"]) for row in recorded)
        delta = (after - before).days
        assert delta >= 28, "public source no longer represents the out-of-window case"
        return {"days_between_visits": delta, "qualifying_28_day_followup": 0}

    check("public-window-oracle", "公开病例的采集间隔超出首个 28 天窗", elapsed)


def evaluate_dates(client, output, date_root, fixtures, check):
    def expected_dates():
        start = date(2026, 1, 1)
        stop = start + timedelta(days=28)
        selected = {
            (r["subject_id"], r["session_id"])
            for r in fixtures
            if start <= date.fromisoformat(r["acq_date"]) < stop
        }
        assert selected == {("D01", "pre"), ("D01", "post"), ("D02", "pre")}
        assert {
            r["subject_id"] for r in fixtures if r["acq_date"] == start.isoformat()
        } == {"D01", "D02"}
        return {
            "same_day_subject_count": 2,
            "selected_in_28d": 3,
            "patients_with_followup_in_28d": 1,
        }

    check("date-oracle", "同日批量与 28 天末日纳入边界", expected_dates)

    def subject_statistics():
        rows, _ = scan_catalog(date_root)
        visits = [row for row in rows if row.subject_id == "D01"]
        assert len(visits) == 2
        config = PipelineConfig(
            protocol=ProtocolConfig(),
            features=["compute_psd"],
            statistics=StatsConfig(
                design="paired_visit", levels=("pre", "post"), channels=["C3", "C4"]
            ),
        )
        result = execute_pipeline(visits, "", config, output / "subject-denominator")
        stats = result["statistics"]
        assert stats["effective_subjects"] == 1 and stats["p_value"] is None, stats
        return {
            "visits": len(visits),
            "patients": stats["effective_subjects"],
            "p_value": stats["p_value"],
            "execution_evidence": result["skill_evidence"],
        }

    check(
        "subject-denominator",
        "同一患者多片段和两次访视仍只计一个统计单位",
        subject_statistics,
    )

    def recheck_fixture():
        rows, _ = scan_catalog(date_root)
        erp_config = PipelineConfig(
            protocol=ProtocolConfig(
                mode="event_locked",
                alignment="stimulus_onset",
                baseline_window=(-0.5, 0),
            ),
            features=["compute_erp"],
        )
        pair_config = PipelineConfig(
            protocol=ProtocolConfig(),
            features=["compute_connectivity", "compute_lateralization"],
        )
        outcome = {}
        for name, config in (("erp", erp_config), ("pairs", pair_config)):
            result = execute_pipeline(rows, "", config, output / f"date-fixture-{name}")
            assert len(result["records"]) == 4
            assert all(
                set(row["features"]) == set(config.features)
                for row in result["records"]
            )
            outcome[name] = [
                {
                    "subject": row["subject_id"],
                    "visit": row["session_id"],
                    "valid_windows": row["qc"]["retained_trials"],
                }
                for row in result["records"]
            ]
        return outcome

    check(
        "date-fixture-analysis",
        "日期工作区的四份记录复跑 ERP、功能连接和侧化",
        recheck_fixture,
    )

    def workbench_dates():
        response = client.post(
            API + "/workspaces",
            headers=ORIGIN,
            json={
                "name": "日期评测夹具",
                "path": str(date_root),
            },
        )
        assert response.status_code == 200, response.get_json()
        workspace = response.get_json()["id"]
        rows = client.get(API + f"/catalog?source={workspace}").get_json()["records"]
        assert len(rows) == 4
        if not all(row.get("acq_date") for row in rows):
            raise Gap("目录 API 缺少采集日，按日期查询和随访范围尚无法从工作台执行。")
        actual = client.get(
            API + f"/catalog?source={workspace}&date_from=2026-01-01&date_to=2026-01-28"
        ).get_json()["records"]
        assert {(row["subject_id"], row["session_id"]) for row in actual} == {
            ("D01", "pre"),
            ("D01", "post"),
            ("D02", "pre"),
        }
        return {"records_in_scope": len(actual)}

    check("date-scope-api", "工作台按实际采集日筛选范围", workbench_dates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-dir", type=Path, default=Path("F:/EEG/Public Data"))
    parser.add_argument(
        "--output", type=Path, default=Path("runs/clinical-dataset-benchmark")
    )
    parser.add_argument("--endpoint", help="Optional loopback planning API")
    parser.add_argument("--model", default="qwen3-8b")
    args = parser.parse_args()
    root = args.public_dir.resolve()
    output = args.output.resolve()
    if output.is_relative_to(root):
        parser.error("Benchmark output must be separate from the original datasets")
    output.mkdir(parents=True, exist_ok=True)
    cases = evaluate(root, output, args.endpoint, args.model)
    totals = {
        status: sum(row["status"] == status for row in cases)
        for status in ("PASS", "GAP", "SKIP", "FAIL")
    }
    save_json(
        output / "benchmark-results.json",
        {
            "model": args.model if args.endpoint else None,
            "totals": totals,
            "cases": cases,
        },
    )
    report = [
        "# Agent4EEG 真实数据评测",
        "",
        "| 用例 | 状态 | 用时（秒） |",
        "| --- | --- | ---: |",
    ]
    report.extend(
        f"| {row['name']} | {row['status']} | {row['seconds']} |" for row in cases
    )
    report.extend(["", "## ERP 复跑观察", ""])
    for row in cases:
        if row["id"] not in {"erp-dialogue", "erp-post-review"} or row["status"] != "PASS":
            continue
        result = row["detail"]
        availability = "已计算 ERP" if result["erp_available"] else result["reason"]
        report.append(
            f"- {row['name']} · {availability} · 有效试次 {result['retained_trials']}/{result['candidate_trials']}。"
        )
    report.extend(["", "## 需要处理的项目", ""])
    report.extend(
        f"- {row['id']} · {row['detail']}" for row in cases if row["status"] != "PASS"
    )
    (output / "benchmark-report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(totals, flush=True)
    return int(totals["FAIL"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
