"""EEG format adapters and canonical recording catalog."""

import csv
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import date
from hashlib import sha256
from os import walk
from pathlib import Path
from zipfile import BadZipFile

import mne
import numpy as np
import pyedflib

from ..engine import digest
from .contracts import ClinicalError, IngestConfig
from .mat_eeg import HS_REFERENCE, hs_members, mat_identity, read_mat


@dataclass(frozen=True)
class EEGEvent:
    onset_s: float
    duration_s: float
    label: str
    source: str
    condition: str | None = None


@dataclass(frozen=True)
class CatalogRecord:
    id: str
    path: Path
    subject_id: str | None
    session_id: str | None
    condition: str | None = None
    group: str | None = None
    reference: str | None = None
    side: str | None = None
    source: str = "filesystem"
    events_path: Path | None = None
    synthetic: bool = False
    event_roles: dict | None = None
    workspace_root: Path | None = None
    patient_name: str | None = None
    acq_date: str | None = None
    visit_role: str | None = None
    archive_member: str | None = None

    def public(self):
        result = asdict(self)
        result.pop("path")
        result.pop("events_path")
        result.pop("workspace_root")
        result.pop("patient_name")
        result.pop("acq_date")
        if self.archive_member is None:
            result.pop("archive_member")
        result["format"] = "MAT" if self.archive_member else self.path.suffix[1:].upper()
        return result


@dataclass(frozen=True)
class CanonicalEEG:
    record: CatalogRecord
    data_uv: np.ndarray
    sfreq: float
    channels: tuple[str, ...]
    channel_types: tuple[str, ...]
    reference: str
    events: tuple[EEGEvent, ...]
    signal_unit: str = "µV"
    montage: str | None = None
    sampling_policy: str = "native grid"
    source_sha256: str | None = None
    event_sha256: str | None = None
    sample_breaks: tuple[int, ...] = ()
    source_unit: str | None = None

    @property
    def duration(self):
        return self.data_uv.shape[-1] / self.sfreq

    def metadata(self):
        return _public_metadata(self)


def _public_metadata(item):
    return {
        **item.record.public(),
        "signal_unit": item.signal_unit,
        "sfreq": item.sfreq,
        "channels": list(item.channels),
        "channel_types": dict(zip(item.channels, item.channel_types)),
        "reference": item.reference,
        "events": [asdict(event) for event in item.events],
        "duration_s": item.duration,
        "montage": item.montage,
        "sampling_policy": item.sampling_policy,
        **({"source_unit": item.source_unit} if item.source_unit else {}),
        **({"boundary_samples": list(item.sample_breaks)} if item.sample_breaks else {}),
    }


DEFAULT_DATASET = Path(r"D:\AAResearch\Stroke")
MANAGED_DIRECTORY = "EEGAGENT"
READERS = {
    ".bdf": mne.io.read_raw_bdf,
    ".edf": mne.io.read_raw_edf,
    ".vhdr": mne.io.read_raw_brainvision,
}
BEFORE_AFTER = re.compile(
    r"(?<!\d)(\d{2,4})[-_ ]*(before|after)(?=\W|_|$)", re.IGNORECASE
)
VALID_SUBJECT = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,47}\Z")
EVENT_ROLES = {
    "stimulus_onset",
    "button_response",
    "movement_end",
    "bci_last_detection",
    "custom",
}


def _id(relative):
    return sha256(relative.as_posix().encode()).hexdigest()[:20]


def _text(value):
    return (
        str(value).strip()[:120] if value is not None and str(value).strip() else None
    )


def _subject(value):
    return value if value and VALID_SUBJECT.fullmatch(value) else None


_NAME_PART = r"[\u3400-\u9fff][\u3400-\u9fff· ]{1,23}"
_PATIENT_FOLDER = re.compile(rf"(?P<subject>[A-Za-z0-9][A-Za-z0-9-]{{0,31}})[_ ]+(?P<name>{_NAME_PART})")


def _acquisition_day(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()):
        return None
    try:
        return date.fromisoformat(value.strip()).isoformat()
    except ValueError:
        return None


def _folder_patient(relative):
    folders = relative.parts[:-1]
    days = map(_acquisition_day, reversed(folders))
    acquired = next((day for day in days if day), None)
    for folder in folders:
        named = _PATIENT_FOLDER.fullmatch(folder)
        if named:
            return named["subject"], named["name"], acquired
    if len(folders) >= 2 and _acquisition_day(folders[1]) and re.fullmatch(_NAME_PART, folders[0]):
        return "sub-local-" + _id(Path(folders[0]))[:12], folders[0], acquired
    return None, None, acquired


def _safe_path(root, value):
    candidate = (root / str(value)).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_file():
        raise ClinicalError("映射中存在超出数据目录或不可读取的文件")
    if MANAGED_DIRECTORY.casefold() in (part.casefold() for part in candidate.relative_to(root).parts):
        raise ClinicalError("数据映射需指向原始记录目录中的文件")
    return candidate


def _read_table(path):
    if path.suffix.casefold() == ".xlsx":
        from openpyxl import load_workbook

        book = load_workbook(path, read_only=True, data_only=True)
        try:
            rows = book.active.iter_rows(values_only=True)
            headers = [str(name or "").strip() for name in next(rows, ())]
            return [
                dict(
                    zip(
                        headers, (str(item) if item is not None else "" for item in row)
                    )
                )
                for row in rows
            ]
        finally:
            book.close()
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            with path.open(encoding=encoding, newline="") as stream:
                return list(
                    csv.DictReader(
                        stream, delimiter="\t" if path.suffix.lower() == ".tsv" else ","
                    )
                )
        except UnicodeError:
            continue
    raise ClinicalError("无法读取元数据表的文本编码")


def _verify_mapping(root, path):
    if not path.is_file():
        return {}
    if not path.resolve().is_relative_to(root):
        raise ClinicalError("映射文件必须保存在数据目录内")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        rows = data.get("recordings")
        if not isinstance(rows, list):
            raise TypeError("recordings")
        result = {}
        for row in rows:
            filename = _safe_path(root, row["path"])
            if filename in result or not (filename.suffix.lower() in READERS or mat_identity(filename.name)):
                raise ValueError("duplicate or unsupported recording")
            subject = _text(row.get("subject_id"))
            if subject and not _subject(subject):
                raise ValueError("subject_id requires an alphanumeric study alias")
            event_roles = row.get("event_roles", {})
            if not isinstance(event_roles, dict) or any(
                role not in EVENT_ROLES
                or not isinstance(labels, list)
                or any(
                    not isinstance(label, str) or not label.strip() for label in labels
                )
                for role, labels in event_roles.items()
            ):
                raise ValueError("event_roles")
            result[filename] = {
                "subject_id": subject,
                "patient_name": _text(row.get("patient_name")),
                "acq_date": _acquisition_day(row.get("acq_date")),
                "visit_role": _text(row.get("visit_role")),
                **{
                    key: _text(row.get(key))
                    for key in ("session_id", "condition", "group", "reference", "side")
                },
                "event_roles": event_roles,
                "events_path": _safe_path(root, row["events_file"])
                if row.get("events_file")
                else None,
                "source": "clinical_manifest.json",
            }
        tables = data.get("group_tables", [])
        if not isinstance(tables, list):
            raise TypeError("group_tables")
        groups = {}
        for table in tables:
            table_path = _safe_path(root, table["path"])
            if table_path.suffix.casefold() not in {".csv", ".tsv", ".xlsx"}:
                raise ValueError("group_table format")
            key_column, group_column = (
                table.get("subject_column", "subject_id"),
                table.get("group_column", "group"),
            )
            for row in _read_table(table_path):
                if key_column not in row or group_column not in row:
                    raise ValueError("group_table column names")
                subject, group = (
                    _subject(_text(row[key_column])),
                    _text(row[group_column]),
                )
                if subject and group:
                    if subject in groups and groups[subject] != group:
                        raise ValueError("conflicting group assignment")
                    groups[subject] = group
        for metadata in result.values():
            subject = metadata["subject_id"]
            if subject in groups:
                if metadata.get("group") and metadata["group"] != groups[subject]:
                    raise ValueError(
                        "conflicting recording and table group assignments"
                    )
                metadata["group"] = groups[subject]
        return result
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ClinicalError(
            "无法加载 clinical_manifest.json，请核对映射结构及唯一记录路径"
        ) from exc


def _sidecar(path, root):
    stem = path.stem
    prefix = stem.removesuffix("_eeg")
    choices = [
        path.with_name(prefix + ending)
        for ending in ("_events.tsv", "_events.csv", ".events.tsv", ".events.csv")
    ]
    return next(
        (
            p.resolve()
            for p in choices
            if p.is_file() and p.resolve().is_relative_to(root)
        ),
        None,
    )


def _reference_metadata(path, root):
    metadata = path.with_suffix(".json")
    if not metadata.is_file() or not metadata.resolve().is_relative_to(root):
        return None
    try:
        content = json.loads(metadata.read_text(encoding="utf-8-sig"))
        return _text(content.get("EEGReference")) if isinstance(content, dict) else None
    except (OSError, ValueError):
        return None


def _signal_paths(root):
    for directory, subdirs, files in walk(root):
        folder = Path(directory)
        # Prune aliases and Windows junctions before visiting their contents.
        subdirs[:] = [
            name for name in subdirs
            if name.casefold() != MANAGED_DIRECTORY.casefold()
            and (folder / name).resolve() == folder / name
        ]
        for name in files:
            path = folder / name
            if path.suffix.lower() in READERS or (
                path.suffix.lower() == ".mat" and mat_identity(path.name)
            ) or re.fullmatch(r"sourcedata(?:_v\d+)?\.zip", path.name, re.IGNORECASE):
                yield path


def scan_catalog(root):
    root = Path(root).resolve()
    if not root.is_dir():
        return [], ["数据目录当前不可用，仍可运行合成示例。"]
    notices = []
    try:
        mappings = _verify_mapping(root, root / "clinical_manifest.json")
    except ClinicalError as exc:
        mappings = {}
        notices.append(str(exc) + "。当前使用自动识别结果。")
    participants = {}
    participant_names = {}
    conflicting_names = set()
    pfile = root / "participants.tsv"
    if pfile.is_file() and pfile.resolve().is_relative_to(root):
        for row in _read_table(pfile):
            subject = _subject(
                _text(row.get("participant_id") or row.get("subject_id"))
            )
            if subject:
                group = _text(row.get("group"))
                name = _text(row.get("patient_name"))
                if name:
                    if subject in participant_names and participant_names[subject] != name:
                        conflicting_names.add(subject)
                    participant_names[subject] = name
                if subject in participants and participants[subject] != group:
                    notices.append("participants.tsv 存在分组冲突，已保留为未核验。")
                    participants[subject] = None
                else:
                    participants[subject] = group
    records = []
    visited = set()
    def entries():
        for path in sorted(_signal_paths(root)):
            target = path.resolve()
            if target in visited or not target.is_relative_to(root) or not target.is_file():
                continue
            rel = target.relative_to(root)
            if MANAGED_DIRECTORY.casefold() in (part.casefold() for part in rel.parts):
                continue
            visited.add(target)
            if target.suffix.lower() == ".zip":
                try:
                    members = hs_members(target)
                except (BadZipFile, OSError):
                    notices.append("无法打开候选 HS 原始 ZIP 归档。")
                    continue
                for member in sorted(members):
                    yield target, rel / member, member
            else:
                yield target, rel, None

    for target, rel, member in entries():
        layout = mat_identity(rel.name)
        text = rel.as_posix()
        bids_sub = re.search(r"(?:^|[/_])(sub-[A-Za-z0-9-]+)(?:[/_.]|$)", text)
        bids_session = re.search(r"(?:^|[/_])(ses-[A-Za-z0-9-]+)(?:[/_.]|$)", text)
        bids_task = re.search(r"(?:^|[/_])task-([A-Za-z0-9-]+)(?:[/_.]|$)", text)
        named = BEFORE_AFTER.search(target.stem)
        folder_subject, folder_name, acquired = _folder_patient(rel)
        subject = _subject(bids_sub[1]) if bids_sub else folder_subject
        session = bids_session[1] if bids_session else None
        if named and not bids_session:
            session = "pre" if named[2].casefold() == "before" else "post"
            if not subject:
                subject = "S" + named[1]
        if layout:
            _, subject, session, event_roles = layout
        mapping = mappings.get(target, {}) if member is None else {}
        final_subject = mapping.get("subject_id") or subject
        registered_name = participant_names.get(final_subject) if final_subject not in conflicting_names else None
        record = CatalogRecord(
            _id(rel),
            target,
            subject,
            session,
            condition="motorimagery" if layout else bids_task[1] if bids_task else None,
            group=participants.get(final_subject),
            source=layout[0] if layout else "BIDS"
            if bids_sub
            else "patient-folder"
            if folder_subject
            else "filename:before/after"
            if named
            else "unmapped",
            events_path=_sidecar(target, root) if member is None else None,
            reference=HS_REFERENCE if layout and layout[0] == "hs_stroke"
            else _reference_metadata(target, root) if bids_sub and member is None else None,
            event_roles=event_roles if layout else None,
            archive_member=member,
            workspace_root=root,
            patient_name=registered_name or folder_name,
            acq_date=acquired,
        )
        if mapping:
            values = {
                key: value
                for key, value in mapping.items()
                if value is not None
            }
            record = replace(record, **values)
        records.append(record)
    notices.append("访视、条件和组别保留各自来源，未识别的字段显示为未标注。")
    return records, notices


def _channel_name(label):
    cleaned = re.sub(r"^EEG\s+", "", label.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"-(?:REF|LE)$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.upper()


def _header(path):
    with pyedflib.EdfReader(str(path)) as reader:
        units = [
            reader.getPhysicalDimension(index).strip().replace("μ", "µ").lower()
            for index in range(reader.signals_in_file)
        ]
        return units, reader.getSampleFrequencies()


def _brainvision_files(path):
    with path.open("rb") as stream:
        data = stream.read(512 * 1024 + 1)
    if len(data) > 512 * 1024:
        raise ClinicalError("BrainVision 记录头超过支持的大小。")
    try:
        header = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        header = data.decode("cp1252", errors="replace")
    directory = path.parent.resolve()
    dependencies = []
    for field, suffix in (("DataFile", ".eeg"), ("MarkerFile", ".vmrk")):
        match = re.search(
            rf"^{field}\s*=\s*(.+?)\s*$", header, re.MULTILINE | re.IGNORECASE
        )
        if not match:
            raise ClinicalError("BrainVision 记录头缺少波形或标记文件引用。")
        relative = Path(match[1])
        target = (directory / relative).resolve()
        if (
            relative.is_absolute()
            or target.parent != directory
            or target.suffix.lower() != suffix
            or not target.is_file()
        ):
            raise ClinicalError(
                "BrainVision 的 .eeg 与 .vmrk 文件必须与 .vhdr 同目录且引用有效。"
            )
        dependencies.append(target)
    return dependencies


def recording_files(record):
    events = [record.events_path] if record.events_path else []
    signal = [record.path]
    if record.workspace_root is not None and any(
        not path.resolve().is_relative_to(record.workspace_root) for path in signal + events
    ):
        raise ClinicalError("记录或事件文件指向工作区外，当前对话无法读取。")
    if record.path.suffix.lower() == ".vhdr":
        signal.extend(_brainvision_files(record.path))
    return signal + events


def _file_versions(paths):
    return [[stat.st_size, stat.st_mtime_ns] for stat in (path.stat() for path in paths)]


def record_version(record):
    return _version_snapshot(record, _file_versions(recording_files(record)))


def _version_snapshot(record, files):
    metadata = record.public()
    if record.visit_role is None:
        metadata.pop("visit_role", None)
    if record.acq_date:
        metadata["acq_date"] = record.acq_date
    return {"record": metadata, "files": files}


def _read_sidecar(path, sfreq, duration):
    result = []
    for row in _read_table(path):
        label = _text(
            row.get("trial_type")
            or row.get("label")
            or row.get("event_type")
            or row.get("value")
        )
        if not label:
            continue
        try:
            onset = (
                float(row["onset"])
                if row.get("onset") not in (None, "", "n/a")
                else float(row["sample"]) / sfreq
            )
            length = (
                float(row.get("duration") or 0) if row.get("duration") != "n/a" else 0.0
            )
        except (KeyError, ValueError) as exc:
            raise ClinicalError(
                "事件表要求数值 onset（秒）或 sample，以及可选 duration"
            ) from exc
        if (
            not math.isfinite(onset)
            or not math.isfinite(length)
            or onset < 0
            or onset >= duration
            or length < 0
        ):
            raise ClinicalError("事件表包含超出记录或无效的事件时间")
        result.append(
            EEGEvent(onset, length, label, "sidecar", _text(row.get("condition")))
        )
    return result


@dataclass(frozen=True)
class RecordingMetadata:
    record: CatalogRecord
    sfreq: float
    duration: float
    channels: tuple[str, ...]
    channel_types: tuple[str, ...]
    events: tuple[EEGEvent, ...]
    reference: str
    montage: str | None
    sampling_policy: str
    signal_unit: str = "µV"
    sample_breaks: tuple[int, ...] = ()
    source_unit: str | None = None

    def metadata(self):
        return _public_metadata(self)


def _read_mat_recording(record, config, *, preload, hash_sources=False, expected_version=None):
    config = config or IngestConfig()
    try:
        files = recording_files(record)
        before = _file_versions(files)
        if expected_version is not None and expected_version != _version_snapshot(record, before):
            raise ClinicalError("计划确认后源文件已变化，请刷新目录并重新生成计划。")
        mat = read_mat(record.path, record.archive_member, preload=preload, hash_sources=hash_sources)
        duration = mat.n_samples / mat.sfreq
        events = [EEGEvent(*event) for event in mat.events]
        if record.events_path:
            events.extend(_read_sidecar(record.events_path, mat.sfreq, duration))
        source_hash = event_hash = None
        if hash_sources:
            source_hash = mat.member_sha256 or digest(record.path)
            event_hash = digest(record.events_path) if record.events_path else None
        if before != _file_versions(files):
            raise ClinicalError("读取时源记录或事件文件发生变更，请刷新目录后重试")
    except ClinicalError:
        raise
    except (BadZipFile, OSError, KeyError, AttributeError, IndexError, ValueError, TypeError, RuntimeError) as exc:
        raise ClinicalError("无法读取 MAT 记录，请核对数据结构、事件和源文件。") from exc
    names = tuple(_channel_name(name) for name in mat.channels)
    if not all(names) or len(names) != len(set(names)):
        raise ClinicalError("MAT 导联名称为空或标准化后重复。")
    fields = dict(
        record=record, sfreq=mat.sfreq, channels=names, channel_types=mat.channel_types,
        reference=config.reference or record.reference or mat.reference or "未标注（源记录）",
        events=_canonical_events(events, mat.sfreq, duration), montage=config.montage,
        sample_breaks=mat.sample_breaks, source_unit=mat.source_unit,
        sampling_policy=mat.sampling_policy,
    )
    if preload:
        return CanonicalEEG(data_uv=mat.data_uv, source_sha256=source_hash, event_sha256=event_hash, **fields)
    return RecordingMetadata(duration=duration, **fields)


def _canonical_events(events, sfreq, duration):
    unique = {}
    for event in events:
        if 0 <= event.onset_s < duration:
            key = (round(event.onset_s * sfreq), event.label)
            if key not in unique or event.source == "sidecar":
                unique[key] = event
    return tuple(sorted(unique.values(), key=lambda event: event.onset_s))


def _read_recording(record, config, *, preload, hash_sources, expected_version=None):
    config = config or IngestConfig()
    path = record.path
    if path.suffix.lower() not in READERS:
        raise ClinicalError("当前接入工具支持 BDF、EDF、BrainVision、HS Stroke 和 Wang EEG MAT")
    try:
        files = recording_files(record)
        before = _file_versions(files)
        if expected_version is not None and expected_version != _version_snapshot(record, before):
            raise ClinicalError("计划确认后源文件已变化，请刷新目录并重新生成计划。")
        reader = READERS[path.suffix.lower()]
        if path.suffix.lower() == ".vhdr":
            raw = reader(path, preload=preload, verbose="ERROR")
            units = [
                str(raw._orig_units.get(name, "")).strip().replace("μ", "µ").lower()
                for name in raw.ch_names
            ]
            rates = [raw.info["sfreq"]]
        else:
            units, rates = _header(path)
            raw = reader(path, preload=preload, infer_types=True, verbose="ERROR")
    except ClinicalError:
        raise
    except (OSError, ValueError, RuntimeError) as exc:
        raise ClinicalError("记录无法读取，请核对 EEG 文件和头信息") from exc
    types = raw.get_channel_types()
    names = [_channel_name(name) for name in raw.ch_names]
    if len(names) != len(set(names)):
        raise ClinicalError("通道名标准化后重复，请在设备映射中明确不同通道")
    accepted_units = {"v", "mv", "uv", "µv", "nv"}
    if len(types) != len(units):
        raise ClinicalError("无法将设备头中的电压单位逐通道映射到信号")
    for index, (name, kind) in enumerate(zip(names, types)):
        if kind == "eeg":
            if name.startswith(("EOG", "HEOG", "VEOG")):
                types[index] = "eog"
            elif name.startswith(("ECG", "EMG", "EXG", "AUX", "RESP", "GSR", "TEMP")):
                types[index] = "misc"
        if types[index] in {"eeg", "eog"} and units[index] not in accepted_units:
            raise ClinicalError("EEG 或 EOG 通道的源电压单位缺失或无法识别")
    picks = [i for i, kind in enumerate(types) if kind in {"eeg", "eog"}]
    if not any(types[i] == "eeg" for i in picks):
        raise ClinicalError("该记录没有可用 EEG 通道")
    sfreq = float(raw.info["sfreq"])
    duration = raw.n_times / sfreq
    events = [
        EEGEvent(
            float(onset - raw.first_time),
            float(length),
            str(label).strip()[:120],
            "annotation",
        )
        for onset, length, label in zip(
            raw.annotations.onset, raw.annotations.duration, raw.annotations.description
        )
        if str(label).strip()
    ]
    if config.trigger_map and "stim" in types:
        for sample, _, code in mne.find_events(raw, shortest_event=1, verbose="ERROR"):
            if int(code) in config.trigger_map:
                events.append(
                    EEGEvent(
                        (sample - raw.first_samp) / sfreq,
                        0,
                        config.trigger_map[int(code)],
                        "trigger_map",
                    )
                )
    if record.events_path:
        events.extend(_read_sidecar(record.events_path, sfreq, duration))
    try:
        hashes = [digest(item) for item in files] if hash_sources else []
        after = _file_versions(files)
    except OSError as exc:
        raise ClinicalError("读取时源记录或事件文件发生变更，请刷新目录后重试") from exc
    if before != after:
        raise ClinicalError("读取时源记录或事件文件发生变更，请刷新目录后重试")
    signal_hashes = hashes[:-1] if record.events_path else hashes
    fields = {
        "record": record,
        "sfreq": sfreq,
        "channels": tuple(names[i] for i in picks),
        "channel_types": tuple(types[i] for i in picks),
        "reference": config.reference or record.reference or "未标注（源记录）",
        "events": _canonical_events(events, sfreq, duration),
        "montage": config.montage,
        "sampling_policy": "MNE aligned mixed rates"
        if len(set(rates)) > 1
        else "native grid",
        "source_sha256": (
            sha256("\n".join(signal_hashes).encode()).hexdigest()
            if len(signal_hashes) > 1
            else signal_hashes[0]
        )
        if signal_hashes
        else None,
        "event_sha256": hashes[-1] if hashes and record.events_path else None,
    }
    return raw, picks, fields


def ingest_metadata(record, config=None):
    if record.archive_member or record.path.suffix.lower() == ".mat":
        return _read_mat_recording(record, config, preload=False)
    raw, _, fields = _read_recording(record, config, preload=False, hash_sources=False)
    return RecordingMetadata(
        record,
        fields["sfreq"],
        raw.n_times / fields["sfreq"],
        fields["channels"],
        fields["channel_types"],
        fields["events"],
        fields["reference"],
        fields["montage"],
        fields["sampling_policy"],
    )


def ingest_recording(record, config=None, *, hash_sources=False, expected_version=None):
    if record.archive_member or record.path.suffix.lower() == ".mat":
        return _read_mat_recording(
            record, config, preload=True, hash_sources=hash_sources, expected_version=expected_version,
        )
    raw, picks, fields = _read_recording(
        record, config, preload=True, hash_sources=hash_sources, expected_version=expected_version
    )
    return CanonicalEEG(data_uv=raw.get_data(picks=picks) * 1e6, **fields)


def catalog_summary(records):
    return {
        "records": len(records),
        "subjects": len({r.subject_id for r in records if r.subject_id}),
        "sessions": dict(Counter(r.session_id or "unknown" for r in records)),
        "groups": dict(Counter(r.group or "unknown" for r in records)),
    }
