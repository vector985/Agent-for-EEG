"""Readers for released HS Stroke and Wang motor-imagery MAT recordings."""

import re
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

import h5py
import numpy as np
from scipy.io import loadmat, whosmat

from .contracts import ClinicalError


HS_NAME = re.compile(r"(?P<subject>sub-\d+)_(?P<visit>ses-\d+)_task-motorimagery_run-\d+_eeg\.mat", re.I)
HS_MEMBER = re.compile(
    r"(?P<subject>sub-\d+)/(?P<visit>ses-\d+)/eeg/(?P=subject)_(?P=visit)_task-motorimagery_run-\d+_eeg\.mat",
    re.I,
)
WANG_NAME = re.compile(r"(?P<subject>sub-\d+)_B_(?P<visit>pre|post|follow)_\d+_eeg\.mat", re.I)
HS_CHANNELS = ("FC3", "FC4", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "CP3", "CP4")
HS_LABELS = {1: "left-hand-mi", 2: "right-hand-mi"}
HS_REFERENCE = "linked mastoids (M1-M2 average)"
WANG_LABELS = {"1": "rest", "2": "affected-hand-mi", "3": "sixth-finger-mi"}
MAX_HS_MEMBER_BYTES = 32 * 1024 * 1024


def mat_identity(name):
    for layout, pattern, roles in (
        ("hs_stroke", HS_NAME, list(HS_LABELS.values())),
        ("wang_eeglab", WANG_NAME, ["2", "3"]),
    ):
        match = pattern.fullmatch(PurePosixPath(name).name)
        if match:
            return layout, match["subject"].lower(), match["visit"].lower(), {"stimulus_onset": roles}
    return None


def hs_members(path):
    with ZipFile(path) as archive:
        counts = Counter(item.filename for item in archive.infolist())
        return [
            item.filename for item in archive.infolist() if HS_MEMBER.fullmatch(item.filename)
            and counts[item.filename] == 1 and 0 < item.file_size <= MAX_HS_MEMBER_BYTES
        ]


def read_hs_member(path, member):
    if not HS_MEMBER.fullmatch(member):
        raise ClinicalError("HS 归档成员路径不符合记录结构。")
    with ZipFile(path) as archive:
        item = archive.getinfo(member)
        if not 0 < item.file_size <= MAX_HS_MEMBER_BYTES:
            raise ClinicalError("HS 归档成员大小超出支持范围。")
        return archive.read(item)


@dataclass(frozen=True)
class MatSignal:
    sfreq: float
    n_samples: int
    channels: tuple[str, ...]
    channel_types: tuple[str, ...]
    reference: str | None
    events: tuple
    sample_breaks: tuple[int, ...]
    source_unit: str
    sampling_policy: str
    data_uv: np.ndarray | None
    member_sha256: str | None = None


def _read_hs(path, member, preload, hash_sources):
    sfreq, trial_samples = 256, 4352
    raw = read_hs_member(path, member) if member else None
    mat_file = BytesIO(raw) if raw is not None else path
    variables = ["EEGdatalabel", "configuration_channel"]
    if preload:
        variables.append("EEGdata")
    values = loadmat(mat_file, variable_names=variables)
    channel_config = values["configuration_channel"].ravel()
    channels = tuple(
        str(item["labels"].item()).strip().upper()
        for item in channel_config if item["value"].item() == 1
    )
    labels = values["EEGdatalabel"].ravel()
    if channels != HS_CHANNELS or not len(labels) or not np.isin(labels, list(HS_LABELS)).all():
        raise ClinicalError("HS MAT 导联顺序或左右手试次标签与公开格式不符。")
    data_uv = None
    expected_shape = (len(channels), trial_samples, len(labels))
    if preload:
        data = values["EEGdata"]
        valid = data.shape == expected_shape and data.dtype.kind in "fiu"
        if valid:
            data_uv = np.ascontiguousarray(data.transpose(0, 2, 1)).reshape(len(channels), -1) * 1e6
    else:
        if raw is not None:
            mat_file.seek(0)
        valid = any(
            name == "EEGdata" and shape == expected_shape
            and kind in {"double", "single", "int16", "int32"}
            for name, shape, kind in whosmat(mat_file)
        )
    if not valid:
        raise ClinicalError("HS MAT 必须是 11 导联 × 4352 采样点 × 标签数。")
    events = []
    for index, label in enumerate(labels):
        start_s = index * 17
        condition = HS_LABELS[label]
        events.extend((
            (start_s, 9.0, "preparation", "hs_trial_protocol", condition),
            (start_s + 9, 4.0, condition, "hs_trial_protocol", condition),
            (start_s + 13, 4.0, "feedback", "hs_trial_protocol", condition),
        ))
    return MatSignal(
        sfreq, len(labels) * trial_samples, channels, ("eeg",) * len(channels),
        HS_REFERENCE, tuple(events), tuple(range(trial_samples, len(labels) * trial_samples, trial_samples)),
        "V", "HS Stroke: trial blocks on native grid", data_uv,
        sha256(raw).hexdigest() if raw is not None and hash_sources else None,
    )


def _hdf_local(group, key):
    if not isinstance(group.get(key, getlink=True), h5py.HardLink):
        raise ClinicalError("EEGLAB MAT 缺少本文件内的必要字段。")
    value = group[key]
    if isinstance(value, h5py.Dataset) and (value.is_virtual or value.external):
        raise ClinicalError("EEGLAB MAT 引用了文件外的信号数据。")
    return value


def _hdf_value(dataset):
    if not isinstance(dataset, h5py.Dataset) or dataset.is_virtual or dataset.external:
        raise ClinicalError("EEGLAB MAT 的元数据引用无效。")
    if dataset.attrs.get("MATLAB_empty"):
        return None
    values = dataset[()].ravel()
    if dataset.attrs.get("MATLAB_class") == b"char":
        return values.astype("<u2").tobytes().decode("utf-16-le").strip()
    return values.item() if values.size == 1 else None


def _hdf_column(source, group, key):
    dataset = _hdf_local(group, key)
    if h5py.check_dtype(ref=dataset.dtype):
        return [_hdf_value(source[ref]) if ref else None for ref in dataset[()].ravel()]
    if dataset.attrs.get("MATLAB_class") == b"char":
        return [_hdf_value(dataset)]
    return dataset[()].ravel().tolist()


def _read_wang(path, preload):
    with h5py.File(path, "r") as source:
        eeg = _hdf_local(source, "EEG")
        sfreq, count, samples, trials = (
            float(_hdf_value(_hdf_local(eeg, key)))
            for key in ("srate", "nbchan", "pnts", "trials")
        )
        data = _hdf_local(eeg, "data")
        if not (np.isfinite(sfreq) and sfreq > 0 and count > 0 and samples > 0 and trials == 1
                and data.shape == (samples, count) and data.dtype.kind in "fiu"):
            raise ClinicalError("Wang MAT 必须包含与头信息一致的连续 EEGLAB 信号。")
        locs = _hdf_local(eeg, "chanlocs")
        labels = _hdf_column(source, locs, "labels")
        if len(labels) != count or any(not isinstance(name, str) or not name for name in labels):
            raise ClinicalError("Wang MAT 缺少逐导联的名称。")
        channels = tuple(name.strip().upper() for name in labels)
        kinds = tuple("eog" if name.startswith(("EOG", "VEOG", "HEOG")) else "eeg" for name in channels)
        ref = _hdf_value(_hdf_local(eeg, "ref")) if "ref" in eeg else None
        events, sample_breaks = [], set()
        event_table = _hdf_local(eeg, "event")
        codes, latencies, lengths = (
            _hdf_column(source, event_table, field) for field in ("type", "latency", "duration")
        )
        if len({len(codes), len(latencies), len(lengths)}) != 1:
            raise ClinicalError("Wang MAT 的事件字段数量不一致。")
        for code, latency, length in zip(codes, latencies, lengths):
            label = str(int(code)) if isinstance(code, (int, float)) and float(code).is_integer() else str(code)
            if not label or code is None or latency is None or not np.isfinite(latency):
                raise ClinicalError("Wang MAT 包含无效事件标签或时间。")
            if label.casefold() == "boundary":
                split = int(np.floor(latency))
                if 0 < split < samples:
                    sample_breaks.add(split)
                continue
            if not 1 <= latency <= samples or length is not None and (not np.isfinite(length) or length < 0):
                raise ClinicalError("Wang MAT 的事件超出采样范围或时长无效。")
            events.append(((latency - 1) / sfreq, (length or 0) / sfreq, label,
                           "eeglab_event", WANG_LABELS.get(label)))
        # EEGLAB signal amplitudes are stored in microvolts.
        data_uv = np.ascontiguousarray(data[()].T, dtype=float) if preload else None
    return MatSignal(
        sfreq, int(samples), channels, kinds, ref if isinstance(ref, str) and ref else None,
        tuple(events), tuple(sorted(sample_breaks)), "µV",
        "Wang EEGLAB: released preprocessed grid", data_uv,
    )


def read_mat(path, member, *, preload, hash_sources):
    identity = mat_identity(member or path.name)
    if identity is None:
        raise ClinicalError("MAT 记录命名不符合 HS Stroke 或 Wang EEG 发布结构。")
    if identity[0] == "hs_stroke":
        return _read_hs(path, member, preload, hash_sources)
    return _read_wang(path, preload)
