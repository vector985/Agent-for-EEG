"""Configurable preprocessing and doctor-readable QC audit."""

import warnings
from dataclasses import replace

import mne
import numpy as np
from scipy import signal

from .contracts import ClinicalError
from .protocol import condition_counts, sample_spans, unique_samples


def _raw_channel_quality(x_uv):
    """Adapted from EEGAgentBenchmark compute_signal_quality.py (Apache-2.0).

    Input is canonical µV. Extrema occupancy describes the observed range,
    which may differ from the amplifier rails.
    """
    if not x_uv.size or not np.all(np.isfinite(x_uv)):
        return {"rms_uv": None, "flat_ratio": None, "extrema_ratio": None}
    dx = np.diff(x_uv)
    flat_ratio = float(np.mean(np.abs(dx) < 0.1)) if dx.size else None
    sat_ratio = float(np.mean((x_uv == x_uv.max()) | (x_uv == x_uv.min())))
    rms = float(np.sqrt(np.mean(x_uv ** 2)))
    return {"rms_uv": rms, "flat_ratio": flat_ratio, "extrema_ratio": sat_ratio}


def _line_ratio(values, sfreq, hz):
    if hz is None or hz + 4 >= sfreq / 2 or values.shape[-1] < 2 * sfreq:
        return None
    f, psd = signal.welch(
        values, sfreq, nperseg=min(round(4 * sfreq), values.shape[-1]), axis=-1
    )
    distance = np.abs(f - hz)
    center, shoulders = distance <= 0.75, (distance >= 2) & (distance <= 4)
    if not np.any(center) or not np.any(shoulders):
        return None
    return np.max(psd[:, center], axis=1) / np.maximum(
        np.median(psd[:, shoulders], axis=1), 1e-18
    )


def _block_line_ratio(data, sfreq, hz, spans):
    values = [_line_ratio(data[:, begin:end], sfreq, hz) for begin, end in spans]
    measured = [value for value in values if value is not None]
    return np.median(measured, axis=0) if measured else None


def _interpolate(eeg, data, good, bad):
    if not eeg.montage or len(good) < 4:
        raise ClinicalError("有效空间定位通道不足，无法执行球样条插值")
    subset = sorted([*good, *bad])
    all_eeg = [eeg.channels[index] for index in subset]
    info = mne.create_info(all_eeg, eeg.sfreq, "eeg")
    raw = mne.io.RawArray(data[subset], info, verbose="ERROR")
    raw.set_montage(eeg.montage, match_case=False, on_missing="ignore", verbose="ERROR")
    known = {
        name
        for name, item in zip(all_eeg, raw.info["chs"])
        if np.all(np.isfinite(item["loc"][:3])) and np.linalg.norm(item["loc"][:3]) > 0
    }
    if len(known.intersection(eeg.channels[index] for index in good)) < 4:
        raise ClinicalError("至少需要四个具有坐标的有效导联才能插值")
    targets = [index for index in bad if eeg.channels[index] in known]
    if not targets:
        return []
    raw.pick([name for name in all_eeg if name in known])
    raw.info["bads"] = [eeg.channels[index] for index in targets]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        raw.interpolate_bads(reset_bads=True, origin=(0.0, 0.0, 0.04), verbose="ERROR")
    for index in targets:
        data[index] = raw.get_data(picks=[eeg.channels[index]])[0]
    return targets


def preprocess(eeg, config):
    data = eeg.data_uv.copy()
    original = [i for i, kind in enumerate(eeg.channel_types) if kind == "eeg"]
    valid = [index for index in original if np.all(np.isfinite(data[index]))]
    excluded = {index: "记录存在非有限值" for index in original if index not in valid}
    good = []
    notices = []
    for index in valid:
        if np.std(data[index]) < config.flat_std_uv or np.ptp(data[index]) <= 0:
            excluded[index] = (
                f"近乎平直（标准差低于 {config.flat_std_uv:g} µV 或恒定信号）"
            )
        else:
            good.append(index)
    nyquist = eeg.sfreq / 2
    if config.bandpass and config.bandpass[1] >= nyquist:
        raise ClinicalError("带通上限必须低于 Nyquist 频率")

    spans = tuple(sample_spans(0, data.shape[1], eeg.sample_breaks))

    def apply_filter(sos):
        try:
            if not eeg.sample_breaks:
                data[good] = signal.sosfiltfilt(sos, data[good], axis=1)
                return
            default_pad = 3 * (2 * len(sos) + 1 - min(
                np.count_nonzero(sos[:, 2] == 0), np.count_nonzero(sos[:, 5] == 0),
            ))
            for begin, end in spans:
                if end - begin > 1:
                    data[good, begin:end] = signal.sosfiltfilt(
                        sos, data[good, begin:end], axis=1, padlen=min(default_pad, end - begin - 1),
                    )
        except ValueError as exc:
            raise ClinicalError("有效记录过短，无法完成零相位滤波") from exc

    hz = config.notch_hz or 50
    threshold = config.line_noise_ratio
    before = _block_line_ratio(data[good], eeg.sfreq, hz, spans) if good and threshold else None
    notch_applied = bool(good and config.notch_hz and hz < nyquist)
    if notch_applied:
        apply_filter(signal.tf2sos(*signal.iirnotch(hz, 30, fs=eeg.sfreq)))
    elif config.notch_hz and hz >= nyquist:
        notices.append("工频频率达到或超过 Nyquist，已跳过陷波。")
    after = (
        _block_line_ratio(data[good], eeg.sfreq, hz, spans)
        if before is not None and notch_applied
        else None
    )
    line_rows = []
    if before is not None:
        for position, index in enumerate(good):
            raw_ratio = float(before[position])
            residual = float(after[position]) if after is not None else None
            flagged = raw_ratio > threshold
            if residual is not None and residual > threshold:
                # Keep this reason even when interpolation is available. The final
                # action is recorded after interpolation and reference selection.
                excluded[index] = (
                    f"陷波后 {hz:g} Hz 残余工频比 {residual:.2f} 超过阈值 {threshold:g}"
                )
            line_rows.append(
                {
                    "channel": eeg.channels[index],
                    "flagged": flagged,
                    "before_ratio": raw_ratio,
                    "residual_ratio": residual,
                }
            )
        if not notch_applied and any(row["flagged"] for row in line_rows):
            notices.append("已标记原始工频污染，未应用陷波，残余工频未评估。")
    elif good and threshold:
        notices.append("记录过短或工频邻带超出可测范围，无法量化工频污染。")
    good = [index for index in good if index not in excluded]
    if not good:
        notices.append("没有通过质控的 EEG 通道。")
    if good and config.bandpass:
        apply_filter(
            signal.butter(
                4, config.bandpass, btype="bandpass", fs=eeg.sfreq, output="sos"
            )
        )
    restored = []
    if excluded and good and config.bad_channel_policy == "interpolate":
        try:
            restored = _interpolate(eeg, data, good, list(excluded))
        except (ClinicalError, RuntimeError, ValueError, np.linalg.LinAlgError):
            notices.append("坏道缺少可靠的空间插值条件，保留排除记录。")
        if set(restored) != set(excluded):
            notices.append("部分或全部坏道未达到插值条件。")
    keep = sorted(good + restored)
    reference = eeg.reference
    if config.reference == "car":
        if len(good) < 2:
            raise ClinicalError("平均参考至少需要两个未插值的有效 EEG 通道")
        data[keep] -= data[good].mean(axis=0)
        reference = "CAR（仅用未插值有效 EEG 估计参考）"
    elif config.reference == "mastoid":
        names = [name.upper() for name in config.mastoids]
        good_names = [eeg.channels[index] for index in good]
        if any(name not in good_names for name in names):
            raise ClinicalError("双侧乳突重参考需要两个均通过质控的指定乳突通道")
        data[keep] -= data[[eeg.channels.index(name) for name in names]].mean(axis=0)
        reference = "双侧乳突 " + " / ".join(names)
    eog = [index for index, kind in enumerate(eeg.channel_types) if kind == "eog"]
    columns = keep + eog
    channel_rows = [
        {
            "channel": eeg.channels[index],
            "action": "interpolated" if index in restored else "excluded",
            "reason": reason,
        }
        for index, reason in excluded.items()
    ]
    updated = replace(
        eeg,
        data_uv=data[columns],
        channels=tuple(eeg.channels[i] for i in columns),
        channel_types=tuple(eeg.channel_types[i] for i in columns),
        reference=reference,
    )
    return updated, {
        "raw_signal_quality": [
            {"channel": eeg.channels[index], **_raw_channel_quality(eeg.data_uv[index])}
            for index in original
        ],
        "raw_channels": len(original),
        "retained_channels": len(keep),
        "interpolated_channels": len(restored),
        "raw_duration_s": eeg.duration,
        **({"source_blocks": len(spans)} if eeg.sample_breaks else {}),
        "channel_actions": channel_rows,
        "line_noise": {
            "frequency_hz": hz,
            "threshold": threshold,
            "notch_applied": notch_applied,
            "channels": line_rows,
        },
        "warnings": notices,
        "config": config.model_dump(mode="json"),
        "reference": reference,
    }


def _refine_peak(values, channel, start, sfreq, threshold):
    width = max(1, round(sfreq))
    starts = range(0, len(values), width)
    offset, peak = max(
        ((i, float(np.ptp(values[i : i + width]))) for i in starts),
        key=lambda pair: pair[1],
    )
    return {
        "channel": channel,
        "start_s": (start + offset) / sfreq,
        "end_s": (start + min(offset + width, len(values))) / sfreq,
        "peak_to_peak_uv": peak,
        "over_threshold": peak > threshold,
    }


def audit_epochs(eeg, plan, config, channel_audit, *, analysis_channels=None):
    eog = [i for i, kind in enumerate(eeg.channel_types) if kind == "eog"]
    channels = [i for i, kind in enumerate(eeg.channel_types) if kind == "eeg"]
    requested = set(analysis_channels or ())
    focused = [index for index in channels if eeg.channels[index] in requested]
    scoped = config.artifact_scope == "analysis_channels" and bool(focused) and len(focused) < len(channels)
    tested = focused if scoped else channels
    tested_positions = [channels.index(index) for index in tested]
    all_excluded = list(plan.rejected)
    retained = []
    off_target = []
    annotations = [
        item for item in eeg.events if item.label.upper().startswith(("BAD", "EDGE"))
    ]
    for segment in plan.segments:
        start, stop = segment.bounds
        reason = None
        refinement = None
        for mark in annotations:
            begin = round(mark.onset_s * eeg.sfreq)
            end = begin + max(1, round(mark.duration_s * eeg.sfreq))
            if max(start, begin) < min(stop, end):
                reason = f"与坏段注释 {mark.label} 重叠"
                break
        if not reason and not channels:
            reason = "没有有效的 EEG 通道"
        for indexes, threshold, label in (
            (eog, config.eog_peak_to_peak_uv, "眼电伪迹"),
            (channels, config.artifact_peak_to_peak_uv, "EEG 幅值伪迹"),
        ):
            if reason or not indexes:
                continue
            local = eeg.data_uv[indexes, start:stop]
            invalid = np.argwhere(~np.all(np.isfinite(local), axis=1)).ravel()
            if invalid.size:
                reason = f"{eeg.channels[indexes[invalid[0]]]} 含非有限值"
                continue
            if threshold is None:
                continue
            amplitudes = np.ptp(local, axis=1)
            spatial = scoped and indexes is channels
            exceeded = np.flatnonzero(amplitudes > threshold)
            broad = spatial and 2 * len(exceeded) >= len(channels)
            positions = tested_positions if spatial and not broad else list(range(len(indexes)))
            index = positions[int(np.argmax(amplitudes[positions]))]
            if amplitudes[index] > threshold:
                channel = eeg.channels[indexes[index]]
                reason = f"{channel} {label}峰峰值 {amplitudes[index]:.1f} µV > {threshold:g} µV"
                if broad:
                    reason += f"。广泛污染，{len(exceeded)}/{len(channels)} 个 EEG 导联超阈。"
                if stop - start > round(eeg.sfreq):
                    refinement = _refine_peak(
                        local[index], channel, start, eeg.sfreq, threshold
                    )
            elif spatial and len(exceeded):
                off_target.append({
                    "trial": segment.id,
                    "start_s": start / eeg.sfreq, "end_s": stop / eeg.sfreq,
                    "channels": [
                        {"channel": eeg.channels[channels[i]], "peak_to_peak_uv": float(amplitudes[i])}
                        for i in exceeded
                    ],
                })
        if reason:
            all_excluded.append(
                {
                    "trial": segment.id,
                    "label": segment.label,
                    "condition": segment.condition,
                    "reason": reason,
                    "start_s": start / eeg.sfreq,
                    "end_s": stop / eeg.sfreq,
                    **({"refinement": refinement} if refinement is not None else {}),
                }
            )
        else:
            retained.append(segment)
    notices = [*channel_audit["warnings"], *plan.warnings]
    if len(retained) < plan.config.min_valid_trials:
        notices.append(
            f"质控后仅保留 {len(retained)} 段，低于最低有效数 {plan.config.min_valid_trials}。"
        )
    return retained, {
        **channel_audit,
        "raw_trials": len(plan.segments) + len(plan.rejected),
        "retained_trials": len(retained),
        "retained_duration_s": unique_samples(retained) / eeg.sfreq,
        "candidate_duration_s": unique_samples(plan.segments) / eeg.sfreq,
        "trial_exclusions": all_excluded,
        "artifact_audit": {
            "scope": "analysis_channels" if scoped else "all_eeg",
            "tested_eeg_channels": [eeg.channels[index] for index in tested],
            "eog_channels": [eeg.channels[index] for index in eog],
            "threshold_uv": config.artifact_peak_to_peak_uv,
            "widespread_fraction": 0.5 if scoped else None,
            "retained_with_off_target_artifact": off_target,
        },
        "condition_counts": condition_counts(retained),
        "warnings": notices,
        "min_valid_trials": plan.config.min_valid_trials,
    }
