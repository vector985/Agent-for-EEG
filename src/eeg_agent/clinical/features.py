"""Declared feature implementations on QC-qualified EEG segments."""

from collections import defaultdict

import mne
import numpy as np
from scipy import integrate, signal

from .contracts import ClinicalError
from .protocol import unique_samples

BANDS = {
    "Delta": (1, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30),
    "Low-Gamma": (30, 45),
}
DENOMINATOR = (1, 45)


def _groups(segments):
    result = defaultdict(list)
    for item in segments:
        result[item.condition].append(item)
    if not result:
        raise ClinicalError("没有通过质控的有效信号片段")
    return result


def _channels(eeg, requested):
    eeg_names = [
        name for name, kind in zip(eeg.channels, eeg.channel_types) if kind == "eeg"
    ]
    wanted = [name.upper() for name in requested] or eeg_names
    keep = list(dict.fromkeys(name for name in wanted if name in eeg_names))
    if not keep:
        raise ClinicalError("所需 EEG 通道均不存在或未通过质控")
    missing = list(dict.fromkeys(name for name in wanted if name not in eeg_names))
    notes = ["所选通道未参与： " + "、".join(missing)] if missing else []
    return keep, [eeg.channels.index(name) for name in keep], notes


def _pairs(eeg, requested, symmetric=False):
    available = {
        name for name, kind in zip(eeg.channels, eeg.channel_types) if kind == "eeg"
    }
    pairs = []
    missing = []
    for left, right in requested:
        left, right = left.upper(), right.upper()
        if left == right:
            raise ClinicalError("功能连接与侧化计算需要两个不同的通道")
        if symmetric and (
            not left[-1:].isdigit()
            or not right[-1:].isdigit()
            or left[:-1] != right[:-1]
            or int(left[-1]) % 2 != 1
            or int(right[-1]) != int(left[-1]) + 1
        ):
            raise ClinicalError("请按左、右顺序指定同区域对称导联，例如 C3–C4")
        if left not in available or right not in available:
            missing.append(f"{left}–{right}")
        elif (left, right) not in pairs:
            pairs.append((left, right))
    if not pairs:
        raise ClinicalError("当前记录没有达到要求的通道配对")
    return pairs, ["缺少导联配对： " + "、".join(missing)] if missing else []


def _integral(freq, values, band):
    low, high = band
    if freq[0] > low or freq[-1] < high or not np.any((freq >= low) & (freq <= high)):
        return None
    interior = (freq > low) & (freq < high)
    coordinates = np.r_[low, freq[interior], high]
    powers = np.r_[
        np.interp(low, freq, values), values[interior], np.interp(high, freq, values)
    ]
    return float(integrate.trapezoid(powers, x=coordinates))


def _welch(eeg, segments, picks, seconds):
    length = min(
        round(seconds * eeg.sfreq), *(item.stop - item.start for item in segments)
    )
    if length < max(8, round(eeg.sfreq / 2)):
        raise ClinicalError("片段短于 0.5 秒，无法可靠计算 Welch 功率谱")
    total = None
    for item in segments:
        freq, power = signal.welch(
            eeg.data_uv[picks, item.start : item.stop],
            fs=eeg.sfreq,
            nperseg=length,
            noverlap=length // 2,
            axis=-1,
        )
        total = power if total is None else total + power
    return freq, total / len(segments)


def _row(metric, condition, channel, value, unit, band=None):
    return {
        "metric": metric,
        "condition": condition,
        "channel": channel,
        "band": band,
        "value": float(value),
        "unit": unit,
    }


def _result(rows, charts=None, warnings=None, method=None):
    if not rows:
        raise ClinicalError("配置区间或有效数据无法产生可报告的指标")
    return {
        "rows": rows,
        "charts": charts or [],
        "warnings": warnings or [],
        "method": method or {},
    }


def compute_psd(eeg, segments, protocol, config):
    names, picks, notes = _channels(eeg, config.channels)
    rows, charts = [], []
    for condition, group in _groups(segments).items():
        freq, spectrum = _welch(eeg, group, picks, config.welch_seconds)
        shown = freq <= min(eeg.sfreq / 2, 60)
        charts.append(
            {
                "kind": "line",
                "title": f"Welch PSD · {condition}",
                "x": freq[shown].tolist(),
                "x_unit": "Hz",
                "y_unit": "dB re 1 µV²/Hz",
                "series": [
                    {
                        "label": name,
                        "values": (
                            10 * np.log10(np.maximum(psd[shown], 1e-16))
                        ).tolist(),
                    }
                    for name, psd in zip(names[:12], spectrum[:12])
                ],
            }
        )
        for name, psd in zip(names, spectrum):
            denominator = _integral(freq, psd, DENOMINATOR)
            for band in dict.fromkeys(config.bands):
                absolute = _integral(freq, psd, BANDS[band])
                if absolute is not None:
                    rows.append(
                        _row("absolute_power", condition, name, absolute, "µV²", band)
                    )
                    if denominator and denominator > 0:
                        rows.append(
                            _row(
                                "relative_power",
                                condition,
                                name,
                                absolute / denominator,
                                "ratio",
                                band,
                            )
                        )
    if not any(row["metric"] == "relative_power" for row in rows):
        notes.append("实际频率覆盖或分母不足，未生成 1–45 Hz 相对功率。")
    return _result(
        rows,
        charts,
        notes,
        {
            "algorithm": "Welch、Hann、50% 重叠、同条件片段等权平均",
            "bands_hz": BANDS,
            "relative_denominator_hz": DENOMINATOR,
        },
    )


def _event_groups(eeg, segments, protocol):
    if protocol.mode == "resting":
        raise ClinicalError("当前为静息态分段，缺少任务事件对齐与可比较的基准窗")
    if (
        protocol.mode != "event_locked"
        or not eeg.events
        or not protocol.baseline_window
    ):
        raise ClinicalError("需要实际事件、事件对齐切窗及明确基准窗")
    groups = _groups(segments)
    qualified = {
        key: rows
        for key, rows in groups.items()
        if len(rows) >= protocol.min_valid_trials
        and all(row.baseline and row.anchor is not None for row in rows)
    }
    if not qualified:
        raise ClinicalError(
            f"各条件的有效事件试次均不足 {protocol.min_valid_trials}，或基准窗无效"
        )
    notices = [
        f"条件 {key} 未达到有效试次下限，已排除。"
        for key in groups
        if key not in qualified
    ]
    return qualified, notices


def compute_erp(eeg, segments, protocol, config):
    groups, notes = _event_groups(eeg, segments, protocol)
    names, picks, channel_notes = _channels(eeg, config.channels)
    charts, rows = [], []
    for condition, group in groups.items():
        first = group[0]
        relative = (
            np.arange(first.stop - first.start) + first.start - first.anchor
        ) / eeg.sfreq
        waveform = np.zeros((len(picks), relative.size))
        for item in group:
            baseline = eeg.data_uv[picks, item.baseline[0] : item.baseline[1]].mean(
                axis=-1, keepdims=True
            )
            waveform += eeg.data_uv[picks, item.start : item.stop] - baseline
        waveform /= len(group)
        stride = max(1, relative.size // 800)
        charts.append(
            {
                "kind": "line",
                "title": f"ERP · {condition} · {len(group)} trials",
                "x": (relative[::stride] * 1000).tolist(),
                "x_unit": "ms",
                "y_unit": "µV",
                "series": [
                    {"label": name, "values": line[::stride].tolist()}
                    for name, line in zip(names[:12], waveform[:12])
                ],
            }
        )
        if len(names) >= 2:
            # Adapted from CogEEGAgent src/tools/erp.py (MIT). The input here
            # is in µV and covers the selected leads, with no spatial centering.
            rms = np.sqrt((waveform ** 2).mean(axis=0))
            peak = int(np.argmax(rms))
            display = np.union1d(np.arange(0, relative.size, stride), [peak])
            charts.append({
                "kind": "line",
                "title": f"ERP 导联间均方根 · {condition} · 峰值 {rms[peak]:.2f} µV（{relative[peak] * 1000:.1f} ms）",
                "x": (relative[display] * 1000).tolist(), "x_unit": "ms", "y_unit": "µV",
                "series": [{"label": "RMS · " + " / ".join(names), "values": rms[display].tolist()}],
            })
        for name, line in zip(names, waveform):
            scores = (
                line
                if config.peak == "positive"
                else -line
                if config.peak == "negative"
                else np.abs(line)
            )
            index = int(np.argmax(scores))
            rows.append(_row("peak_amplitude_uv", condition, name, line[index], "µV"))
            rows.append(
                _row("peak_latency_ms", condition, name, relative[index] * 1e3, "ms")
            )
    return _result(
        rows,
        charts,
        notes + channel_notes,
        {"peak": config.peak, "baseline": "逐试次按通道减去基准均值"},
    )


def _timefreq_transform(eeg, data, config):
    if config.method == "stft":
        size = round(config.stft_seconds * eeg.sfreq)
        if size < 8 or size > data.shape[-1]:
            raise ClinicalError("STFT 窗长超出有效切窗")
        f, t, transform = signal.stft(
            data,
            fs=eeg.sfreq,
            nperseg=size,
            noverlap=size * 3 // 4,
            axis=-1,
            boundary=None,
            padded=False,
        )
        keep = (f >= 1) & (f <= 45)
        return (
            f[keep],
            t,
            np.abs(transform[:, keep]) ** 2,
            np.full(np.count_nonzero(keep), size / (2 * eeg.sfreq)),
        )
    freq = np.arange(2.0, min(46.0, eeg.sfreq / 2))
    sigma = config.morlet_cycles / (2 * np.pi * freq)
    keep = 10 * sigma < data.shape[-1] / eeg.sfreq
    freq, sigma = freq[keep], sigma[keep]
    if not freq.size:
        raise ClinicalError("事件切窗短于可计算的 Morlet 小波")
    stride = max(1, round(eeg.sfreq / 96))
    try:
        power = mne.time_frequency.tfr_array_morlet(
            data[None],
            eeg.sfreq,
            freq,
            config.morlet_cycles,
            zero_mean=True,
            decim=stride,
            output="power",
            n_jobs=1,
            verbose="ERROR",
        )[0]
    except ValueError as exc:
        raise ClinicalError("Morlet 参数与实际事件窗不兼容") from exc
    return freq, np.arange(power.shape[-1]) * stride / eeg.sfreq, power, 5 * sigma


def compute_timefreq_erd_ers(eeg, segments, protocol, config):
    groups, notes = _event_groups(eeg, segments, protocol)
    names, picks, channel_notes = _channels(eeg, config.channels)
    if protocol.analysis_window[0] < protocol.baseline_window[1]:
        raise ClinicalError("ERD/ERS 分析窗和基准窗需要分开")
    rows, charts = [], []
    for condition, group in groups.items():
        first = group[0]
        start, stop = first.bounds
        if (stop - start) / eeg.sfreq > 30:
            raise ClinicalError("时频分析的单试次总跨度上限为 30 秒")
        accumulator = None
        for item in group:
            begin, end = item.bounds
            freq, t, power, support = _timefreq_transform(
                eeg, eeg.data_uv[picks, begin:end], config
            )
            accumulator = power if accumulator is None else accumulator + power
        if not freq.size:
            continue
        t += (start - first.anchor) / eeg.sfreq
        base_start, base_stop = ((i - first.anchor) / eeg.sfreq for i in first.baseline)
        analysis_start, analysis_stop = (
            (i - first.anchor) / eeg.sfreq for i in first.analysis
        )
        left, right = t[None, :] - support[:, None], t[None, :] + support[:, None]
        epsilon = 1e-9
        baseline = (left >= base_start - epsilon) & (right <= base_stop + epsilon)
        analysis = (left >= analysis_start - epsilon) & (
            right <= analysis_stop + epsilon
        )
        mean = accumulator / len(group)
        counts = baseline.sum(axis=1)
        base = np.sum(mean * baseline[None], axis=-1) / np.maximum(counts, 1)[None]
        normalization = np.full_like(mean, np.nan)
        np.divide(
            mean,
            base[:, :, None],
            out=normalization,
            where=(base[:, :, None] > 1e-16) & (counts[None, :, None] > 0),
        )
        percent = (normalization - 1) * 100
        percent[~np.broadcast_to(analysis, percent.shape)] = np.nan
        for name, matrix in zip(names, percent):
            for band in dict.fromkeys(config.bands):
                low, high = BANDS[band]
                section = matrix[(freq >= low) & (freq < high)]
                finite = section[np.isfinite(section)]
                if finite.size:
                    rows.append(
                        _row(
                            "erd_ers_percent", condition, name, finite.mean(), "%", band
                        )
                    )
            time_keep = (t >= analysis_start - epsilon) & (t < analysis_stop + epsilon)
            visible = matrix[:, time_keep]
            if np.isfinite(visible).any() and len(charts) < 24:
                charts.append(
                    {
                        "kind": "heatmap",
                        "title": f"ERD/ERS · {name} · {condition}",
                        "x": t[time_keep].tolist(),
                        "y": freq.tolist(),
                        "x_unit": "s",
                        "y_unit": "Hz",
                        "unit": "%",
                        "values": [
                            [float(x) if np.isfinite(x) else None for x in row]
                            for row in visible
                        ],
                    }
                )
    if not rows:
        raise ClinicalError(
            "当前频段没有完整落在基准窗和分析窗内的时频估计。请调整窗长或小波周期。"
        )
    if any(chart["kind"] == "heatmap" for chart in charts):
        notes.append("时频图中留白表示窗口支持超出规定区间或基准功率失效。")
    return _result(
        rows,
        charts,
        notes + channel_notes,
        {
            "method": config.method,
            "normalization": "(power - baseline) / baseline × 100；负值 ERD，正值 ERS",
            "time_frequency_parameters": config.model_dump(mode="json"),
            "averaging": "同条件试次功率等权平均后按频点基准归一化",
            "bands_hz": BANDS,
        },
    )


def _nonoverlapping_blocks(group, block):
    blocks = []
    previous = 0
    for item in sorted(group, key=lambda row: row.start):
        start = max(item.start, previous)
        for index in range(start, item.stop - block + 1, block):
            blocks.append(index)
            previous = index + block
    return blocks


def compute_connectivity(eeg, segments, protocol, config):
    pairs, notes = _pairs(eeg, config.pairs)
    rows = []
    block = round(config.block_seconds * eeg.sfreq)
    freq = np.fft.rfftfreq(block, 1 / eeg.sfreq)
    window = signal.windows.hann(block, sym=False)
    for condition, group in _groups(segments).items():
        starts = _nonoverlapping_blocks(group, block)
        if (
            unique_samples(group) / eeg.sfreq < config.min_seconds
            or len(starts) < config.min_blocks
        ):
            notes.append(
                f"条件 {condition} 未达到 {config.min_seconds:g} 秒和 {config.min_blocks} 个不重叠区块的要求。"
            )
            continue
        for left, right in pairs:
            indexes = [eeg.channels.index(name) for name in (left, right)]
            values = np.stack(
                [eeg.data_uv[indexes, start : start + block] for start in starts]
            )
            xy = np.fft.rfft(
                signal.detrend(values, type="constant", axis=-1) * window, axis=-1
            )
            cross = np.conj(xy[:, 0]) * xy[:, 1]
            if config.method == "coherence":
                numerator = np.abs(cross.mean(axis=0)) ** 2
                denominator = np.mean(np.abs(xy[:, 0]) ** 2, axis=0) * np.mean(
                    np.abs(xy[:, 1]) ** 2, axis=0
                )
            elif config.method == "plv":
                magnitude = np.abs(cross)
                phase = np.divide(
                    cross, magnitude, out=np.zeros_like(cross), where=magnitude > 0
                )
                numerator = np.abs(np.sum(phase, axis=0))
                denominator = np.sum(magnitude > 0, axis=0)
            else:
                imaginary = np.imag(cross)
                numerator, denominator = (
                    np.abs(imaginary.sum(axis=0)),
                    np.abs(imaginary).sum(axis=0),
                )
            estimate = np.clip(
                np.divide(
                    numerator,
                    denominator,
                    out=np.full_like(numerator, np.nan, dtype=float),
                    where=denominator > 0,
                ),
                0,
                1,
            )
            for band in dict.fromkeys(config.bands):
                low, high = BANDS[band]
                valid = estimate[(freq >= low) & (freq < high) & np.isfinite(estimate)]
                if valid.size and freq[-1] >= high:
                    rows.append(
                        _row(
                            config.method,
                            condition,
                            f"{left}–{right}",
                            valid.mean(),
                            "ratio",
                            band,
                        )
                    )
    if not rows:
        raise ClinicalError("没有满足最小时长、独立区块数及频带条件的功能连接结果")
    return _result(
        rows,
        warnings=notes,
        method={
            "method": config.method,
            "estimator": "不重叠 Hann 区块、逐频点估计后在频带内均值",
        },
    )


def compute_lateralization(eeg, segments, protocol, config):
    pairs, notes = _pairs(eeg, config.pairs, symmetric=True)
    rows = []
    for condition, group in _groups(segments).items():
        for left, right in pairs:
            freq, (l_psd, r_psd) = _welch(
                eeg, group, [eeg.channels.index(left), eeg.channels.index(right)], 2
            )
            for band in dict.fromkeys(config.bands):
                low, high = BANDS[band]
                if config.method == "bsi":
                    denominator = l_psd + r_psd
                    selected = (freq >= low) & (freq < high) & (denominator > 0)
                    if not selected.any() or freq[-1] < high:
                        continue
                    value = np.mean(
                        np.abs(l_psd[selected] - r_psd[selected])
                        / denominator[selected]
                    )
                else:
                    l_power, r_power = (
                        _integral(freq, l_psd, (low, high)),
                        _integral(freq, r_psd, (low, high)),
                    )
                    if l_power is None or r_power is None or l_power + r_power <= 0:
                        continue
                    value = (l_power - r_power) / (l_power + r_power)
                rows.append(
                    _row(
                        config.method,
                        condition,
                        f"{left}–{right}",
                        value,
                        "ratio",
                        band,
                    )
                )
    return _result(
        rows,
        warnings=notes,
        method={
            "method": config.method,
            "direction": "左减右；正 LI 表示左侧频带功率更高",
            "bsi": "逐频点 abs(L-R)/(L+R) 后取频带平均",
            "li": "频带积分后 (L-R)/(L+R)",
        },
    )


FEATURE_TOOLS = {
    tool.__name__: tool
    for tool in (
        compute_psd,
        compute_erp,
        compute_timefreq_erd_ers,
        compute_connectivity,
        compute_lateralization,
    )
}
