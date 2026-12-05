"""Store and read bounded, peak-preserving waveform previews for a completed run."""

from math import ceil
from uuid import uuid4

import numpy as np

from .contracts import ClinicalError

# Independent of the sampling rate and recording duration. The analysis continues
# to use its original sample grid, and only the display data is aggregated.
MAX_RECORD_BINS = 24_000
MAX_VIEW_BINS = 850


def _envelope(values, starts):
    finite = np.where(np.isfinite(values), values, np.nan)
    return np.stack(
        (np.fmin.reduceat(finite, starts), np.fmax.reduceat(finite, starts))
    )


def write_waveforms(path, raw, prepared):
    samples = raw.data_uv.shape[-1]
    stride = max(1, ceil(samples / MAX_RECORD_BINS))
    starts = np.arange(0, samples, stride)
    indexes = {channel: i for i, channel in enumerate(prepared.channels)}
    arrays = {
        "channels": np.asarray(raw.channels),
        "samples": np.asarray(samples),
        "stride": np.asarray(stride),
        "sfreq": np.asarray(raw.sfreq),
    }
    for i, channel in enumerate(raw.channels):
        arrays[f"raw_{i}"] = _envelope(raw.data_uv[i], starts).astype(np.float32)
        if channel in indexes:
            arrays[f"processed_{i}"] = _envelope(
                prepared.data_uv[indexes[channel]], starts
            ).astype(np.float32)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return {"channels": list(raw.channels), "duration_s": raw.duration}


def read_waveforms(path, channel, start_s, span_s):
    with np.load(path, allow_pickle=False) as data:
        channels = data["channels"].tolist()
        if channel not in channels:
            raise ClinicalError("当前记录没有该导联的波形预览。")
        index = channels.index(channel)
        samples, stride, sfreq = (
            data[key].item() for key in ("samples", "stride", "sfreq")
        )
        total = samples / sfreq
        if start_s >= total:
            raise ClinicalError("波形起点超出记录范围。")
        start = int(start_s * sfreq) // stride
        stop = min(ceil(samples / stride), ceil((start_s + span_s) * sfreq / stride))
        group = max(1, ceil((stop - start) / MAX_VIEW_BINS))
        starts = np.arange(0, stop - start, group)
        left = (start + starts) * stride
        right = np.minimum(
            samples, np.minimum((start + starts + group) * stride, stop * stride)
        )

        def bounds(key):
            if key not in data:
                return None
            low, high = data[key][:, start:stop]
            limits = np.column_stack(
                (np.fmin.reduceat(low, starts), np.fmax.reduceat(high, starts))
            )
            return np.where(np.isfinite(limits), limits, None).tolist()

        return {
            "channel": channel,
            "start_s": start * stride / sfreq,
            "end_s": min(total, stop * stride / sfreq),
            "time_s": ((left + right) / (2 * sfreq)).tolist(),
            "raw": bounds(f"raw_{index}"),
            "processed": bounds(f"processed_{index}"),
        }
