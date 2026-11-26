"""EEG tools. Raw samples use volts and power spectra use V²/Hz."""

import csv
import json
import warnings
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy import integrate as quadrature
from scipy import signal


class EEGError(Exception):
    def __init__(self, code, message, field=None, allowed=None):
        super().__init__(message)
        self.info = {
            "code": code,
            "message": message,
            "field": field,
            "allowed": allowed,
        }


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class Import(Params):
    montage: str | None = None
    non_eeg: dict[str, str] = Field(default_factory=dict)


class Input(Params):
    source: str = Field(
        min_length=1, description="Artifact ID from an earlier tool observation"
    )


class Crop(Input):
    start: float = Field(ge=0)
    stop: float = Field(gt=0)


class Select(Input):
    channels: list[str] = Field(min_length=1)


class Notch(Input):
    hz: float = Field(default=50, gt=0)
    quality: float = Field(default=30, gt=0)


class Bandpass(Input):
    low: float = Field(gt=0)
    high: float = Field(gt=0)
    order: int = Field(default=4, ge=1, le=10)


class Reference(Input):
    channels: list[str] | None = Field(
        default=None, description="Null selects the average of all good EEG channels"
    )


class Resample(Input):
    hz: float = Field(gt=0, le=10000)


class Window(Input):
    seconds: float = Field(default=2, gt=0)
    overlap: float = Field(default=0.5, ge=0, lt=1)


class Bandpower(Input):
    low: float = Field(default=8, ge=0)
    high: float = Field(default=13, gt=0)
    relative: list[float] | None = Field(default=None, min_length=2, max_length=2)


class Epoch(Input):
    annotations: list[str] = Field(min_length=1)
    tmin: float
    tmax: float
    baseline: list[float] | None = Field(default=None, min_length=2, max_length=2)


class ERP(Input):
    conditions: list[str] = Field(
        min_length=1,
        max_length=2,
        description="Exact annotation labels. With two, subtract the second from the first",
    )


class Plot(Input):
    kind: Literal[
        "bar", "spectrum", "waveform", "time_frequency", "topography", "erp_waveform"
    ] = "bar"
    channel: str | None = None


def _names(raw):
    return [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True, exclude="bads")]


def details(raw):
    return {
        "sfreq": float(raw.info["sfreq"]),
        "samples": int(raw.n_times),
        "duration": float(raw.n_times / raw.info["sfreq"]),
        "channels": _names(raw),
        "channel_types": dict(zip(raw.ch_names, raw.get_channel_types())),
        "annotation_count": len(raw.annotations),
        "bads": list(raw.info["bads"]),
    }


def _header_rates(path):
    with path.open("rb") as stream:
        header = stream.read(256)
        duration = float(header[244:252])
        count = int(header[252:256])
        fields = stream.read(256 * count)
    return {
        fields[i * 16 : (i + 1) * 16].decode("latin1").strip(): int(
            fields[count * 216 + i * 8 : count * 216 + (i + 1) * 8]
        )
        / duration
        for i in range(count)
    }


def _save_raw(raw, folder, **metadata):
    raw.save(
        folder / "recording_raw.fif",
        fmt="double",
        split_size="2GB",
        overwrite=False,
        verbose="ERROR",
    )
    return {**details(raw), **metadata}


def import_recording(p, source, folder):
    rates = _header_rates(source)
    reader = {".bdf": mne.io.read_raw_bdf, ".edf": mne.io.read_raw_edf}[
        source.suffix.lower()
    ]
    with warnings.catch_warnings(record=True) as captured:
        raw = reader(source, preload=True, infer_types=True, verbose="WARNING")
        mapping = {
            name: "misc"
            for name, kind in zip(raw.ch_names, raw.get_channel_types())
            if kind == "eeg"
            and name.lower().startswith(("exg", "aux", "resp", "gsr", "temp"))
        }
        mapping.update(p.non_eeg)
        if set(mapping).difference(raw.ch_names):
            raise EEGError(
                "missing_channel",
                "A channel type mapping names an absent channel",
                "non_eeg",
                raw.ch_names,
            )
        raw.set_channel_types(mapping, verbose="ERROR")
        if p.montage:
            raw.set_montage(
                p.montage, match_case=False, on_missing="ignore", verbose="ERROR"
            )
    source_rates = {
        name: rate
        for name, rate in rates.items()
        if not name.lower().endswith("annotations")
    }
    policy = (
        "MNE preloaded and aligned mixed rates to a common sampling grid"
        if len(set(source_rates.values())) > 1
        else "native sampling grid"
    )
    notes = [str(item.message) for item in captured]
    date = raw.info["meas_date"]
    if date and not -2147483648 <= date.timestamp() <= 2147483647:
        raw.set_meas_date(None)
        notes.append(
            "EDF/BDF clock date is outside FIF's signed 32-bit range; relative samples and annotations are preserved."
        )
    return _save_raw(
        raw,
        folder,
        source_sampling_hz=source_rates,
        sampling_policy=policy,
        start_seconds=0.0,
        warnings=notes,
    )


def inspect_recording(p, source, folder):
    metadata = details(_raw(source, preload=False))
    (folder / "inspection.json").write_text(
        json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
    )
    return metadata


def _raw(source, preload=True):
    return mne.io.read_raw_fif(
        source / "recording_raw.fif", preload=preload, verbose="ERROR"
    )


def _check_channels(raw, channels):
    available = _names(raw)
    if (
        not channels
        or len(set(channels)) != len(channels)
        or set(channels).difference(available)
    ):
        raise EEGError(
            "missing_channel",
            "Select unique available good EEG channels",
            "channels",
            available,
        )
    return channels


def crop(p, source, folder):
    raw = _raw(source)
    fs = raw.info["sfreq"]
    duration = raw.n_times / fs
    first, stop = round(p.start * fs), round(p.stop * fs)
    if not (p.start < p.stop <= duration and 0 <= first < stop <= raw.n_times):
        raise EEGError(
            "time_range",
            "Crop must contain samples within the recording",
            "stop",
            [0, duration],
        )
    raw.crop(first / fs, (stop - 1) / fs)
    return _save_raw(raw, folder, crop_seconds=[first / fs, stop / fs])


def select(p, source, folder):
    raw = _raw(source)
    raw.pick(_check_channels(raw, p.channels), verbose="ERROR")
    return _save_raw(raw, folder)


def _filter(raw, sos, folder):
    picks = _check_channels(raw, _names(raw))
    original = raw.get_data(picks=picks)
    try:
        filtered = signal.sosfiltfilt(sos, original, axis=-1)
    except ValueError as exc:
        raise EEGError(
            "short_window", "Recording is too short for zero-phase filter padding"
        ) from exc
    raw.apply_function(
        lambda _: filtered, picks=picks, channel_wise=False, verbose="ERROR"
    )
    return _save_raw(raw, folder, sos=sos.tolist(), method="zero-phase SOS")


def notch(p, source, folder):
    raw = _raw(source)
    fs = raw.info["sfreq"]
    if p.hz >= fs / 2:
        raise EEGError(
            "nyquist",
            "Notch frequency must be strictly below Nyquist",
            "hz",
            {"exclusive_max": fs / 2},
        )
    b, a = signal.iirnotch(p.hz, p.quality, fs)
    return _filter(raw, signal.tf2sos(b, a), folder)


def bandpass(p, source, folder):
    raw = _raw(source)
    fs = raw.info["sfreq"]
    if not p.low < p.high < fs / 2:
        raise EEGError(
            "nyquist",
            "Band edges must increase and lie strictly below Nyquist",
            "high",
            {"exclusive_max": fs / 2},
        )
    return _filter(
        raw,
        signal.butter(p.order, [p.low, p.high], "bandpass", fs=fs, output="sos"),
        folder,
    )


def rereference(p, source, folder):
    raw = _raw(source)
    refs = _check_channels(raw, _names(raw) if p.channels is None else p.channels)
    raw.set_eeg_reference(ref_channels=refs, verbose="ERROR")
    return _save_raw(raw, folder, reference_channels=refs)


def resample(p, source, folder):
    raw = _raw(source)
    if raw.n_times * p.hz / raw.info["sfreq"] < 2:
        raise EEGError(
            "short_window", "Resampling would yield fewer than two samples", "hz"
        )
    raw.resample(p.hz, method="polyphase", verbose="ERROR")
    return _save_raw(raw, folder, method="polyphase")


def _window(p, raw):
    fs = raw.info["sfreq"]
    count = round(p.seconds * fs)
    if not 4 <= count <= raw.n_times:
        raise EEGError(
            "short_window",
            "Window must fit the recording and contain at least four samples",
            "seconds",
            [4 / fs, raw.n_times / fs],
        )
    return fs, count, min(round(count * p.overlap), count - 1)


def _get_eeg(raw):
    names = _check_channels(raw, _names(raw))
    return names, raw.get_data(picks=names)


def welch(p, source, folder):
    raw = _raw(source)
    fs, count, overlap = _window(p, raw)
    channels, data = _get_eeg(raw)
    freq, density = signal.welch(
        data,
        fs,
        window="hann",
        nperseg=count,
        noverlap=overlap,
        nfft=count,
        detrend="constant",
        scaling="density",
        average="mean",
        axis=-1,
    )
    np.savez_compressed(
        folder / "psd.npz", freq=freq, density=density, channels=channels
    )
    return {
        "channels": channels,
        "sfreq": fs,
        "nperseg": count,
        "noverlap": overlap,
        "nfft": count,
        "window": "periodic Hann",
        "detrend": "constant",
        "average": "mean",
        "units": "V²/Hz",
        "resolution_hz": fs / count,
        "peak_hz": freq[np.argmax(density, axis=1)].tolist(),
        "positions": {
            name: [
                float(x) for x in raw.info["chs"][raw.ch_names.index(name)]["loc"][:3]
            ]
            for name in channels
            if np.isfinite(raw.info["chs"][raw.ch_names.index(name)]["loc"][:3]).all()
        },
    }


def integrate(freq, density, low, high):
    if not freq[0] <= low < high <= freq[-1]:
        raise EEGError(
            "frequency_range",
            "Band must be covered by the PSD grid",
            "band",
            [float(freq[0]), float(freq[-1])],
        )
    if high - low < freq[1] - freq[0] - 1e-12:
        raise EEGError(
            "frequency_resolution",
            "Band must span at least one PSD frequency bin",
            "band",
        )
    inner = (freq > low) & (freq < high)
    x = np.r_[low, freq[inner], high]
    return np.array(
        [
            quadrature.trapezoid(
                np.r_[
                    np.interp(low, freq, row), row[inner], np.interp(high, freq, row)
                ],
                x,
            )
            for row in density
        ]
    )


def bandpower(p, source, folder):
    with np.load(source / "psd.npz") as spec:
        freq, density, names = spec["freq"], spec["density"], spec["channels"].tolist()
    power = integrate(freq, density, p.low, p.high)
    unit = "µV²"
    if p.relative is not None:
        if not p.relative[0] <= p.low < p.high <= p.relative[1]:
            raise EEGError(
                "frequency_range",
                "Relative reference band must contain the target band",
                "relative",
            )
        denominator = integrate(freq, density, *p.relative)
        if np.any(~np.isfinite(denominator) | (denominator <= 0)):
            raise EEGError(
                "zero_reference",
                "Relative reference power must be finite and positive",
                "relative",
            )
        power = power / denominator
        unit = "fraction"
    else:
        power *= 1e12
    with (folder / "bandpower.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["channel", "low_hz", "high_hz", "power", "unit"])
        writer.writerows(
            (name, p.low, p.high, value, unit) for name, value in zip(names, power)
        )
    return {
        "channels": names,
        "band_hz": [p.low, p.high],
        "relative_to_hz": p.relative,
        "units": unit,
    }


def stft(p, source, folder):
    raw = _raw(source)
    fs, count, overlap = _window(p, raw)
    channels, data = _get_eeg(raw)
    step = count - overlap
    half = count // 2
    transform = signal.ShortTimeFFT(
        signal.get_window("hann", count),
        step,
        fs,
        fft_mode="onesided2X",
        scale_to="psd",
    )
    windows = 1 + (raw.n_times - count) // step
    coeff = transform.stft_detrend(data, "constant", p0=0, p1=windows, k_offset=half)
    times = (half + np.arange(windows) * step) / fs
    np.savez_compressed(
        folder / "stft.npz",
        freq=transform.f,
        time=times,
        density=np.abs(coeff) ** 2,
        channels=channels,
    )
    return {
        "channels": channels,
        "sfreq": fs,
        "nperseg": count,
        "nfft": count,
        "noverlap": overlap,
        "hop": step,
        "window": "periodic Hann",
        "boundary": "complete windows only",
        "detrend": "constant",
        "units": "V²/Hz",
    }


def read_power(source):
    with (source / "bandpower.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def epoch(p, source, folder):
    raw = _raw(source, preload=False)
    channels = _check_channels(raw, _names(raw))
    if p.tmin > 0 or p.tmax < 0 or p.tmin >= p.tmax:
        raise EEGError("invalid_epoch_window", "Epoch window must span time zero")
    if p.baseline is not None:
        start, stop = p.baseline
        if not p.tmin <= start < stop <= min(0, p.tmax):
            raise EEGError(
                "invalid_baseline", "Baseline must lie within the pre-event epoch"
            )
    if len(set(p.annotations)) != len(p.annotations):
        raise EEGError("invalid_conditions", "Annotation labels must be unique")

    # Keep the default MNE exclusion of annotation descriptions beginning BAD or EDGE.
    event_ids = {label: index for index, label in enumerate(p.annotations, 1)}
    available = set(raw.annotations.description)
    invalid = [
        label
        for label in p.annotations
        if label not in available or label.lower().startswith(("bad", "edge"))
    ]
    if invalid:
        raise EEGError(
            "missing_events",
            "Requested event annotations are absent or reserved",
            "annotations",
        )
    events, _ = mne.events_from_annotations(raw, event_id=event_ids, verbose="ERROR")
    if len(np.unique(events[:, 0])) != len(events):
        raise EEGError("ambiguous_events", "Requested events share a sample")
    sfreq = float(raw.info["sfreq"])
    if round(p.tmax * sfreq) - round(p.tmin * sfreq) < 1:
        raise EEGError(
            "invalid_epoch_window", "Epoch must contain at least two samples"
        )
    if p.baseline is not None:
        start, stop = p.baseline
        if np.floor(stop * sfreq + 1e-9) < np.ceil(start * sfreq - 1e-9):
            raise EEGError("invalid_baseline", "Baseline contains no recorded samples")
    try:
        epochs = mne.Epochs(
            raw,
            events,
            event_id=event_ids,
            tmin=p.tmin,
            tmax=p.tmax,
            baseline=None if p.baseline is None else tuple(p.baseline),
            picks=channels,
            preload=True,
            proj=False,
            reject_by_annotation=True,
            verbose="ERROR",
        )
    except ValueError as exc:
        raise EEGError(
            "invalid_epochs", "Event window or baseline could not be applied"
        ) from exc
    before = {
        label: int(np.sum(events[:, 2] == code)) for label, code in event_ids.items()
    }
    kept = {
        label: int(np.sum(epochs.events[:, 2] == code))
        for label, code in event_ids.items()
    }
    if not all(kept.values()):
        raise EEGError(
            "empty_condition", "At least one condition has no retained epochs"
        )
    if not np.isfinite(epochs.get_data(copy=False)).all():
        raise EEGError("invalid_output", "Epoch samples must be finite")
    epochs.save(folder / "events-epo.fif", fmt="double", verbose="ERROR")
    return {
        "channels": epochs.ch_names,
        "sfreq": sfreq,
        "window_seconds": [float(epochs.times[0]), float(epochs.times[-1])],
        "baseline_seconds": p.baseline,
        "event_counts": before,
        "retained_counts": kept,
        "units": "V",
    }


def erp(p, source, folder):
    if len(set(p.conditions)) != len(p.conditions):
        raise EEGError("invalid_conditions", "Contrast conditions must differ")
    epochs = mne.read_epochs(source / "events-epo.fif", preload=True, verbose="ERROR")
    if any(label not in epochs.event_id for label in p.conditions):
        raise EEGError("missing_events", "ERP conditions must match exact epoch labels")
    # Index event codes directly. MNE's string indexing also matches hierarchical tags.
    masks = [epochs.events[:, 2] == epochs.event_id[label] for label in p.conditions]
    counts = [int(mask.sum()) for mask in masks]
    if not all(counts):
        raise EEGError(
            "empty_condition", "At least one condition has no retained epochs"
        )
    samples = epochs.get_data(copy=False)
    means = np.stack([samples[mask].mean(axis=0) for mask in masks])
    values = (
        means if len(means) == 1 else np.concatenate((means, means[:1] - means[1:]))
    )
    if not np.isfinite(values).all():
        raise EEGError("invalid_output", "ERP amplitudes must be finite")
    np.savez_compressed(
        folder / "erp.npz",
        times=epochs.times,
        amplitude=values,
        channels=epochs.ch_names,
    )
    return {
        "channels": epochs.ch_names,
        "conditions": p.conditions,
        "trial_counts": counts,
        "window_seconds": [float(epochs.times[0]), float(epochs.times[-1])],
        "contrast": "first_minus_second" if len(p.conditions) == 2 else None,
        "units": "V",
    }


PLOT_SOURCES = {
    "bar": "bandpower",
    "topography": "bandpower",
    "waveform": "raw",
    "spectrum": "welch",
    "time_frequency": "stft",
    "erp_waveform": "erp",
}


def plot(p, source, folder, metadata):
    figure, axes = plt.subplots(figsize=(8, 4.2), layout="constrained")
    try:
        if p.kind in {"bar", "topography"}:
            rows = read_power(source)
            names = [row["channel"] for row in rows]
            values = [float(row["power"]) for row in rows]
            label = f"Power ({rows[0]['unit']})"
            if p.kind == "bar":
                axes.bar(names, values, color="#267785")
                axes.set_ylabel(label)
                axes.tick_params(axis="x", labelrotation=45)
            else:
                positions = metadata.get("positions", {})
                xy = np.array([positions.get(name, [np.nan] * 3) for name in names])[
                    :, :2
                ]
                if (
                    len(names) < 3
                    or not np.isfinite(xy).all()
                    or np.linalg.matrix_rank(xy - xy.mean(axis=0)) < 2
                    or len(np.unique(xy, axis=0)) != len(xy)
                ):
                    raise EEGError(
                        "invalid_positions",
                        "Topography requires distinct, non-collinear electrode positions",
                    )
                image, _ = mne.viz.plot_topomap(
                    np.array(values), xy, axes=axes, show=False, extrapolate="local"
                )
                figure.colorbar(image, ax=axes, label=label)
            axes.set_title(f"{rows[0]['low_hz']}–{rows[0]['high_hz']} Hz")
        elif p.kind == "waveform":
            raw = _raw(source)
            names = _check_channels(raw, [p.channel] if p.channel else _names(raw))
            times = raw.times + metadata.get("start_seconds", 0)
            for name, values in zip(names, raw.get_data(picks=names) * 1e6):
                axes.plot(times, values, label=name)
            axes.set(xlabel="Time (s)", ylabel="Amplitude (µV)")
        elif p.kind == "erp_waveform":
            with np.load(source / "erp.npz") as data:
                available = data["channels"].tolist()
                channel = p.channel or available[0]
                if channel not in available:
                    raise EEGError(
                        "missing_channel",
                        "Plot channel is absent",
                        "channel",
                        available,
                    )
                names = [channel]
                labels = metadata["conditions"]
                if metadata["contrast"]:
                    labels = [*labels, f"{labels[0]} − {labels[1]}"]
                for label, values in zip(
                    labels, data["amplitude"][:, available.index(channel)]
                ):
                    axes.plot(data["times"] * 1000, values * 1e6, label=label)
            axes.axvline(0, color="#666666", linewidth=1)
            axes.set(
                xlabel="Time from event (ms)", ylabel="Amplitude (µV)", title=channel
            )
            axes.legend()
        else:
            with np.load(
                source / ("psd.npz" if p.kind == "spectrum" else "stft.npz")
            ) as spec:
                names = spec["channels"].tolist()
                freq, density = spec["freq"], spec["density"] * 1e12
                if p.channel and p.channel not in names:
                    raise EEGError(
                        "missing_channel", "Plot channel is absent", "channel", names
                    )
                if p.kind == "spectrum":
                    for name, values in zip(names, density):
                        if not p.channel or p.channel == name:
                            axes.plot(freq, values, label=name)
                    axes.set(xlabel="Frequency (Hz)", ylabel="PSD (µV²/Hz)")
                else:
                    index = names.index(p.channel) if p.channel else 0
                    times = spec["time"] + metadata.get("start_seconds", 0)
                    image = axes.pcolormesh(times, freq, density[index], shading="auto")
                    axes.set(
                        xlabel="Time (s)", ylabel="Frequency (Hz)", title=names[index]
                    )
                    figure.colorbar(image, ax=axes, label="PSD (µV²/Hz)")
        if p.kind in {"spectrum", "waveform"} and len(names) <= 12:
            axes.legend()
        figure.savefig(
            folder / ("bandpower.png" if p.kind == "bar" else f"{p.kind}.png"), dpi=120
        )
    finally:
        plt.close(figure)
    return {
        "kind": p.kind,
        "channels": [p.channel]
        if p.channel
        else (names[:1] if p.kind == "time_frequency" else names),
    }


TOOLS = {
    "import_recording": (
        Import,
        None,
        "raw",
        import_recording,
        "Import the recording selected by the user",
    ),
    "inspect_recording": (
        Input,
        "raw",
        "inspection",
        inspect_recording,
        "Inspect sampling rate and channel names",
    ),
    "crop": (
        Crop,
        "raw",
        "raw",
        crop,
        "Crop to the interval [start, stop) in seconds relative to this input",
    ),
    "select": (
        Select,
        "raw",
        "raw",
        select,
        "Select good EEG channels in the given order",
    ),
    "notch": (Notch, "raw", "raw", notch, "Apply a zero-phase line noise notch"),
    "bandpass": (
        Bandpass,
        "raw",
        "raw",
        bandpass,
        "Apply a zero-phase Butterworth bandpass",
    ),
    "rereference": (
        Reference,
        "raw",
        "raw",
        rereference,
        "Apply a named or average EEG reference",
    ),
    "resample": (
        Resample,
        "raw",
        "raw",
        resample,
        "Resample on a new sampling grid with a polyphase filter",
    ),
    "welch": (
        Window,
        "raw",
        "welch",
        welch,
        "Estimate single-sided Welch power spectral density",
    ),
    "bandpower": (
        Bandpower,
        "welch",
        "bandpower",
        bandpower,
        "Integrate absolute or relative band power",
    ),
    "stft": (
        Window,
        "raw",
        "stft",
        stft,
        "Compute single-sided time-frequency power density",
    ),
    "epoch": (
        Epoch,
        "raw",
        "epochs",
        epoch,
        "Epoch good EEG channels around exact local annotation labels. Use seconds",
    ),
    "erp": (
        ERP,
        "epochs",
        "erp",
        erp,
        "Average one or two exact conditions and compute first minus second when requested",
    ),
    "plot": (
        Plot,
        "dynamic",
        "figure",
        plot,
        "Render a bar, waveform, spectrum, time-frequency, topography or ERP figure",
    ),
}
