"""LSL stream factory helpers."""

from __future__ import annotations

import random
import string

from pylsl import StreamInfo, StreamOutlet, StreamInlet, resolve_byprop

from ssvep_toolkit.defaults import (
    LSL_MARKER_STREAM,
    LSL_PRED_STREAM,
    LSL_EMG_STREAM,
    LSL_EEG_STREAM,
)


def _uid(n: int = 6) -> str:
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=n))


def make_marker_outlet(source_tag: str = "") -> StreamOutlet:
    """Create the SSVEPMarkers outlet."""
    info = StreamInfo(
        name=LSL_MARKER_STREAM,
        type="Markers",
        channel_count=1,
        nominal_srate=0,
        channel_format="float32",
        source_id=f"ssvep_markers_{source_tag or _uid()}",
    )
    return StreamOutlet(info)


def make_prediction_outlet() -> StreamOutlet:
    """Create the SSVEPPredictions outlet."""
    info = StreamInfo(
        name=LSL_PRED_STREAM,
        type="Predictions",
        channel_count=1,
        nominal_srate=0,
        channel_format="float32",
        source_id="ssvep_pred",
    )
    return StreamOutlet(info)


def resolve_eeg_inlet(stream_name: str = LSL_EEG_STREAM, timeout: float = 2.0) -> StreamInlet | None:
    """Resolve an EEG stream by name; return None if not found."""
    streams = resolve_byprop("name", stream_name, timeout=timeout)
    if not streams:
        streams = resolve_byprop("type", "EEG", timeout=timeout)
    return StreamInlet(streams[0]) if streams else None


def resolve_marker_inlet(timeout: float = 2.0) -> StreamInlet | None:
    """Resolve the SSVEPMarkers inlet; return None if not found."""
    streams = resolve_byprop("name", LSL_MARKER_STREAM, timeout=timeout)
    if not streams:
        streams = resolve_byprop("type", "Markers", timeout=timeout)
        streams = [s for s in (streams or []) if s.name() != LSL_EMG_STREAM]
    return StreamInlet(streams[0]) if streams else None


def resolve_prediction_inlet(timeout: float = 1.0) -> StreamInlet | None:
    """Resolve the SSVEPPredictions inlet; return None if not found."""
    streams = resolve_byprop("name", LSL_PRED_STREAM, timeout=timeout)
    return StreamInlet(streams[0]) if streams else None


def resolve_emg_inlet(stream_name: str = LSL_EMG_STREAM, timeout: float = 1.0) -> StreamInlet | None:
    """Resolve the EMGControl inlet; return None if not found."""
    streams = resolve_byprop("name", stream_name, timeout=timeout)
    return StreamInlet(streams[0]) if streams else None
