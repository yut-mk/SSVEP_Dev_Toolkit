"""Minimal XDF 1.0 writer for TRAIN mode auto-save.

pyxdf supports reading only, so we implement a minimal XDF 1.0 writer
sufficient for the two streams we care about: EEG (float32) and Markers (string).

XDF chunk wire format  (each chunk):
    [NumLengthBytes: 1 B] [Length: NumLengthBytes B] [Tag: 2 B] [Content: Length-2 B]

Length includes the 2-byte Tag but NOT NumLengthBytes/Length fields.
The file opens with the 6-byte preamble: b"XDF:" + b"\\x01\\x00" (version 1.0).

Reference: github.com/sccn/xdf/wiki/Specifications
"""

from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray


_MAGIC   = b"XDF:"
_VERSION = b"\x01\x00"

_TAG_FILE_HEADER   = 1
_TAG_STREAM_HEADER = 2
_TAG_SAMPLES       = 3
_TAG_STREAM_FOOTER = 6


def _pack_chunk(tag: int, content: bytes) -> bytes:
    """
    Pack one XDF chunk.

    XDF wire format (per chunk):
        [NumLengthBytes: 1 B] [Length: NumLengthBytes B] [Tag: 2 B] [Content]

    Length = len(content) + 2  (the +2 accounts for the Tag field).
    """
    body   = struct.pack("<H", tag) + content   # Tag + Content
    n      = len(body)                           # = len(content) + 2
    if n < 256:
        length_field = struct.pack("<BB", 1, n)        # numlen=1, length=n (1 B)
    elif n < 2**32:
        length_field = struct.pack("<BI", 4, n)        # numlen=4, length=n (4 B)
    else:
        length_field = struct.pack("<BQ", 8, n)        # numlen=8, length=n (8 B)
    return length_field + body


def _xml_bytes(root: ET.Element) -> bytes:
    return ET.tostring(root, encoding="unicode").encode("utf-8")


class XDFWriter:
    """
    Write an XDF file with one EEG stream and one Markers stream.

    Usage
    -----
    with XDFWriter(path, n_channels=8, sfreq=250.0) as w:
        w.write_eeg_chunk(samples, timestamps)   # (n_samples, n_ch)
        w.write_marker(252.0, timestamp)
    """

    def __init__(
        self,
        path: str | Path,
        n_channels: int,
        sfreq: float,
        channel_names: Sequence[str] | None = None,
        eeg_stream_id: int = 1,
        marker_stream_id: int = 2,
    ) -> None:
        self._path   = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._fh     = open(self._path, "wb")
        self._n_ch   = n_channels
        self._sfreq  = sfreq
        self._eid    = eeg_stream_id
        self._mid    = marker_stream_id

        # Tracking for stream footers
        self._eeg_n:  int             = 0
        self._mkr_n:  int             = 0
        self._eeg_t0: float | None    = None
        self._eeg_t1: float | None    = None
        self._mkr_t0: float | None    = None
        self._mkr_t1: float | None    = None

        ch_names = list(channel_names) if channel_names else [f"Ch{i+1}" for i in range(n_channels)]

        self._fh.write(_MAGIC + _VERSION)
        self._write_file_header()
        self._write_eeg_stream_header(ch_names)
        self._write_marker_stream_header()

    # ── public API ────────────────────────────────────────────────────────────

    def write_eeg_chunk(self, samples: NDArray, timestamps: NDArray) -> None:
        """
        Write a block of EEG samples.

        Parameters
        ----------
        samples    : (n_samples, n_channels) float32
        timestamps : (n_samples,) float64 LSL timestamps
        """
        samples    = np.asarray(samples,    dtype=np.float32)
        timestamps = np.asarray(timestamps, dtype=np.float64)
        n = len(timestamps)
        if n == 0:
            return
        if self._eeg_t0 is None:
            self._eeg_t0 = float(timestamps[0])
        self._eeg_t1  = float(timestamps[-1])
        self._eeg_n  += n

        # Samples chunk content:
        #   stream_id (4 B) + num_samples (4 B) + per-sample data
        # Per-sample: timestamp_flag (1 B) + timestamp (8 B) + values
        body = struct.pack("<II", self._eid, n)
        for i in range(n):
            body += b"\x08"   # timestamp follows (flag = 8)
            body += struct.pack("<d", float(timestamps[i]))
            body += samples[i].astype(np.float32).tobytes()
        self._fh.write(_pack_chunk(_TAG_SAMPLES, body))

    def write_marker(self, value: float, timestamp: float) -> None:
        """Write a single marker (string channel)."""
        if self._mkr_t0 is None:
            self._mkr_t0 = timestamp
        self._mkr_t1  = timestamp
        self._mkr_n  += 1

        val_str  = str(value).encode("utf-8")
        # Per-sample: timestamp_flag (1 B) + timestamp (8 B) + str_len (4 B) + str_bytes
        sample   = (
            b"\x08"
            + struct.pack("<d", timestamp)
            + struct.pack("<I", len(val_str))
            + val_str
        )
        body = struct.pack("<II", self._mid, 1) + sample
        self._fh.write(_pack_chunk(_TAG_SAMPLES, body))

    def close(self) -> None:
        """Write stream footers and close the file."""
        self._write_stream_footer(self._eid, self._eeg_n, self._eeg_t0, self._eeg_t1)
        self._write_stream_footer(self._mid, self._mkr_n, self._mkr_t0, self._mkr_t1)
        self._fh.close()

    def __enter__(self) -> "XDFWriter":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    # ── private ───────────────────────────────────────────────────────────────

    def _write_file_header(self) -> None:
        # File header content is just an XML string (no stream_id prefix).
        root = ET.Element("info")
        ET.SubElement(root, "version").text = "1.0"
        self._fh.write(_pack_chunk(_TAG_FILE_HEADER, _xml_bytes(root)))

    def _write_eeg_stream_header(self, ch_names: list[str]) -> None:
        root = ET.Element("info")
        ET.SubElement(root, "name").text          = "EEG"
        ET.SubElement(root, "type").text          = "EEG"
        ET.SubElement(root, "channel_count").text = str(self._n_ch)
        ET.SubElement(root, "nominal_srate").text = str(self._sfreq)
        ET.SubElement(root, "channel_format").text= "float32"
        ET.SubElement(root, "source_id").text     = "ssvep_toolkit_eeg"
        chs = ET.SubElement(ET.SubElement(root, "desc"), "channels")
        for name in ch_names:
            ch = ET.SubElement(chs, "channel")
            ET.SubElement(ch, "label").text = name
            ET.SubElement(ch, "type").text  = "EEG"
            ET.SubElement(ch, "unit").text  = "microvolts"
        # Stream header content: stream_id (4 B) + XML
        content = struct.pack("<I", self._eid) + _xml_bytes(root)
        self._fh.write(_pack_chunk(_TAG_STREAM_HEADER, content))

    def _write_marker_stream_header(self) -> None:
        root = ET.Element("info")
        ET.SubElement(root, "name").text          = "SSVEPMarkers"
        ET.SubElement(root, "type").text          = "Markers"
        ET.SubElement(root, "channel_count").text = "1"
        ET.SubElement(root, "nominal_srate").text = "0"
        ET.SubElement(root, "channel_format").text= "string"
        ET.SubElement(root, "source_id").text     = "ssvep_toolkit_markers"
        content = struct.pack("<I", self._mid) + _xml_bytes(root)
        self._fh.write(_pack_chunk(_TAG_STREAM_HEADER, content))

    def _write_stream_footer(
        self,
        stream_id: int,
        n_samples: int,
        first_ts: float | None,
        last_ts:  float | None,
    ) -> None:
        root = ET.Element("info")
        ET.SubElement(root, "first_timestamp").text = str(first_ts or 0.0)
        ET.SubElement(root, "last_timestamp").text  = str(last_ts  or 0.0)
        ET.SubElement(root, "sample_count").text    = str(n_samples)
        content = struct.pack("<I", stream_id) + _xml_bytes(root)
        self._fh.write(_pack_chunk(_TAG_STREAM_FOOTER, content))
