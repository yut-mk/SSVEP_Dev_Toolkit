"""LSL passthrough device adapter.

This is a no-op adapter for when an external LSL EEG source is already
running (e.g., OpenBCI via BrainFlow, Muse via muse-lsl, Mentalab, etc.).

No subprocess is launched. The toolkit simply connects to the existing
LSL stream by name (``--lsl-stream-name``).

Expected stream contract
------------------------
- Name    : configurable via ``--lsl-stream-name`` (default: ``Unicorn``)
- Type    : EEG
- Channels: at least 8; indices 0–7 are treated as EEG by default
- Rate    : any; toolkit resamples to ``RESAMPLE_HZ`` internally
"""
# Nothing to implement — this module exists to document the contract and
# to give the CLI a concrete object to reference for --device lsl.

DESCRIPTION = "External LSL EEG source (no subprocess launched)."
