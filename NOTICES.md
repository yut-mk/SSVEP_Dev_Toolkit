# Third-Party Notices

## ssvep_toolkit/devices/unicorn.py

This file is a modified copy of **unicorn2lsl** by Robert Oostenveld (2022)
and is licensed under the **GNU General Public License v3.0 (GPL-3.0)**.

Original source: part of the FieldTrip project / Robert Oostenveld's utilities.

The GPL-3.0 license applies **only** to `ssvep_toolkit/devices/unicorn.py`.
The rest of the ssvep_toolkit package is released under the MIT License
(see `LICENSE`).

### What this means for users

- If you use `--device unicorn`, your application links against GPL-3.0 code.
  You must comply with the GPL-3.0 for any distribution that includes this file.
- If you supply your own LSL EEG source (`--device lsl`) and omit
  `ssvep_toolkit/devices/unicorn.py` from your distribution, the GPL-3.0
  obligation does not apply.

### GPL-3.0 full text

See https://www.gnu.org/licenses/gpl-3.0.html

---

## FBTRCA algorithm

The FBTRCA spatial filter implementation in `ssvep_toolkit/core/fbtrca.py`
is based on a Google Colab notebook shared by Ryan
(colab.research.google.com/drive/1K30xQjg4hGGpdrbCor7qaIwLM5GHa7u8).
No explicit license was stated by the original author.
The implementation in this repository has been substantially rewritten with
type hints, docstrings, and refactored APIs.
