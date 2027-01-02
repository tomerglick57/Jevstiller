"""ONNX Runtime, with its telemetry off."""
from __future__ import annotations

import os
import sys


def load_onnxruntime():
    """`import onnxruntime`, without the usage reports its packages send to Microsoft (docs/security.md, "ONNX
    Runtime's telemetry").

    On Linux and macOS it reads `ORT_DISABLE_TELEMETRY` while it is imported, once for the whole process, so the
    variable is set before that, and stays set. The packages for Windows don't read it: the call is for them.

    `ORT_DISABLE_TELEMETRY=0` (or false, no, off) allows the reports. Anything else turns them off, an empty value
    too, which ONNX Runtime itself takes for a yes. A program that imported ONNX Runtime before Jevstiller did has
    made its own choice, and keeps it."""
    allowed = os.environ.get("ORT_DISABLE_TELEMETRY", "").strip().lower() in ("0", "false", "no", "off")
    turn_off = not allowed and "onnxruntime" not in sys.modules
    if turn_off:
        os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    import onnxruntime
    if turn_off:
        onnxruntime.disable_telemetry_events()
    return onnxruntime
