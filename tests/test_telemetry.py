"""ONNX Runtime reports to Microsoft unless it is told not to (docs/security.md, "ONNX Runtime's telemetry")."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import jevstiller
from jevstiller.encoders._ort import load_onnxruntime

# as an encoder is loaded: ONNX Runtime first, then the model, which isn't there
LOAD = """
import sys
from jevstiller.encoders._hub import ModelNotAvailable
from jevstiller.encoders.{module} import {encoder}
try:
    {encoder}()
except ModelNotAvailable:
    print("onnxruntime" in sys.modules)
"""
TEXT, IMAGE = (LOAD.format(module=m, encoder=e) for m, e in (("_onnx", "OnnxEncoder"), ("_image", "OnnxImageEncoder")))


def traces(tmp_path: Path, code: str, **env: str) -> list[str]:
    """The files that `code` leaves in the home and temporary folders, run in a process of its own. With its telemetry
    on, ONNX Runtime writes an id for the machine there as soon as it is imported, before it sends anything.

    The environment holds none of the variables of a CI service: with those, ONNX Runtime turns its telemetry off by
    itself, and this would pass whatever Jevstiller does. The proxy leads nowhere, so nothing is sent from here."""
    folders = [tmp_path / name for name in ("home", "tmp")]
    for folder in folders:
        folder.mkdir()
    env = {**{k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "SYSTEMROOT") if k in os.environ},
           "HOME": str(folders[0]), "TMPDIR": str(folders[1]), "https_proxy": "http://127.0.0.1:9",
           "HF_HOME": str(tmp_path / "models"), "HF_HUB_OFFLINE": "1", **env}
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert r.stdout.strip() == "True", r.stderr                        # ONNX Runtime was loaded
    return sorted(f.name for folder in folders for f in folder.rglob("*") if f.is_file())


@pytest.mark.parametrize("env", [{}, {"ORT_DISABLE_TELEMETRY": ""}], ids=["unset", "empty"])
@pytest.mark.parametrize("encoder", [TEXT, IMAGE], ids=["text", "image"])
def test_loading_an_encoder_keeps_onnx_runtimes_telemetry_off(tmp_path, encoder, env):
    """Up to 0.9.2, every server with ONNX Runtime 1.29 or later reported to Microsoft, on Linux and Apple silicon."""
    pytest.importorskip("onnxruntime")
    assert traces(tmp_path, encoder, **env) == []


def test_telemetry_can_be_allowed(tmp_path):
    """Which also shows that the test above can fail."""
    ort = pytest.importorskip("onnxruntime")
    if sys.platform == "win32" or tuple(map(int, ort.__version__.split(".")[:2])) < (1, 29):
        pytest.skip("this ONNX Runtime sends nothing itself")
    assert "deviceid" in traces(tmp_path, TEXT, ORT_DISABLE_TELEMETRY="0")


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """An `onnxruntime` to import that notes what it is told."""
    (tmp_path / "onnxruntime.py").write_text("import os\nat_import, calls = os.environ.get('ORT_DISABLE_TELEMETRY'), []\n"
                                             "def disable_telemetry_events(): calls.append('off')\n")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "")                    # so that it is put back afterwards
    real = sys.modules.pop("onnxruntime", None)
    yield
    sys.modules.pop("onnxruntime", None)
    if real is not None:
        sys.modules["onnxruntime"] = real


@pytest.mark.parametrize("value", [None, "", " ", "1", "true", "2"])
def test_onnx_runtime_is_told_before_and_after_it_is_imported(stand_in, monkeypatch, value):
    """Before: on Linux and macOS it decides while it is imported. After: on Windows only the call counts."""
    monkeypatch.delenv("ORT_DISABLE_TELEMETRY") if value is None else monkeypatch.setenv("ORT_DISABLE_TELEMETRY", value)
    ort = load_onnxruntime()
    assert (ort.at_import, ort.calls) == ("1", ["off"])
    assert load_onnxruntime() is ort and ort.calls == ["off"]          # the next encoder changes nothing


@pytest.mark.parametrize("value", ["0", "false", "No", " off "])
def test_a_no_allows_the_reports(stand_in, monkeypatch, value):
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", value)
    ort = load_onnxruntime()
    assert (ort.at_import, ort.calls) == (value, [])


def test_a_program_that_has_onnx_runtime_already_keeps_its_choice(stand_in, monkeypatch):
    monkeypatch.delenv("ORT_DISABLE_TELEMETRY")
    import onnxruntime
    assert load_onnxruntime() is onnxruntime
    assert onnxruntime.calls == [] and "ORT_DISABLE_TELEMETRY" not in os.environ


def test_nothing_else_imports_onnx_runtime():
    """A new encoder that imports it by itself would bring the reports back."""
    package = Path(jevstiller.__file__).parent
    found = {f.name for f in package.rglob("*.py")
             if re.search(r"^\s*(import|from) onnxruntime\b", f.read_text(encoding="utf-8"), re.MULTILINE)}
    assert found == {"_ort.py"}
