"""What a start asks the Hugging Face Hub: for the files that aren't on the machine yet, and nothing once they are. Up to
0.9.2 every start asked about its model again, and behind a firewall that drops packets that took 13 minutes, or stopped
it. Only a model the user names is asked about at each start, because it follows its repo's main branch."""
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
from test_encoder_id import _transformers
from test_encoders import VOCAB, lookup_model, word_tokenizer

from jevstiller.encoders._hf import TorchEncoder
from jevstiller.encoders._hub import REVISIONS, ModelNotAvailable, onnx_file
from jevstiller.encoders._image import TorchImageEncoder

# one start of an encoder, which notes every name it looks up and every address it connects to
START = """
import json, sys
network = []
sys.addaudithook(lambda event, args: event in ("socket.getaddrinfo", "socket.connect") and network.append(str(args)))
from jevstiller.encoders.{module} import {encoder}
enc = {encoder}(*{repo!r}, device="cpu")
print(json.dumps([enc.id, network]))
"""
TEXT, IMAGE = ("_onnx", "OnnxEncoder"), ("_image", "OnnxImageEncoder")
TEXT_FILES, IMAGE_FILES = {"onnx/model.onnx", "tokenizer.json"}, {"onnx/vision_model.onnx", "preprocessor_config.json"}


class Hub(ThreadingHTTPServer):
    """A stand-in for the Hugging Face Hub on this machine, which has the same `files` in every repo. It notes which
    files it is `asked` for, whether it has them or not."""

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Answer)
        model = lookup_model(len(VOCAB))
        self.files = {"onnx/model.onnx": model, "onnx/vision_model.onnx": model,
                      "tokenizer.json": word_tokenizer().to_str().encode(),
                      "preprocessor_config.json": b'{"size": {"height": 224, "width": 224}}'}
        self.asked, self.main = [], "1" * 40                                      # the commit of the main branch

    def start(self, encoder, *repo: str) -> tuple[str, list[str]]:
        """Start `encoder` in a process of its own: its id, and what it connected to. Everything it keeps on disk is
        in `home`, so a second start finds what the first one downloaded, and no login of whoever runs the tests."""
        self.asked.clear()
        env = {**{k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "SYSTEMROOT") if k in os.environ},
               "HOME": str(self.home), "HF_HOME": str(self.home / "models"),
               "HF_ENDPOINT": f"http://127.0.0.1:{self.server_port}"}
        code = START.format(module=encoder[0], encoder=encoder[1], repo=repo)
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        return tuple(json.loads(r.stdout))


class Answer(BaseHTTPRequestHandler):
    def do_GET(self):
        found = re.fullmatch(r"/[^/]+/[^/]+/resolve/([^/]+)/(.+)", self.path)
        commit, file = found.groups() if found else ("", "")                      # huggingface_hub asks for more
        if found:
            self.server.asked.append(file)
        data = self.server.files.get(file)
        self.send_response(404 if data is None else 200)
        self.send_header("X-Repo-Commit", self.server.main if commit == "main" else commit)
        if data is None:
            self.send_header("X-Error-Code", "EntryNotFound")
        self.send_header("ETag", f'"{hashlib.sha256(data or b"").hexdigest()}"')
        self.send_header("Content-Length", str(len(data or b"")))
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(data or b"")

    do_HEAD = do_GET

    def log_message(self, *args):
        pass


@pytest.fixture
def hub(tmp_path):
    pytest.importorskip("onnxruntime")
    with Hub() as server:
        server.home = tmp_path
        Thread(target=server.serve_forever, daemon=True).start()
        yield server
        server.shutdown()


@pytest.mark.parametrize("encoder, files", [(TEXT, TEXT_FILES), (IMAGE, IMAGE_FILES)], ids=["text", "image"])
def test_a_model_on_the_machine_is_not_asked_about(hub, encoder, files):
    """The models Jevstiller ships. Nothing else is connected to either: huggingface_hub asks for a list of AI agents
    once a day, even for a file it has."""
    first, network = hub.start(encoder)
    assert set(hub.asked) == files and network                                    # so the start below could be seen
    assert hub.start(encoder) == (first, [])
    assert hub.asked == []


def test_a_model_you_name_follows_its_main_branch(hub):
    first, _ = hub.start(TEXT, "someone/their-model")
    again, _ = hub.start(TEXT, "someone/their-model")
    assert again == first and set(hub.asked) == TEXT_FILES
    hub.files["onnx/model.onnx"], hub.main = lookup_model(len(VOCAB), dim=4), "2" * 40
    assert hub.start(TEXT, "someone/their-model")[0] != first


@pytest.mark.parametrize("encoder, model", [(TEXT, "onnx/model.onnx"), (IMAGE, "onnx/vision_model.onnx")],
                         ids=["text", "image"])
def test_a_model_with_its_weights_in_another_file_loads(hub, encoder, model):
    """In a real session, which needs that file."""
    hub.files[model] = lookup_model(len(VOCAB), weights="weights.bin")
    hub.files["onnx/weights.bin"] = bytes(4 * 8 * len(VOCAB))
    hub.start(encoder)
    assert "onnx/weights.bin" in hub.asked
    assert hub.start(encoder)[1] == []


@pytest.mark.parametrize("file, model, weights", [
    ("onnx/model.onnx", lookup_model(9), []),
    ("onnx/model.onnx", lookup_model(9, weights="model.onnx_data"), ["onnx/model.onnx_data"]),
    ("model.onnx", lookup_model(9, weights="model.onnx.data"), ["model.onnx.data"]),
    ("onnx/model.onnx", lookup_model(9, weights="model.onnx_data") + lookup_model(9, weights="model.onnx_data_1"),
     ["onnx/model.onnx_data", "onnx/model.onnx_data_1"]),
    # the same entry, but not a tensor's: metadata of the model
    ("onnx/model.onnx", lookup_model(9) + b"r\x12\n\x08location\x12\x06Berlin", []),
])
def test_only_the_weights_files_a_model_names_are_asked_for(monkeypatch, tmp_path, file, model, weights):
    (tmp_path / "model").write_bytes(model)
    asked = []
    monkeypatch.setattr("jevstiller.encoders._hub.hub_file", lambda repo, file: asked.append(file) or str(tmp_path / "model"))
    assert onnx_file("someone/their-model", file) == str(tmp_path / "model")
    assert asked == [file, *weights]


def test_weights_that_cant_be_had_are_a_missing_model(monkeypatch, tmp_path):
    """Up to 0.9.2, ONNX Runtime was left to fail on them."""
    (tmp_path / "model.onnx").write_bytes(lookup_model(9, weights="model.onnx_data"))

    def hub_file(repo, file):
        if file != "model.onnx":
            raise ModelNotAvailable(repo, offline=True)
        return str(tmp_path / file)

    monkeypatch.setattr("jevstiller.encoders._hub.hub_file", hub_file)
    with pytest.raises(ModelNotAvailable, match="someone/their-model"):
        onnx_file("someone/their-model", "model.onnx")


@pytest.mark.parametrize("encoder, repo, files", [
    (TorchEncoder, "BAAI/bge-small-en-v1.5", ["config.json", "model.safetensors", "special_tokens_map.json",
                                              "tokenizer.json", "tokenizer_config.json", "vocab.txt"]),
    (TorchImageEncoder, "google/siglip-base-patch16-224", ["config.json", "model.safetensors"]),
], ids=["text", "image"])
def test_the_pytorch_encoders_load_a_cached_model_from_its_folder(monkeypatch, tmp_path, encoder, repo, files):
    """transformers asks the Hub nothing about a folder. By its name, it asks for a list of the model's files at every
    start, and version 5 fails if no answer comes. Stand-ins for torch and transformers, so this runs without them."""
    import huggingface_hub
    library, loaded = _transformers("5.27.1"), []
    monkeypatch.setattr(library.AutoModel, "from_pretrained",
                        classmethod(lambda cls, source, **kw: loaded.append(source) or cls()))
    torch = types.SimpleNamespace(get_num_threads=lambda: 1)
    for name, module in (("torch", torch), ("transformers", library), ("transformers.utils", library.utils)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        functools.partial(huggingface_hub.try_to_load_from_cache, cache_dir=tmp_path))
    (tmp_path / "config").write_text('{"size": {"height": 224, "width": 224}}')
    monkeypatch.setattr("jevstiller.encoders._hub.hub_file", lambda *args: str(tmp_path / "config"))

    def sources(repo):
        loaded.clear()
        encoder(repo, device="cpu")
        return set(loaded)

    folder = tmp_path / f"models--{repo.replace('/', '--')}" / "snapshots" / REVISIONS[repo]
    folder.mkdir(parents=True)
    for file in files:
        assert sources(repo) == {repo}                                            # until the last file is there
        (folder / file).touch()
    assert {Path(source) for source in sources(repo)} == {folder}
    folder.parent.parent.rename(tmp_path / "models--someone--their-model")
    assert sources("someone/their-model") == {"someone/their-model"}              # whose main branch may have moved on
