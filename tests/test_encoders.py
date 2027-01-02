"""The text encoders batch texts of similar length together, so each batch pads only to its own longest text, and
return the embeddings in the caller's order: the same as encoding each text alone. They start no more threads than they
have CPUs for."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_encoder_id import _transformers
from tokenizers import Tokenizer, models, pre_tokenizers

from jevstiller import _cpus
from jevstiller.encoders import _onnx
from jevstiller.encoders._hf import TorchEncoder, length_batches
from jevstiller.encoders._image import OnnxImageEncoder, TorchImageEncoder
from jevstiller.encoders._onnx import OnnxEncoder, batch_tokenizer

WORDS = [f"w{i}" for i in range(40)]


def mixed_texts(n=50, seed=0):
    rng = np.random.default_rng(seed)
    return [" ".join(rng.choice(WORDS, size=int(rng.integers(1, 60)))) for _ in range(n)]


def test_length_batches_cover_every_text_once_shortest_first():
    texts = ["a" * k for k in (5, 1, 9, 3, 7, 2, 8)]
    batches = length_batches(texts, 3)
    assert sorted(i for b in batches for i in b) == list(range(len(texts)))
    assert [[len(texts[i]) for i in b] for b in batches] == [[1, 2, 3], [5, 7, 8], [9]]
    assert length_batches([], 3) == []


class FakeSession:
    """ONNX Runtime's stand-in: hidden states that depend on each text's own tokens and never on the padding, as a
    real model's do under its attention mask. Row 0 (what CLS pooling takes) sums the text's token vectors."""

    def __init__(self, vocab_size: int, dim: int = 8):
        self.table = np.random.default_rng(1).normal(size=(vocab_size, dim)).astype(np.float32)
        self.shapes = []

    def get_inputs(self):
        return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

    def get_outputs(self):
        return [SimpleNamespace(name="last_hidden_state")]

    def run(self, names, feed):
        ids, mask = feed["input_ids"], feed["attention_mask"]
        self.shapes.append(ids.shape)
        h = self.table[ids] * mask[..., None]
        h[:, 0] = h.sum(1)
        return [h]


VOCAB = {"[PAD]": 0, "[UNK]": 1} | {w: i + 2 for i, w in enumerate(WORDS)}


def word_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.WordLevel(VOCAB, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return tok


def fake_onnx(pooling: str) -> OnnxEncoder:
    enc = OnnxEncoder.__new__(OnnxEncoder)          # no download: the tokenizer is real, the model a stand-in
    enc.tok, enc.sess = batch_tokenizer(word_tokenizer(), 256), FakeSession(len(VOCAB))
    enc.pooling, enc.batch_size, enc.max_length = pooling, 8, 256
    enc.input_names, enc.output_name = ["input_ids", "attention_mask"], "last_hidden_state"
    return enc


@pytest.mark.parametrize("pooling", ["cls", "mean"])
def test_onnx_encoder_returns_the_callers_order(pooling):
    enc, texts = fake_onnx(pooling), mixed_texts()
    together = enc.encode(texts)
    assert together.shape == (len(texts), 8) and together.dtype == np.float32
    np.testing.assert_allclose(together, np.concatenate([enc.encode([t]) for t in texts]), rtol=0, atol=1e-5)


def test_onnx_encoder_pads_each_batch_to_its_own_longest_text():
    enc = fake_onnx("cls")
    enc.encode([" ".join(["w1"] * (1 if i % 2 else 50)) for i in range(32)])   # short and long, interleaved
    assert enc.sess.shapes == [(8, 1), (8, 1), (8, 50), (8, 50)]                # in arrival order: 4 x (8, 50)


def test_onnx_encoder_takes_an_empty_call():
    enc = fake_onnx("cls")
    enc.dim = 8
    assert enc.encode([]).shape == (0, 8)


def test_onnx_encoder_loads_its_tokenizer_file(tmp_path, monkeypatch):
    """The constructor, with whichever tokenizers is installed. 1.0.0 (2026-12-15) removed the methods it called, so
    after a fresh `pip install` of 0.6.3 the proxy stopped at startup."""
    ort = pytest.importorskip("onnxruntime")
    word_tokenizer().save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "model.onnx").write_bytes(b"a stand-in")
    session = FakeSession(len(VOCAB))
    monkeypatch.setattr("jevstiller.encoders._hub.hub_file", lambda repo, file: str(tmp_path / Path(file).name))
    monkeypatch.setattr(ort, "InferenceSession", lambda *args, **kwargs: session)
    enc = OnnxEncoder("some/model", device="cpu")
    assert enc.dim == 8
    enc.encode([" ".join(["w1"] * 300), "w2 w3"])
    assert session.shapes[-1] == (2, 256)            # the long text is cut at 256 tokens, the short one padded to it


def lookup_model(vocab: int, dim: int = 8, weights: str | None = None) -> bytes:
    """A real ONNX model as its file holds it, small enough to write without the `onnx` package: it looks up each
    token's vector in a table (of zeros, or in a file beside the model named `weights`, as large models do it)."""
    def varint(n: int) -> bytes:
        return bytes([n]) if n < 128 else bytes([n & 127 | 128]) + varint(n >> 7)

    def field(number: int, value: int | str | bytes) -> bytes:                # of a protobuf message
        if isinstance(value, int):
            return varint(number << 3) + varint(value)
        data = value.encode() if isinstance(value, str) else value
        return varint(number << 3 | 2) + varint(len(data)) + data

    ids = field(1, 7) + field(2, field(1, field(2, "texts")) + field(1, field(2, "tokens")))      # int64, its shape
    node = field(1, "table") + field(1, "input_ids") + field(2, "last_hidden_state") + field(4, "Gather")
    data = field(13, field(1, "location") + field(2, weights)) + field(14, 1) if weights else field(9, bytes(4 * vocab * dim))
    table = field(1, vocab) + field(1, dim) + field(2, 1) + field(8, "table") + data
    graph = (field(1, node) + field(2, "lookup") + field(5, table)
             + b"".join(field(11, field(1, name) + field(2, field(1, ids))) for name in ("input_ids", "attention_mask"))
             + field(12, field(1, "last_hidden_state") + field(2, field(1, field(1, 1)))))        # float32
    return field(1, 6) + field(7, graph) + field(8, field(2, 11))             # IR version 6, operator set 11


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="counts the threads in Linux's /proc")
@pytest.mark.parametrize("encoder", [OnnxEncoder, OnnxImageEncoder])
@pytest.mark.parametrize("cpus", [1, 2])
def test_onnx_encoders_start_no_threads_they_have_no_cpu_for(tmp_path, monkeypatch, encoder, cpus):
    """In a real session. ONNX Runtime starts a thread per core of the machine, however few CPUs the process may use,
    and up to 0.9.2 every text then took several times as long."""
    pytest.importorskip("onnxruntime")
    affinity = os.sched_getaffinity(0)
    if not cpus <= len(affinity) or cpus == os.cpu_count():
        pytest.skip(f"{cpus} of this machine's CPUs is no limit, or more than there are")
    word_tokenizer().save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "model.onnx").write_bytes(lookup_model(len(VOCAB)))
    (tmp_path / "preprocessor_config.json").write_text('{"size": {"height": 224, "width": 224}}')
    monkeypatch.setattr("jevstiller.encoders._hub.hub_file", lambda repo, file, *_: str(tmp_path / Path(file).name))
    monkeypatch.setattr(_cpus, "_LIMIT_FILE", tmp_path / "none")              # where the tests run may have its own
    monkeypatch.delenv("ORT_INTRA_OP_NUM_THREADS", raising=False)
    fake_onnx("cls").encode(["w1", "w2"])                # starts the tokenizer's threads, which every text shares
    os.sched_setaffinity(0, sorted(affinity)[:cpus])     # as `taskset` does, for this thread and those it starts
    try:
        before = set(os.listdir("/proc/self/task"))
        enc = encoder("some/model", "onnx/model.onnx", device="cpu")
        started = set(os.listdir("/proc/self/task")) - before
    finally:
        os.sched_setaffinity(0, affinity)
    assert enc.dim == 8
    assert len(started) == min(cpus, _cpus.cores()) - 1  # the thread that asks for an embedding works too


@pytest.mark.parametrize("machine, cores, usable, set_by_user, threads", [
    (16, 8, 1, None, 1),
    (16, 8, 4, None, 4),
    (4, 2, 3, None, 2),                                  # a second thread on one core would slow the first
    (1, 8, 1, None, 1),                                  # PYTHON_CPU_COUNT=1: cpu_count() says one, sysfs eight
    (16, 8, 16, None, 0),                                # no limit: ONNX Runtime decides, as it did before
    (16, 8, 1, "3", 0),                                  # so does its own setting, which it reads only then
])
def test_how_many_threads_a_session_gets(monkeypatch, machine, cores, usable, set_by_user, threads):
    ort = pytest.importorskip("onnxruntime")
    monkeypatch.setattr(os, "cpu_count", lambda: machine)
    monkeypatch.setattr(_onnx, "cores", lambda: cores)
    monkeypatch.setattr(_onnx, "usable_cpus", lambda: usable)
    if set_by_user:
        monkeypatch.setenv("ORT_INTRA_OP_NUM_THREADS", set_by_user)
    else:
        monkeypatch.delenv("ORT_INTRA_OP_NUM_THREADS", raising=False)
    assert _onnx.session_options(ort).intra_op_num_threads == threads
    assert _onnx.session_options(ort, threads=5).intra_op_num_threads == 5    # OnnxImageEncoder(threads=5)


@pytest.mark.parametrize("encoder", [TorchEncoder, TorchImageEncoder])
@pytest.mark.parametrize("device, usable, threads", [("cpu", 2, 2), ("cpu", 16, 8), ("cuda", 2, 8)])
def test_pytorch_encoders_cap_its_threads_on_a_cpu(tmp_path, monkeypatch, encoder, device, usable, threads):
    """PyTorch, which would use 8 here, doesn't see a container's limit either."""
    library, running = _transformers("5.27.1"), [8]
    torch = SimpleNamespace(get_num_threads=lambda: running[-1], set_num_threads=running.append)
    for name, module in (("torch", torch), ("transformers", library), ("transformers.utils", library.utils)):
        monkeypatch.setitem(sys.modules, name, module)
    (tmp_path / "preprocessor_config.json").write_text('{"size": {"height": 224, "width": 224}}')
    monkeypatch.setattr("jevstiller.encoders._hub.hub_file", lambda repo, file, *_: str(tmp_path / file))
    monkeypatch.setattr("jevstiller.encoders._hf.usable_cpus", lambda: usable)
    encoder("google/siglip-base-patch16-224", device=device)
    assert running[-1] == threads


def test_torch_encoder_returns_the_callers_order():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    onnx = fake_onnx("cls")
    table = torch.from_numpy(onnx.sess.table)

    def model(input_ids, attention_mask, **_):
        h = table[input_ids] * attention_mask[..., None]
        h[:, 0] = h.sum(1)
        return SimpleNamespace(last_hidden_state=h)

    enc = TorchEncoder.__new__(TorchEncoder)
    enc.torch, enc.model, enc.device, enc.dim = torch, model, "cpu", 8
    enc.tok = transformers.PreTrainedTokenizerFast(tokenizer_object=word_tokenizer(), pad_token="[PAD]")
    enc.pooling, enc.batch_size, enc.max_length = "cls", 8, 256
    texts = mixed_texts()
    np.testing.assert_allclose(enc.encode(texts), np.concatenate([enc.encode([t]) for t in texts]), rtol=0, atol=1e-5)
