"""An encoder's id names the model, never the library that runs it. Up to 0.8.0 a PyTorch encoder's id hashed the
config as transformers writes it out, its own version included, so each update of transformers looked like a change of
encoder: every trained question lost its student and learned again."""
import hashlib
import json
import sys
import types
from fnmatch import fnmatchcase

import pytest

from jevstiller import Admission, Config, HashEncoder, TaskManager
from jevstiller.encoders import IMAGE_MODELS, TIERS
from jevstiller.encoders._hub import CHECKPOINT_IDS, REVISIONS, checkpoint_id, former_ids

QUESTION, LABELS = "Which team handles this?", ["billing", "technical", "cancellation", "sales", "other"]
SMALL = "torch:BAAI/bge-small-en-v1.5:cls:256"
NOW, BEFORE = f"{SMALL}:4ae559d7", f"{SMALL}:fdbb9ac4"      # 0.8.0's ids with transformers 5.17.0 and 5.27.1


def _transformers(version: str) -> types.SimpleNamespace:
    """A stand-in for transformers, whose configs say which version wrote them, as the real ones do."""
    class Model:
        config = types.SimpleNamespace(hidden_size=4, to_json_string=lambda: json.dumps({"transformers_version": version}))
        from_pretrained = classmethod(lambda cls, name, **kw: cls())
        to = eval = lambda self, *args: self

        def parameters(self):
            return []

    logging = types.SimpleNamespace(get_verbosity=lambda: 0, set_verbosity_error=lambda: None,
                                    set_verbosity=lambda level: None)
    return types.SimpleNamespace(AutoModel=Model, AutoTokenizer=Model, SiglipVisionModel=Model,
                                 utils=types.SimpleNamespace(logging=logging))


def test_updating_transformers_keeps_the_ids(monkeypatch, tmp_path):
    """Text and images, and the ids are the ones 0.8.0 gave with its lock file, so a GPU image keeps its lineage."""
    import huggingface_hub
    preprocessor = tmp_path / "preprocessor_config.json"
    preprocessor.write_text(json.dumps({"size": {"height": 224, "width": 224}}))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, file, **kw: str(preprocessor))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=bool)))
    from jevstiller.encoders._hf import TorchEncoder
    from jevstiller.encoders._image import TorchImageEncoder
    ids = []
    for version in ("5.17.0", "5.27.1"):
        library = _transformers(version)
        monkeypatch.setitem(sys.modules, "transformers", library)
        monkeypatch.setitem(sys.modules, "transformers.utils", library.utils)
        ids.append((TorchEncoder("BAAI/bge-small-en-v1.5", device="cpu").id,
                    TorchImageEncoder("google/siglip-so400m-patch14-384", device="cpu").id))
    assert ids[0] == ids[1]
    assert ids[0][0] == NOW and ids[0][1].endswith(":86dc50f4")


def test_each_shipped_checkpoint_has_its_own_id():
    """The recorded ids belong to commits that are pinned now. With a mistyped commit, every question of that model
    would silently start over."""
    assert set(CHECKPOINT_IDS) <= set(REVISIONS.values())
    shipped = {torch for torch, _ in TIERS.values()} | {m["torch"] for m in IMAGE_MODELS.values() if m["torch"]}
    assert len({checkpoint_id(repo) for repo in shipped}) == len(shipped)


def test_a_changed_pin_is_another_encoder(monkeypatch):
    monkeypatch.setitem(REVISIONS, "BAAI/bge-small-en-v1.5", "0123456789abcdef" + "0" * 24)
    assert checkpoint_id("BAAI/bge-small-en-v1.5") == "0123456789ab"
    assert not fnmatchcase(NOW, former_ids(f"{SMALL}:0123456789ab"))


def test_a_model_of_your_own_is_named_by_its_config(monkeypatch, tmp_path):
    """A `torch:<model>` spec: a directory, or a repo's main branch."""
    import huggingface_hub
    config = tmp_path / "config.json"
    config.write_text('{"hidden_size": 4}')
    first = checkpoint_id(str(tmp_path))
    assert first == hashlib.sha256(config.read_bytes()).hexdigest()[:12]
    asked = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda repo, file, revision=None: asked.append((repo, file, revision)) or str(config))
    assert checkpoint_id("someone/their-model") == first
    assert asked == [("someone/their-model", "config.json", None)]
    config.write_text('{"hidden_size": 8}')
    assert checkpoint_id(str(tmp_path)) != first


@pytest.mark.parametrize("other", [
    "onnx:Xenova/bge-small-en-v1.5:cls:256:4ae559d7", "torch:BAAI/bge-base-en-v1.5:cls:256:1e26d53b",
    "torch:BAAI/bge-small-en-v1.5:mean:256:4ae559d7", "torch:BAAI/bge-small-en-v1.5:cls:512:4ae559d7",
    f"{SMALL}:0123456789ab", f"precomputed:{NOW}", "hash:512"])
def test_only_the_same_encoder_has_the_former_ids(other):
    assert fnmatchcase(BEFORE, former_ids(NOW))
    assert not fnmatchcase(other, former_ids(NOW)) and not fnmatchcase(BEFORE, former_ids(other))


def test_former_ids_of_an_image_encoder():
    model = "torch-image:google/siglip-so400m-patch14-384"
    former = former_ids(f"{model}:abd63e:86dc50f4")
    assert fnmatchcase(f"{model}:abd63e:4e6ef5d6", former)
    assert not fnmatchcase(f"{model}:643e58:4e6ef5d6", former)              # images prepared in another way


def _encoder(encoder_id: str, dim: int = 512) -> HashEncoder:
    enc = HashEncoder(dim=dim)
    enc.id = encoder_id
    return enc


def _manager(tmp_path, teacher, encoder) -> TaskManager:
    cfg = Config(audit_rate=0.05, min_train_samples=400, min_samples_per_class=20, min_calib_samples=150,
                 min_new_samples=10**9, shadow_min_samples=150, training="inline", train_threads=1)
    return TaskManager(tmp_path, teacher, encoder, cfg, admission=Admission(1), target_agreement=0.9,
                       janitor_interval_s=3600)


def _ask(m, world, n: int) -> bool:
    """Whether any of `n` requests was answered locally."""
    results = m.classify("acme", QUESTION, LABELS, [t for t, _ in world.sample(n)])
    return any(r.source.startswith("student") for r in results)


def _train(tmp_path, teacher, world, encoder) -> tuple[str, int]:
    """Ask the question until `encoder` has a student in production: its key, and the rows for the next one."""
    m = _manager(tmp_path, teacher, encoder)
    assert any(_ask(m, world, 200) for _ in range(30))
    key = m.resolve("acme", QUESTION, LABELS)[0]
    rows = _rows(m.engine(key))
    m.close()
    return key, rows


def _rows(engine) -> int:
    """Rows the engine would train and calibrate the next student on."""
    args = (engine.task.version, engine.encoder.id, engine.labels, engine.encoder.dim, None, engine._since_id)
    return len(engine.store.training_set(*args)[0]) + len(engine.store.calib_set(*args)[0])


def test_a_question_trained_under_a_former_id_goes_on(tmp_path, teacher, world):
    """0.8.0 with a transformers other than the lock file's: the student is served, and its rows train the next."""
    key, rows = _train(tmp_path, teacher, world, _encoder(BEFORE))
    m = _manager(tmp_path, teacher, _encoder(NOW))
    e = m.engine(key)
    assert e._prod is not None and e._prod.meta["encoder"] == BEFORE
    assert e.store.last_event(("encoder_changed",)) is None
    assert _rows(e) == rows > 0
    assert _ask(m, world, 200)
    m.close()


def test_learning_again_under_a_former_id_goes_on(tmp_path, teacher, world):
    """A question that changed encoder on 0.8.0 and hasn't trained yet keeps what it recorded since the change."""
    key, _ = _train(tmp_path, teacher, world, HashEncoder(dim=256))                    # the CPU encoder, say
    for encoder_id in (BEFORE, NOW):
        m = _manager(tmp_path, teacher, _encoder(encoder_id))
        assert not _ask(m, world, 50)
        e = m.engine(key)
        assert e._prod is None and e.store.last_event(("encoder_changed",))["encoder"] == BEFORE
        rows = _rows(e)
        m.close()
    assert rows == 100
