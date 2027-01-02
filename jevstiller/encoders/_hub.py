"""Model files from the Hugging Face Hub, with an error that names what is missing when one can't be had."""
from __future__ import annotations

import hashlib
import mmap
import re
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

# The commit of every model the encoders ship with (`TIERS` and `IMAGE_MODELS`): a download gets the files the
# benchmarks measured, not whatever the repo's main branch holds later (security audit runs 4 and 5). Changing a pin
# changes the model, so its encoder id and lineage (an ONNX id hashes the model file; for PyTorch, `checkpoint_id`).
# A repo that isn't listed, from an `onnx:<repo>` or `torch:<model>` spec, follows its main branch.
REVISIONS = {
    # text: TIERS (PyTorch checkpoint, ONNX export)
    "BAAI/bge-small-en-v1.5": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "BAAI/bge-base-en-v1.5": "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
    "BAAI/bge-large-en-v1.5": "d4aa6901d3a41ba39fb536a557fa166f842b0e09",
    "Xenova/bge-small-en-v1.5": "ea104dacec62c0de699686887e3f920caeb4f3e3",
    "Xenova/bge-base-en-v1.5": "4d6cd88e18e51a5e020c2c305726d76ada9c03cf",
    "Xenova/bge-large-en-v1.5": "dfeef6070b90658e1b391a6940efdb0925c1de6f",
    # images: IMAGE_MODELS
    "google/siglip-base-patch16-224": "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
    "google/siglip-base-patch16-384": "41aec1c83b32e0a6fca20ad88ba058aa5b5ea394",
    "google/siglip-large-patch16-256": "d0da9f876e7d66b4e250cd2450c3ba2ce735e447",
    "google/siglip-so400m-patch14-384": "9fdffc58afc957d1a03a25b10dba0329ab15c2a3",
    "Xenova/siglip-base-patch16-224": "4649052661e53c7000355844105f8a1792088239",
    "Xenova/siglip-base-patch16-384": "055b1a29f65a948093690309b082c8732095a39a",
    "Xenova/siglip-large-patch16-256": "b7198510b3183437dd7ba3301208b171e7942708",
    "Xenova/clip-vit-base-patch32": "d15189d7028b43f1d3e65039190477f6af591c2a",
}

# What each PyTorch checkpoint above is called in its encoder's id, by commit. Up to 0.8.0 that was a hash of the
# config as transformers writes it out, its own version included, so after every update of transformers the encoder
# looked like another one and every trained question started over. These are the hashes from transformers 5.17.0, the
# version in the lock file of every release up to 0.8.0. A new model or a changed pin needs no entry
# (`checkpoint_id`).
CHECKPOINT_IDS = {
    "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a": "4ae559d7",      # bge-small
    "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a": "1e26d53b",      # bge-base
    "d4aa6901d3a41ba39fb536a557fa166f842b0e09": "d0b22bb5",      # bge-large
    "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed": "d7712594",      # siglip
    "41aec1c83b32e0a6fca20ad88ba058aa5b5ea394": "89d0da75",      # siglip-384
    "d0da9f876e7d66b4e250cd2450c3ba2ce735e447": "6fe4b8da",      # siglip-large
    "9fdffc58afc957d1a03a25b10dba0329ab15c2a3": "86dc50f4",      # siglip-so400m
}

# Where an ONNX model names a file that holds some of its weights: an entry "location" in a tensor's `external_data`,
# as protobuf writes it. The name follows, and the last byte here is its length.
WEIGHTS_FILE = re.compile(rb"j.\n\x08location\x12(.)", re.DOTALL)


def revision(repo: str) -> str | None:
    """The pinned commit of `repo`, or None (its main branch) for a repo jevstiller doesn't ship."""
    return REVISIONS.get(repo)


def checkpoint_id(model: str) -> str:
    """What a PyTorch checkpoint is called in its encoder's id. It depends on the model's files, never on the library
    that loads them: the commit of a pinned model, and for any other (a repo's main branch, a directory) a hash of its
    config.json, so new weights behind the same config.json go unnoticed there."""
    rev = revision(model)
    if rev:
        return CHECKPOINT_IDS.get(rev, rev[:12])
    local = Path(model, "config.json")                  # a directory, as transformers looks for one first
    config = local if local.is_file() else Path(hub_file(model, "config.json", "torch"))
    return hashlib.sha256(config.read_bytes()).hexdigest()[:12]


def former_ids(encoder_id: str) -> str:
    """The ids this encoder had up to 0.8.0, one per version of transformers, as a pattern for `fnmatchcase` and
    SQLite's GLOB. Those releases all loaded the commits in CHECKPOINT_IDS, so rows and students under such an id are
    this encoder's. "" (matches no id) for ONNX, a model jevstiller doesn't ship, and a pin changed since."""
    name, _, checkpoint = encoder_id.rpartition(":")
    return f"{name}:{'[0-9a-f]' * 8}" if checkpoint in CHECKPOINT_IDS.values() else ""


class ModelNotAvailable(FileNotFoundError):
    """A model the encoder needs isn't in the local cache, and can't be downloaded: `HF_HUB_OFFLINE` is set (as in a
    Docker image with its models baked in), or the Hub can't be reached."""

    def __init__(self, repo: str, offline: bool, backend: str = "onnx"):
        self.repo, self.offline, self.backend = repo, offline, backend
        why = ("HF_HUB_OFFLINE is set, so nothing is downloaded" if offline
               else "it can't be downloaded: the Hugging Face Hub can't be reached")
        super().__init__(f"{repo} isn't in the local model cache ({cache_dir()}), and {why}")


def offline() -> bool:
    from huggingface_hub import constants
    return bool(constants.HF_HUB_OFFLINE)


def cache_dir() -> str:
    from huggingface_hub import constants
    return str(getattr(constants, "HF_HUB_CACHE", None) or constants.HUGGINGFACE_HUB_CACHE)


def cached_file(repo: str, file: str) -> str | None:
    """The local path of `file` if the cache holds it at the repo's pinned commit, where it can't change, so there is
    nothing to ask the Hub. None for a repo that isn't pinned: its main branch may have moved on."""
    from huggingface_hub import try_to_load_from_cache
    rev = revision(repo)
    path = try_to_load_from_cache(repo, file, revision=rev) if rev else None
    return path if isinstance(path, str) else None


def hub_file(repo: str, file: str, backend: str = "onnx") -> str:
    """The local path of `file` in `repo` at its pinned commit, downloaded unless cached. `hf_hub_download` isn't asked
    for a cached file, because it may contact the Hub first (since 1.19 for a list of AI agents, once a day)."""
    path = cached_file(repo, file)
    if path:
        return path
    from huggingface_hub import hf_hub_download
    try:
        from huggingface_hub.errors import LocalEntryNotFoundError
    except ImportError:                                 # huggingface_hub before 0.24
        from huggingface_hub.utils import LocalEntryNotFoundError
    try:
        return hf_hub_download(repo, file, revision=revision(repo))
    except LocalEntryNotFoundError:
        raise ModelNotAvailable(repo, offline(), backend) from None


def onnx_file(repo: str, file: str) -> str:
    """`hub_file` for an ONNX model, and for the files beside it that hold its weights, if it has any (models over 2 GB
    must). The model file names them, so the Hub isn't asked for one that doesn't exist. Up to 0.9.2 every start asked
    for two, because the cache can't answer for a missing file: 13 minutes behind a firewall that drops packets."""
    path, weights = hub_file(repo, file), set()
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as model:
        for found in WEIGHTS_FILE.finditer(model):
            weights.add(model[found.end():found.end() + found[1][0]].decode())
    for name in sorted(weights):
        hub_file(repo, str(PurePosixPath(file).parent / name))
    return path


def load_from(repo: str, files: Iterable[str]) -> str:
    """Where transformers is to load `repo` from: the folder in the cache, if that holds all of `files` at the pinned
    commit, or else the Hub, by name. Given a folder, it asks the Hub nothing. Given a name, it asks for a list of the
    model's files at every start (since 4.53), and version 5 fails if no answer comes, even with the model cached."""
    paths = [cached_file(repo, f) for f in files]
    return str(Path(paths[0]).parent) if all(paths) else repo


def require_cached(repo: str, backend: str = "torch") -> None:
    """With `HF_HUB_OFFLINE` set, fail clearly before transformers does if `repo` isn't cached at its pinned commit."""
    if not offline():
        return
    from huggingface_hub import try_to_load_from_cache
    if not isinstance(try_to_load_from_cache(repo, "config.json", revision=revision(repo)), str):
        raise ModelNotAvailable(repo, True, backend)
