"""Model files from the Hugging Face Hub, with an error that names what is missing when one can't be had."""
from __future__ import annotations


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


def hub_file(repo: str, file: str, backend: str = "onnx") -> str:
    """The local path of `file` in `repo`, downloaded unless it is cached (as `hf_hub_download`)."""
    from huggingface_hub import hf_hub_download
    try:
        from huggingface_hub.errors import LocalEntryNotFoundError
    except ImportError:                                 # huggingface_hub before 0.24
        from huggingface_hub.utils import LocalEntryNotFoundError
    try:
        return hf_hub_download(repo, file)
    except LocalEntryNotFoundError:
        raise ModelNotAvailable(repo, offline(), backend) from None


def require_cached(repo: str, backend: str = "torch") -> None:
    """With `HF_HUB_OFFLINE` set, fail clearly before transformers does, if `repo` isn't cached at all."""
    if not offline():
        return
    from huggingface_hub import try_to_load_from_cache
    if not isinstance(try_to_load_from_cache(repo, "config.json"), str):
        raise ModelNotAvailable(repo, True, backend)
