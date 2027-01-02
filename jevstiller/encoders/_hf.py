"""PyTorch encoder over Hugging Face checkpoints. CUDA if available."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .._cpus import usable_cpus

# what transformers loads of a text model that jevstiller ships
FILES = ("config.json", "model.safetensors", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
         "vocab.txt")


def cap_threads(torch) -> None:
    """At most one PyTorch thread per CPU this process may use, for the whole process. PyTorch starts one per core and
    doesn't look at a container's CPU limit: its threads used up the container's CPU time, and then every text waited
    for the next period (as in `_onnx.session_options`)."""
    cpus = usable_cpus()
    if torch.get_num_threads() > cpus:
        torch.set_num_threads(cpus)


def default_pooling(model_name: str) -> str:
    return "cls" if "bge" in model_name.lower() else "mean"


def length_batches(texts: Sequence[str], batch_size: int) -> list[list[int]]:
    """Indices of `texts` in batches of similar length, shortest first. A batch is padded to its longest text, so in
    arrival order short texts pay for the long ones beside them; sorted, each batch pads only to its own.
    Characters stand in for tokens: no second tokenisation."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    return [order[s:s + batch_size] for s in range(0, len(order), batch_size)]


class TorchEncoder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", device: str = "auto",
                 pooling: str | None = None, max_length: int = 256, batch_size: int = 64):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.model_name = model_name
        self.pooling = pooling or default_pooling(model_name)
        self.max_length, self.batch_size = max_length, batch_size
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            cap_threads(torch)
        self.device = device
        from ._hub import checkpoint_id, load_from, require_cached, revision
        require_cached(model_name)
        source, rev = load_from(model_name, FILES), revision(model_name)
        self.tok = AutoTokenizer.from_pretrained(source, revision=rev)
        self.model = AutoModel.from_pretrained(source, revision=rev).to(device).eval()
        self.dim = int(self.model.config.hidden_size)
        self.id = f"torch:{model_name}:{self.pooling}:{max_length}:{checkpoint_id(model_name)}"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        torch = self.torch
        out = np.empty((len(texts), self.dim), dtype=np.float32)
        with torch.inference_mode():
            for idx in length_batches(texts, self.batch_size):
                b = self.tok([texts[i] for i in idx], padding=True, truncation=True,
                             max_length=self.max_length, return_tensors="pt").to(self.device)
                with torch.autocast(device_type="cuda", enabled=self.device.startswith("cuda")):
                    h = self.model(**b).last_hidden_state
                if self.pooling == "cls":
                    e = h[:, 0]
                else:
                    m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
                    e = (h * m).sum(1) / m.sum(1).clamp(min=1e-6)
                e = torch.nn.functional.normalize(e.float(), dim=-1)
                out[idx] = e.cpu().numpy()
        return out
