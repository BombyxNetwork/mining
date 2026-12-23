import re
import threading

import numpy as np
import torch
from torch import nn

from .quant import quant_rows

LINEAR_RE = re.compile(
    r"model\.layers\.(\d+)\.(?:self_attn|mlp|linear_attn)\."
    r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|out_proj)$"
)
LAYOUTS = ("auto", "mixed", "all")


class ReferenceBackend:

    def prepare(self, bt: np.ndarray):
        return bt

    def gemm(self, a: np.ndarray, bt: np.ndarray) -> np.ndarray:
        return (a.astype(np.int64) @ bt.astype(np.int64).T).astype(np.int32)


class PlainBackend:
    def __init__(self):
        import bombyx_native

        self._native = bombyx_native

    def prepare(self, bt: np.ndarray):
        return self._native.Weights(bt, *bt.shape)

    def gemm(self, a: np.ndarray, w) -> np.ndarray:
        return np.frombuffer(self._native.plain(a, w, a.shape[0]), dtype="<i4").reshape(a.shape[0], w.n)


class MiningBackend:

    def __init__(self, miner):
        self.miner = miner

    def prepare(self, bt: np.ndarray):
        import bombyx_native

        return bombyx_native.Weights(bt, *bt.shape)

    def gemm(self, a: np.ndarray, w) -> np.ndarray:
        return np.frombuffer(self.miner.gemm(a, w, a.shape[0]), dtype="<i4").reshape(a.shape[0], w.n)


class GemmLog:

    def __init__(self):
        self.shapes: list[tuple[str, int, int, int]] = []
        self._lock = threading.Lock()

    def add(self, name: str, m: int, n: int, k: int):
        with self._lock:
            self.shapes.append((name, m, n, k))


class Int7Linear(nn.Module):
    def __init__(self, linear: nn.Linear, backend, name: str = "", log: GemmLog | None = None):
        super().__init__()
        w_q, w_scale = quant_rows(linear.weight.detach())
        self.w = backend.prepare(np.ascontiguousarray(w_q.numpy()))
        self.register_buffer("w_scale", w_scale.reshape(1, -1), persistent=False)
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.backend, self.name, self.log = backend, name, log

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape, dtype = x.shape, x.dtype
        a_q, a_scale = quant_rows(x.reshape(-1, self.in_features))
        a = a_q.numpy()
        if self.log is not None:
            self.log.add(self.name, a.shape[0], self.out_features, self.in_features)
        c = torch.from_numpy(np.array(self.backend.gemm(a, self.w), dtype=np.int32))
        y = c.to(torch.float32) * a_scale * self.w_scale
        if self.bias is not None:
            y = y + self.bias.to(torch.float32)
        return y.to(dtype).reshape(*shape[:-1], self.out_features)


def scheme(name: str, num_layers: int, layout: str) -> bool:
    m = LINEAR_RE.match(name)
    if m is None:
        return False
    layer, proj = int(m.group(1)), m.group(2)
    if layout == "all":
        return True
    if layout != "mixed":
        raise ValueError(f"unknown layout {layout!r}")
    if proj == "down_proj":
        return False
    if proj in ("q_proj", "k_proj", "v_proj"):
        return layer >= num_layers // 2
    return True


def default_layout(model_type: str) -> str:
    return "all" if model_type.startswith("qwen3_5") else "mixed"


def patch_model(model: nn.Module, backend, layout: str = "auto", log: GemmLog | None = None) -> list[str]:
    num_layers = model.config.num_hidden_layers
    if layout == "auto":
        layout = default_layout(model.config.model_type)
    targets = [(n, mod) for n, mod in model.named_modules() if isinstance(mod, nn.Linear) and scheme(n, num_layers, layout)]
    for name, lin in targets:
        parent_name, _, attr = name.rpartition(".")
        setattr(model.get_submodule(parent_name), attr, Int7Linear(lin, backend, name, log))
    return [n for n, _ in targets]
