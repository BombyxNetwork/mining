import re
import threading

import numpy as np
import torch
from torch import nn

from .quant import quant_rows

LINEAR_RE = re.compile(
    r"(?:"
    r"model\.(?:language_model\.)?layers\.(?P<dec_layer>\d+)\.(?:self_attn|mlp|linear_attn)\."
    r"(?P<dec_proj>q_proj|k_proj|v_proj|o_proj|qkv_proj|gate_proj|up_proj|down_proj|gate_up_proj|in_proj_qkv|in_proj_z|out_proj)"
    r"|"
    r"(?:(?:roberta|bert|model)\.)?encoder\.layer\.(?P<enc_layer>\d+)\."
    r"(?P<enc_proj>attention\.self\.(?:query|key|value)|attention\.output\.dense|intermediate\.dense|output\.dense)"
    r")$"
)
LAYOUTS = ("auto", "mixed", "all")
ALL_LAYOUT_FAMILIES = ("qwen3_5", "gemma2", "gemma3", "llama", "mistral", "phi3", "phi4", "deepseek", "xlm-roberta", "roberta", "bert")


class ReferenceBackend:

    def prepare(self, bt: np.ndarray):
        return bt

    def gemm(self, a: np.ndarray, bt: np.ndarray) -> np.ndarray:
        return (a.astype(np.int64) @ bt.astype(np.int64).T).astype(np.int32)


def cuda_gemm(native, a: torch.Tensor, w) -> torch.Tensor | None:
    if not a.is_cuda or not hasattr(native, "plain_cuda") or a.device.index not in (None, 0):
        return None
    m, k = a.shape
    if a.dtype != torch.int8 or k != w.k:
        raise ValueError("int7 activations must be an m×k int8 tensor")
    pad = -m % 32
    a = torch.nn.functional.pad(a, (0, 0, 0, pad)).contiguous()
    c = torch.empty((m, w.n), dtype=torch.int32, device=a.device)
    native.plain_cuda(a.data_ptr(), a.shape[0], m, w, c.data_ptr())
    return c


class PlainBackend:
    def __init__(self):
        import bombyx_native

        self._native = bombyx_native

    def gemm_device(self, a: torch.Tensor, w) -> torch.Tensor | None:
        return cuda_gemm(self._native, a, w)

    def prepare(self, bt: np.ndarray):
        return self._native.Weights(bt, *bt.shape)

    def gemm(self, a: np.ndarray, w) -> np.ndarray:
        return np.frombuffer(self._native.plain(a, w, a.shape[0]), dtype="<i4").reshape(a.shape[0], w.n)


def create_native_miner(native, **kwargs):
    try:
        return native.Miner(**kwargs)
    except TypeError as e:
        if "prove_threads" in kwargs and "prove_threads" in str(e):
            fallback = {k: v for k, v in kwargs.items() if k != "prove_threads"}
            return native.Miner(**fallback)
        raise


class MiningBackend:

    def __init__(self, miner):
        import bombyx_native

        self.miner = miner
        self._native = bombyx_native

    def gemm_device(self, a: torch.Tensor, w) -> torch.Tensor | None:
        if self._native.minable(a.shape[0], w.n, w.k):
            return None
        return cuda_gemm(self._native, a, w)

    def prepare(self, bt: np.ndarray):
        import bombyx_native

        return bombyx_native.Weights(bt, *bt.shape)

    def gemm(self, a: np.ndarray, w) -> np.ndarray:
        return np.frombuffer(self.miner.gemm(a, w, a.shape[0]), dtype="<i4").reshape(a.shape[0], w.n)


class GemmLog:

    def __init__(self, retain_history: bool = True, minable_fn=None):
        self.retain_history = retain_history
        self._minable_fn = minable_fn
        self.shapes: list[tuple[str, int, int, int]] = []
        self.entries: list[tuple[str, str, int, int, int]] = []
        self.phase: str = "prefill"
        self.total_gemms: int = 0
        self.minable_gemms: int = 0
        self.total_macs: int = 0
        self.minable_macs: int = 0
        self.prefill_gemms: int = 0
        self.decode_gemms: int = 0
        self.prefill_macs: int = 0
        self.decode_macs: int = 0
        self.minable_prefill_gemms: int = 0
        self.minable_decode_gemms: int = 0
        self.minable_prefill_macs: int = 0
        self.minable_decode_macs: int = 0
        self._lock = threading.Lock()

    def set_phase(self, phase: str):
        with self._lock:
            self.phase = phase

    def add(self, name: str, m: int, n: int, k: int):
        macs = m * n * k
        is_minable = bool(self._minable_fn(m, n, k)) if self._minable_fn is not None else False
        with self._lock:
            if self.retain_history:
                self.shapes.append((name, m, n, k))
                self.entries.append((self.phase, name, m, n, k))
            self.total_gemms += 1
            self.total_macs += macs
            if is_minable:
                self.minable_gemms += 1
                self.minable_macs += macs
            if self.phase == "decode":
                self.decode_gemms += 1
                self.decode_macs += macs
                if is_minable:
                    self.minable_decode_gemms += 1
                    self.minable_decode_macs += macs
            else:
                self.prefill_gemms += 1
                self.prefill_macs += macs
                if is_minable:
                    self.minable_prefill_gemms += 1
                    self.minable_prefill_macs += macs

    def summary(self) -> dict:
        with self._lock:
            return {
                "int7_gemms": self.total_gemms,
                "minable_gemms": self.minable_gemms,
                "int7_macs": self.total_macs,
                "minable_macs": self.minable_macs,
                "prefill_gemms": self.prefill_gemms,
                "decode_gemms": self.decode_gemms,
                "prefill_macs": self.prefill_macs,
                "decode_macs": self.decode_macs,
                "minable_prefill_gemms": self.minable_prefill_gemms,
                "minable_decode_gemms": self.minable_decode_gemms,
                "minable_prefill_macs": self.minable_prefill_macs,
                "minable_decode_macs": self.minable_decode_macs,
            }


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
        if self.log is not None:
            self.log.add(self.name, a_q.shape[0], self.out_features, self.in_features)
        device = getattr(self.backend, "gemm_device", None)
        c = device(a_q, self.w) if device is not None else None
        if c is None:
            c = torch.from_numpy(np.array(self.backend.gemm(a_q.cpu().numpy(), self.w), dtype=np.int32)).to(x.device)
        y = c.to(torch.float32) * a_scale * self.w_scale
        if self.bias is not None:
            y = y + self.bias.to(torch.float32)
        return y.to(dtype).reshape(*shape[:-1], self.out_features)


def scheme(name: str, num_layers: int, layout: str) -> bool:
    m = LINEAR_RE.match(name)
    if m is None:
        return False
    layer = int(m.group("dec_layer") or m.group("enc_layer"))
    proj = m.group("dec_proj") or m.group("enc_proj")
    if layout == "all":
        return True
    if layout != "mixed":
        raise ValueError(f"unknown layout {layout!r}")
    if proj == "down_proj":
        return False
    if proj in ("q_proj", "k_proj", "v_proj", "qkv_proj"):
        return layer >= num_layers // 2
    return True


def default_layout(model_type: str) -> str:
    mt = (model_type or "").lower()
    if mt.startswith(("qwen3_5", "xlm-roberta", "xlm_roberta", "roberta", "bert")):
        return "all"
    return "mixed"


def _text_config(config):
    return getattr(config, "text_config", config)


def patch_model(model: nn.Module, backend, layout: str = "auto", log: GemmLog | None = None) -> list[str]:
    cfg = _text_config(model.config)
    num_layers = cfg.num_hidden_layers
    if layout == "auto":
        layout = default_layout(getattr(cfg, "model_type", getattr(model.config, "model_type", "")))
    targets = [
        (n, mod)
        for n, mod in model.named_modules()
        if "visual" not in n and isinstance(mod, nn.Linear) and scheme(n, num_layers, layout)
    ]
    for name, lin in targets:
        parent_name, _, attr = name.rpartition(".")
        setattr(model.get_submodule(parent_name), attr, Int7Linear(lin, backend, name, log))
    return [n for n, _ in targets]
