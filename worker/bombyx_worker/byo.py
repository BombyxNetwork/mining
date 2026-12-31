from contextlib import contextmanager
import os
import re
from typing import Any

import numpy as np
import torch
from torch import nn

from .economy import summarize_gemm_economy
from .linear import (
    LAYOUTS,
    GemmLog,
    Int7Linear,
    MiningBackend,
    PlainBackend,
    ReferenceBackend,
    create_native_miner,
    default_layout,
    patch_model,
)
from .quant import quant_rows

VLLM_CLASS_NAMES = frozenset(
    {
        "QKVParallelLinear",
        "MergedColumnParallelLinear",
        "ColumnParallelLinear",
        "RowParallelLinear",
        "ReplicatedLinear",
    }
)
VLLM_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _default_minable(m: int, n: int, k: int) -> bool:
    try:
        import bombyx_native

        return bool(bombyx_native.minable(m, n, k))
    except ImportError:
        return m >= 74 and n >= 74 and 1024 <= k <= 65536 and k % 64 == 0


class VllmInt7Linear(nn.Module):
    def __init__(self, mod: nn.Module, backend, name: str = "", log: GemmLog | None = None):
        super().__init__()
        weight = mod.weight.detach()
        if weight.ndim != 2:
            raise ValueError(f"{name}: expected 2D weight, got shape {tuple(weight.shape)}")
        w_q, w_scale = quant_rows(weight)
        self.w = backend.prepare(np.ascontiguousarray(w_q.cpu().numpy()))
        self.register_buffer("w_scale", w_scale.reshape(1, -1).to(weight.device), persistent=False)
        bias = getattr(mod, "bias", None)
        self.bias = None if bias is None else nn.Parameter(bias.detach().clone(), requires_grad=False)
        self.skip_bias_add = bool(getattr(mod, "skip_bias_add", False))
        self.return_bias = bool(getattr(mod, "return_bias", True))
        self.out_features, self.in_features = int(weight.shape[0]), int(weight.shape[1])
        self.backend, self.name, self.log = backend, name, log

    def forward(self, x: torch.Tensor):
        shape, dtype = x.shape, x.dtype
        a_q, a_scale = quant_rows(x.reshape(-1, self.in_features))
        if self.log is not None:
            self.log.add(self.name, a_q.shape[0], self.out_features, self.in_features)
        device = getattr(self.backend, "gemm_device", None)
        c = device(a_q, self.w) if device is not None else None
        if c is None:
            c = torch.from_numpy(np.array(self.backend.gemm(a_q.cpu().numpy(), self.w), dtype=np.int32)).to(x.device)
        y = c.to(torch.float32) * a_scale * self.w_scale.to(x.device)
        output_bias = self.bias if (self.bias is not None and self.skip_bias_add) else None
        if self.bias is not None and not self.skip_bias_add:
            y = y + self.bias.to(device=x.device, dtype=torch.float32)
        out = y.to(dtype).reshape(*shape[:-1], self.out_features)
        if self.return_bias:
            return out, output_bias
        return out


def _is_vllm_linear(mod: nn.Module) -> bool:
    if type(mod).__name__ not in VLLM_CLASS_NAMES:
        return False
    weight = getattr(mod, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        return False
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    tp_size = getattr(mod, "tp_size", 1)
    return tp_size == 1


def patch_vllm_model(model: nn.Module, backend, layout: str = "auto", log: GemmLog | None = None) -> list[str]:
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}")
    patched = patch_model(model, backend, layout, log) if hasattr(model, "config") and hasattr(model.config, "num_hidden_layers") else []
    patched_set = set(patched)
    vllm_targets = [
        (name, mod)
        for name, mod in model.named_modules()
        if name not in patched_set and _is_vllm_linear(mod)
    ]
    for name, mod in vllm_targets:
        if layout == "mixed" and name.endswith("down_proj"):
            continue
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, VllmInt7Linear(mod, backend, name, log))
        patched.append(name)
    return patched


class BombyxMiner:
    def __init__(
        self,
        *,
        backend: str = "mining",
        rpc: str | None = None,
        payee: str | None = None,
        rpc_cookie: str | None = None,
        rpc_user: str | None = None,
        rpc_password_file: str | None = None,
        pool: str | None = None,
        pool_id: str | None = None,
        key: str | None = None,
        worker: str = "",
        plain_shares: bool = False,
        refresh_ms: int = 500,
        prove_threads: int | None = None,
        proof_wait_s: float = 120.0,
    ):
        if backend not in ("mining", "plain", "reference"):
            raise ValueError(f"unknown backend {backend!r}")
        if plain_shares and not pool:
            raise ValueError("plain_shares=True requires pool mode")
        self.backend_name = backend
        self.plain_shares = plain_shares
        self.proof_wait_s = proof_wait_s
        self.log = GemmLog(retain_history=False, minable_fn=_default_minable)
        self.patched_layers: list[str] = []
        self._native_miner = None
        if backend == "reference":
            self.backend: Any = ReferenceBackend()
        elif backend == "plain":
            self.backend = PlainBackend()
        else:
            import bombyx_native

            threads = (
                prove_threads
                if prove_threads is not None
                else max(1, min(8, (os.cpu_count() or 1) - 2))
                if torch.cuda.is_available()
                else 0
            )
            if rpc:
                self._native_miner = create_native_miner(
                    bombyx_native,
                    rpc=rpc,
                    payee=payee,
                    refresh_ms=refresh_ms,
                    rpc_cookie=rpc_cookie,
                    rpc_user=rpc_user,
                    rpc_password_file=rpc_password_file,
                    prove_threads=threads,
                )
            elif pool:
                self._native_miner = create_native_miner(
                    bombyx_native,
                    pool=pool,
                    pool_id=pool_id,
                    key=key,
                    refresh_ms=refresh_ms,
                    worker=worker,
                    plain_shares=plain_shares,
                    prove_threads=threads,
                )
            else:
                raise ValueError("mining backend requires rpc/payee (solo) or pool/key (pool)")
            self.backend = MiningBackend(self._native_miner)

    def patch(self, model: nn.Module, layout: str = "auto", vllm: bool = False) -> list[str]:
        if vllm:
            names = patch_vllm_model(model, self.backend, layout=layout, log=self.log)
        else:
            if layout == "auto":
                model_type = getattr(getattr(model, "config", None), "model_type", "")
                layout = default_layout(model_type)
            names = patch_model(model, self.backend, layout=layout, log=self.log)
        self.patched_layers.extend(names)
        return names

    @contextmanager
    def phase(self, name: str):
        prev = self.log.phase
        self.log.set_phase(name)
        try:
            yield
        finally:
            self.log.set_phase(prev)

    def stats(self) -> dict:
        s = self.log.summary()
        prefill_ratio = round(s["minable_prefill_macs"] / s["prefill_macs"], 4) if s["prefill_macs"] else 0.0
        decode_ratio = round(s["minable_decode_macs"] / s["decode_macs"], 4) if s["decode_macs"] else 0.0
        out = {
            "backend": self.backend_name,
            "plain_shares": self.plain_shares,
            "patched_layers": len(self.patched_layers),
            "int7_gemms": s["int7_gemms"],
            "minable_gemms": s["minable_gemms"],
            "int7_macs": s["int7_macs"],
            "minable_macs": s["minable_macs"],
            "prefill_minable_ratio": prefill_ratio,
            "decode_minable_ratio": decode_ratio,
            "prefill_gemms": s["prefill_gemms"],
            "decode_gemms": s["decode_gemms"],
            "prefill_macs": s["prefill_macs"],
            "decode_macs": s["decode_macs"],
            "minable_prefill_gemms": s["minable_prefill_gemms"],
            "minable_decode_gemms": s["minable_decode_gemms"],
            "minable_prefill_macs": s["minable_prefill_macs"],
            "minable_decode_macs": s["minable_decode_macs"],
        }
        if self._native_miner is not None:
            out["miner"] = self._native_miner.stats()
        return out

    def drain(self, timeout_s: float | None = None) -> bool:
        if self._native_miner is None:
            return True
        wait = self.proof_wait_s if timeout_s is None else timeout_s
        return bool(self._native_miner.wait_idle(wait))

    def close(self) -> None:
        self.drain()

    def __enter__(self) -> "BombyxMiner":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def enable_pouw_mining(model: nn.Module, *, layout: str = "auto", vllm: bool = False, **kwargs) -> BombyxMiner:
    miner = BombyxMiner(**kwargs)
    miner.patch(model, layout=layout, vllm=vllm)
    return miner
