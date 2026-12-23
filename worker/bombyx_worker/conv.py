import torch
from torch.nn import functional as F
from transformers.activations import ACT2FN


def depthwise(x: torch.Tensor, weight: torch.Tensor, bias, activation, dilation: int = 1) -> torch.Tensor:
    k = weight.shape[-1]
    n = x.shape[-1] - (k - 1) * dilation
    x, w = x.float(), weight.float()
    out = sum(x[..., j * dilation : j * dilation + n] * w[:, j, None] for j in range(k))
    if bias is not None:
        out = out + bias.float()[:, None]
    return out if activation is None else ACT2FN[activation](out)


def conv1d_update(hidden_states, conv_state, weight, bias=None, activation=None):
    seq_len, state_len = hidden_states.shape[-1], conv_state.shape[-1]
    x = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    conv_state.copy_(x[:, :, -state_len:])
    return depthwise(x, weight, bias, activation)[:, :, -seq_len:].to(hidden_states.dtype)


def conv1d_fn(hidden_states, weight, bias=None, activation=None, dilation=1, **kwargs):
    seq_len = hidden_states.shape[-1]
    x = F.pad(hidden_states.to(weight.dtype), ((weight.shape[-1] - 1) * dilation, 0))
    return depthwise(x, weight, bias, activation, dilation)[:, :, :seq_len].to(hidden_states.dtype)


def install(model_type: str) -> bool:
    if not model_type.startswith("qwen3_5"):
        return False
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    for name in ("causal_conv1d_update", "causal_conv1d_fn"):
        if not callable(getattr(m, name, None)):
            raise RuntimeError(f"transformers qwen3_5 has no {name}; update bombyx_worker.conv")
    m.causal_conv1d_update, m.causal_conv1d_fn = conv1d_update, conv1d_fn
    return True
