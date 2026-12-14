import torch

INT7_MAX = 63


def quant_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x32 = x.to(torch.float32)
    scale = x32.abs().amax(dim=1, keepdim=True) / INT7_MAX
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.round(x32 / scale).clamp_(-INT7_MAX, INT7_MAX).to(torch.int8).contiguous()
    return q, scale
