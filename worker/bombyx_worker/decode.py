import torch

from .openai import Request


def pick(logits: torch.Tensor, req: Request, gen: torch.Generator) -> int:
    if req.temperature == 0:
        return int(logits.argmax())
    probs, order = torch.softmax(logits.to(torch.float32) / req.temperature, dim=-1).sort(descending=True, stable=True)
    probs = torch.where(probs.cumsum(-1) - probs < req.top_p, probs, 0.0)
    return int(order[torch.multinomial(probs, 1, generator=gen)])


def cut_at_stop(text: str, stop: tuple[str, ...]) -> str | None:
    hits = [i for i in (text.find(s) for s in stop) if i >= 0]
    return text[: min(hits)] if hits else None


@torch.inference_mode()
def generate(model, input_ids, attention_mask, reqs: list[Request], eos: set[int], detok) -> list[tuple[str, str]]:
    gens = [torch.Generator().manual_seed(r.seed % 2**63) for r in reqs]
    tokens: list[list[int]] = [[] for _ in reqs]
    done: list[tuple[str, str] | None] = [None] * len(reqs)
    filler = min(eos, default=0)
    ids, mask, cache = input_ids, attention_mask, None
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    while True:
        out = model(
            input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1
        )
        cache = out.past_key_values
        step = [filler] * len(reqs)
        for i, req in enumerate(reqs):
            if done[i] is not None:
                continue
            t = pick(out.logits[i, -1], req, gens[i])
            if t in eos:
                done[i] = (detok(tokens[i]), "stop")
                continue
            tokens[i].append(t)
            step[i] = t
            cut = cut_at_stop(detok(tokens[i]), req.stop) if req.stop else None
            if cut is not None:
                done[i] = (cut, "stop")
            elif len(tokens[i]) >= req.max_out:
                done[i] = (detok(tokens[i]), "length")
        if all(d is not None for d in done):
            return done
        ids = torch.tensor(step).unsqueeze(1)
        mask = torch.cat([mask, mask.new_ones(len(reqs), 1)], dim=1)
        pos = pos[:, -1:] + 1
