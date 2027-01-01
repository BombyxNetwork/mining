import torch

from .openai import Request


def pick(logits: torch.Tensor, req: Request, gen: torch.Generator) -> int:
    if req.temperature < 1e-5:
        return int(logits.argmax())
    scaled = logits.to(torch.float32)
    scaled = (scaled - scaled.max()) / req.temperature
    probs, order = torch.softmax(scaled, dim=-1).sort(descending=True, stable=True)
    probs = torch.where(probs.cumsum(-1) - probs < req.top_p, probs, 0.0)
    return int(order[torch.multinomial(probs, 1, generator=gen)])


def cut_at_stop(text: str, stop: tuple[str, ...]) -> str | None:
    hits = [i for i in (text.find(s) for s in stop) if i >= 0]
    return text[: min(hits)] if hits else None


def safe_stream_prefix(text: str, stop: tuple[str, ...]) -> str:
    """Return the longest prefix of `text` safe to stream before the next token arrives."""
    end = len(text)
    while end > 0 and text[end - 1] == "\ufffd":
        end -= 1
    safe = text[:end]
    if stop and safe:
        max_len = max((len(s) for s in stop), default=0)
        tail = safe[-max_len:] if max_len > 1 else ""
        hold = 0
        for s in stop:
            if len(s) <= 1:
                continue
            max_k = min(len(tail), len(s) - 1)
            for k in range(max_k, hold, -1):
                if tail.endswith(s[:k]):
                    hold = k
                    break
        if hold:
            safe = safe[:-hold]
    return safe


def constrain(logits: torch.Tensor, matcher) -> torch.Tensor:
    import xgrammar as xgr

    mask = xgr.allocate_token_bitmask(1, logits.shape[-1])
    matcher.fill_next_token_bitmask(mask)
    logits = logits.to(torch.float32).unsqueeze(0)
    xgr.apply_token_bitmask_inplace(logits, mask)
    return logits[0]


@torch.inference_mode()
def generate(model, input_ids, attention_mask, reqs: list[Request], eos: set[int], detok, grammars=None, log=None, on_delta=None) -> list[tuple[str, str]]:
    gens = [torch.Generator().manual_seed(r.seed % 2**63) for r in reqs]
    if grammars is None:
        matchers = [None] * len(reqs)
    else:
        import xgrammar as xgr

        matchers = [None if g is None else xgr.GrammarMatcher(g, override_stop_tokens=sorted(eos)) for g in grammars]
    tokens: list[list[int]] = [[] for _ in reqs]
    emitted: list[int] = [0] * len(reqs)
    done: list[tuple[str, str] | None] = [None] * len(reqs)
    filler = min(eos, default=0)
    ids, mask, cache = input_ids, attention_mask, None
    pos = (mask.cumsum(-1) - 1).clamp(min=0)

    def emit_up_to(i: int, text: str) -> None:
        if on_delta is None:
            return
        if len(text) > emitted[i]:
            delta = text[emitted[i] :]
            emitted[i] = len(text)
            if delta:
                on_delta(i, delta)

    while True:
        if log is not None:
            log.set_phase("prefill" if cache is None else "decode")
        out = model(
            input_ids=ids, attention_mask=mask, position_ids=pos, cache=cache, use_cache=True, logits_to_keep=1
        )
        cache = out.cache
        last = out.logits[:, -1].cpu()
        step = [filler] * len(reqs)
        for i, req in enumerate(reqs):
            if done[i] is not None:
                continue
            logits = last[i]
            if matchers[i] is not None:
                logits = constrain(logits, matchers[i])
            t = pick(logits, req, gens[i])
            if matchers[i] is not None and not matchers[i].accept_token(t):
                raise RuntimeError(f"grammar rejected token {t}")
            if t in eos:
                final_text = detok(tokens[i])
                emit_up_to(i, final_text)
                done[i] = (final_text, "stop")
                continue
            tokens[i].append(t)
            step[i] = t
            cur_text = detok(tokens[i]) if (req.stop or on_delta is not None or len(tokens[i]) >= req.max_out) else ""
            cut = cut_at_stop(cur_text, req.stop) if req.stop else None
            if cut is not None:
                emit_up_to(i, cut)
                done[i] = (cut, "stop")
            elif len(tokens[i]) >= req.max_out:
                emit_up_to(i, cur_text)
                done[i] = (cur_text, "length")
            elif on_delta is not None:
                emit_up_to(i, safe_stream_prefix(cur_text, req.stop))
        if all(d is not None for d in done):
            return done
        ids = torch.tensor(step, device=mask.device).unsqueeze(1)
        mask = torch.cat([mask, mask.new_ones(len(reqs), 1)], dim=1)
        pos = pos[:, -1:] + 1
