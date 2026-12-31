from dataclasses import dataclass
import json
import math

import torch


EMBEDDING_ENDPOINT = "/v1/embeddings"
RERANK_ENDPOINT = "/v1/rerank"
MAX_EMBED_INPUTS = 128
MAX_RERANK_DOCS = 256


@dataclass(frozen=True)
class EmbeddingRequest:
    custom_id: str
    model: str
    inputs: tuple[str, ...]
    encoding_format: str | None = None


@dataclass(frozen=True)
class RerankRequest:
    custom_id: str
    model: str
    query: str
    documents: tuple[str, ...]
    top_n: int


def detect_endpoint(data: bytes) -> str:
    for line in data.split(b"\n"):
        if line.strip():
            row = json.loads(line)
            if isinstance(row, dict) and isinstance(row.get("url"), str):
                return row["url"]
            break
    return "/v1/chat/completions"


def parse_embedding_batch(data: bytes) -> list[EmbeddingRequest]:
    rows: list[EmbeddingRequest] = []
    for i, line in enumerate(data.split(b"\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) != {"custom_id", "method", "url", "body"}:
                raise ValueError("a request line has exactly the keys custom_id, method, url, body")
            if row["method"] != "POST" or row["url"] != EMBEDDING_ENDPOINT:
                raise ValueError(f"only POST {EMBEDDING_ENDPOINT} is supported")
            cid, body = row["custom_id"], row["body"]
            if not isinstance(cid, str) or not isinstance(body, dict) or not isinstance(body.get("model"), str):
                raise ValueError("custom_id and body.model must be strings")
            raw_in = body.get("input")
            if isinstance(raw_in, str):
                texts = (raw_in,)
            elif isinstance(raw_in, list) and 1 <= len(raw_in) <= MAX_EMBED_INPUTS and all(isinstance(x, str) for x in raw_in):
                texts = tuple(raw_in)
            else:
                raise ValueError(f"body.input must be a string or an array of 1..={MAX_EMBED_INPUTS} strings")
            ef = body.get("encoding_format")
            if ef is not None and ef not in ("float", "int8"):
                raise ValueError("body.encoding_format must be 'float' or 'int8'")
            rows.append(EmbeddingRequest(cid, body["model"], texts, ef))
        except ValueError as e:
            raise ValueError(f"line {i}: {e}") from None
    if not rows:
        raise ValueError("input is empty")
    if len({r.custom_id for r in rows}) != len(rows):
        raise ValueError("custom_id must be unique within the batch")
    return rows


def parse_rerank_batch(data: bytes) -> list[RerankRequest]:
    rows: list[RerankRequest] = []
    for i, line in enumerate(data.split(b"\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) != {"custom_id", "method", "url", "body"}:
                raise ValueError("a request line has exactly the keys custom_id, method, url, body")
            if row["method"] != "POST" or row["url"] != RERANK_ENDPOINT:
                raise ValueError(f"only POST {RERANK_ENDPOINT} is supported")
            cid, body = row["custom_id"], row["body"]
            if not isinstance(cid, str) or not isinstance(body, dict) or not isinstance(body.get("model"), str):
                raise ValueError("custom_id and body.model must be strings")
            query = body.get("query")
            docs = body.get("documents")
            if not isinstance(query, str):
                raise ValueError("body.query must be a string")
            if not isinstance(docs, list) or not (1 <= len(docs) <= MAX_RERANK_DOCS) or not all(isinstance(d, str) for d in docs):
                raise ValueError(f"body.documents must be an array of 1..={MAX_RERANK_DOCS} strings")
            top_n = body.get("top_n", len(docs))
            if type(top_n) is not int or not 1 <= top_n <= len(docs):
                raise ValueError(f"body.top_n must be in 1..={len(docs)}")
            rows.append(RerankRequest(cid, body["model"], query, tuple(docs), top_n))
        except ValueError as e:
            raise ValueError(f"line {i}: {e}") from None
    if not rows:
        raise ValueError("input is empty")
    if len({r.custom_id for r in rows}) != len(rows):
        raise ValueError("custom_id must be unique within the batch")
    return rows


def _extract_hidden(out) -> torch.Tensor:
    if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        return out.last_hidden_state
    if hasattr(out, "hidden_states") and out.hidden_states:
        return out.hidden_states[-1]
    raise RuntimeError("model output contains neither last_hidden_state nor hidden_states")


def _pool(hidden: torch.Tensor, mask: torch.Tensor, pooling: str) -> torch.Tensor:
    h = hidden.to(torch.float32)
    m = mask.to(torch.float32)
    bsz, seqlen = m.shape
    if pooling == "mean":
        denom = m.sum(dim=1, keepdim=True).clamp_min(1.0)
        return (h * m.unsqueeze(-1)).sum(dim=1) / denom
    idx = torch.arange(seqlen, device=m.device).unsqueeze(0).expand(bsz, seqlen)
    if pooling == "cls":
        first = torch.where(m > 0, idx, torch.full_like(idx, seqlen)).min(dim=1).values.clamp_max(seqlen - 1)
        return h[torch.arange(bsz, device=h.device), first]
    if pooling == "last":
        last = torch.where(m > 0, idx, torch.full_like(idx, -1)).max(dim=1).values.clamp_min(0)
        return h[torch.arange(bsz, device=h.device), last]
    raise ValueError(f"unsupported pooling {pooling!r}")


def _encode_vector(vec: torch.Tensor, dimensions: int | None, normalize: bool, encoding_format: str) -> list[float] | list[int]:
    if dimensions is not None:
        if vec.shape[0] < dimensions:
            raise ValueError(f"hidden size {vec.shape[0]} < manifest dimensions {dimensions}")
        vec = vec[:dimensions]
    if normalize:
        vec = vec / vec.norm(p=2).clamp_min(1e-12)
    if encoding_format == "int8":
        scale = float(vec.abs().max().item())
        if scale <= 0.0:
            return [0] * int(vec.shape[0])
        q = torch.clamp(torch.round(vec * (127.0 / scale)), -127, 127).to(torch.int64)
        return [int(x) for x in q.tolist()]
    return [float(x) for x in vec.tolist()]


def _batch_line(custom_id: str, response, error) -> str:
    row = {"id": f"batch_req_{custom_id}", "custom_id": custom_id, "response": response, "error": error}
    return json.dumps(row, ensure_ascii=False) + "\n"


def _max_context_length(model) -> int:
    cfg = getattr(model, "config", None)
    max_pos = getattr(cfg, "max_position_embeddings", 1 << 20)
    mtype = getattr(cfg, "model_type", "") or ""
    if mtype in ("roberta", "xlm-roberta", "camembert"):
        pad_id = getattr(cfg, "pad_token_id", 1)
        if isinstance(pad_id, int) and pad_id >= 0:
            return max(1, max_pos - pad_id - 1)
    return max_pos


def _encode_text(tok, text: str, *, add_special_tokens: bool = True) -> list[int]:
    ids = tok.encode(text, add_special_tokens=add_special_tokens)
    return ids if ids else [getattr(tok, "eos_token_id", 0) or 0]


def _encode_pair(tok, query: str, doc: str) -> list[int]:
    try:
        ids = tok.encode(query, doc, add_special_tokens=True)
    except TypeError:
        ids = tok.encode(f"{query}\n{doc}", add_special_tokens=False)
    return ids if ids else [getattr(tok, "eos_token_id", 0) or 0]


def infer_embeddings(
    tok,
    model,
    reqs: list[EmbeddingRequest],
    batch_lines: int,
    *,
    pooling: str = "mean",
    dimensions: int | None = None,
    normalize: bool = True,
    encoding_format: str = "float",
    log=None,
    sort_by_length: bool = True,
) -> list[str]:
    if log is not None:
        log.set_phase("prefill")
    context = _max_context_length(model)
    flat: list[tuple[int, int, list[int]]] = []
    req_tokens = [0] * len(reqs)
    req_errors: list[str | None] = [None] * len(reqs)
    for ri, r in enumerate(reqs):
        for ii, text in enumerate(r.inputs):
            meter_ids = tok.encode(text, add_special_tokens=False)
            req_tokens[ri] += max(1, len(meter_ids))
            ids = _encode_text(tok, text, add_special_tokens=True)
            if len(ids) > context:
                req_errors[ri] = f"input[{ii}] length {len(ids)} exceeds context {context}"
                break
            flat.append((ri, ii, ids))
    valid_flat = [x for x in flat if req_errors[x[0]] is None]
    if sort_by_length:
        valid_flat.sort(key=lambda x: (len(x[2]), x[0], x[1]))
    vectors: dict[tuple[int, int], list[float] | list[int]] = {}
    with torch.inference_mode():
        for at in range(0, len(valid_flat), batch_lines):
            group = valid_flat[at : at + batch_lines]
            enc = tok.pad({"input_ids": [g[2] for g in group]}, padding=True, return_tensors="pt").to(model.device)
            try:
                out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True, use_cache=False)
            except TypeError:
                out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            hidden = _extract_hidden(out)
            pooled = _pool(hidden, enc["attention_mask"], pooling).cpu()
            for row_i, (ri, ii, _) in enumerate(group):
                ef = reqs[ri].encoding_format or encoding_format
                vectors[(ri, ii)] = _encode_vector(pooled[row_i], dimensions, normalize, ef)
    lines: list[str] = []
    for ri, r in enumerate(reqs):
        if req_errors[ri] is not None:
            lines.append(_batch_line(r.custom_id, None, {"code": "context_length_exceeded", "message": req_errors[ri]}))
            continue
        data = [{"object": "embedding", "index": ii, "embedding": vectors[(ri, ii)]} for ii in range(len(r.inputs))]
        body = {
            "object": "list",
            "model": r.model,
            "data": data,
            "usage": {"prompt_tokens": req_tokens[ri], "total_tokens": req_tokens[ri]},
        }
        lines.append(_batch_line(r.custom_id, {"status_code": 200, "body": body}, None))
    return lines


def _extract_scores(out, mask: torch.Tensor) -> torch.Tensor:
    logits = out.logits
    if logits.ndim == 1:
        return logits.to(torch.float32)
    if logits.ndim == 2:
        if logits.shape[1] == 1:
            return logits[:, 0].to(torch.float32)
        if logits.shape[1] == 2:
            return (logits[:, 1] - logits[:, 0]).to(torch.float32)
        return logits[:, 0].to(torch.float32)
    if logits.ndim == 3:
        bsz, seqlen = mask.shape
        idx = torch.arange(seqlen, device=mask.device).unsqueeze(0).expand(bsz, seqlen)
        last = torch.where(mask > 0, idx, torch.full_like(idx, -1)).max(dim=1).values.clamp_min(0)
        return logits[torch.arange(bsz, device=logits.device), last, 0].to(torch.float32)
    raise RuntimeError(f"unsupported rerank logits shape {tuple(logits.shape)}")


def infer_rerank(
    tok,
    model,
    reqs: list[RerankRequest],
    batch_lines: int,
    *,
    scoring: str = "sigmoid",
    log=None,
    sort_by_length: bool = True,
) -> list[str]:
    if log is not None:
        log.set_phase("prefill")
    context = _max_context_length(model)
    flat: list[tuple[int, int, list[int]]] = []
    req_tokens = [0] * len(reqs)
    req_errors: list[str | None] = [None] * len(reqs)
    for ri, r in enumerate(reqs):
        q_tok = len(tok.encode(r.query, add_special_tokens=False))
        for di, doc in enumerate(r.documents):
            d_tok = len(tok.encode(doc, add_special_tokens=False))
            req_tokens[ri] += q_tok + d_tok + 5
            ids = _encode_pair(tok, r.query, doc)
            if len(ids) > context:
                req_errors[ri] = f"pair {di} length {len(ids)} exceeds context {context}"
                break
            flat.append((ri, di, ids))
    valid_flat = [x for x in flat if req_errors[x[0]] is None]
    if sort_by_length:
        valid_flat.sort(key=lambda x: (len(x[2]), x[0], x[1]))
    scores: dict[tuple[int, int], float] = {}
    with torch.inference_mode():
        for at in range(0, len(valid_flat), batch_lines):
            group = valid_flat[at : at + batch_lines]
            enc = tok.pad({"input_ids": [g[2] for g in group]}, padding=True, return_tensors="pt").to(model.device)
            try:
                out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            except TypeError:
                out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            raw = _extract_scores(out, enc["attention_mask"])
            if scoring == "sigmoid":
                raw = torch.sigmoid(raw)
            vals = raw.cpu().tolist()
            for row_i, (ri, di, _) in enumerate(group):
                v = float(vals[row_i])
                if not math.isfinite(v):
                    v = 0.0
                scores[(ri, di)] = v
    lines: list[str] = []
    for ri, r in enumerate(reqs):
        if req_errors[ri] is not None:
            lines.append(_batch_line(r.custom_id, None, {"code": "context_length_exceeded", "message": req_errors[ri]}))
            continue
        ranked = sorted([(scores[(ri, di)], di) for di in range(len(r.documents))], key=lambda x: (-x[0], x[1]))[: r.top_n]
        body = {
            "object": "list",
            "model": r.model,
            "results": [{"index": di, "relevance_score": sc} for sc, di in ranked],
            "usage": {"total_tokens": req_tokens[ri]},
        }
        lines.append(_batch_line(r.custom_id, {"status_code": 200, "body": body}, None))
    return lines
