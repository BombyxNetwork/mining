import json
import math
import threading
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from bombyx_worker import BombyxMiner, enable_pouw_mining, patch_vllm_model
from bombyx_worker.linear import GemmLog, ReferenceBackend
from bombyx_worker.server import ByoRuntime, create_server


class QKVParallelLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, *, skip_bias_add: bool = False, return_bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features, dtype=torch.bfloat16) * 0.02)
        self.bias = nn.Parameter(torch.randn(out_features, dtype=torch.bfloat16) * 0.01)
        self.skip_bias_add = skip_bias_add
        self.return_bias = return_bias
        self.tp_size = 1

    def forward(self, x: torch.Tensor):
        out = x @ self.weight.t()
        if self.skip_bias_add:
            return out, self.bias
        out = out + self.bias
        return (out, None) if self.return_bias else out


class RowParallelLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features, dtype=torch.bfloat16) * 0.02)
        self.bias = None
        self.skip_bias_add = False
        self.return_bias = False
        self.tp_size = 1

    def forward(self, x: torch.Tensor):
        return x @ self.weight.t()


class MockVllmBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv_proj = QKVParallelLinear(1024, 128, skip_bias_add=False, return_bias=True)
        self.o_proj = RowParallelLinear(1024, 128)
        self.down_proj = RowParallelLinear(1024, 128)


class _BatchDict(dict):
    def to(self, _device):
        return self


class MockChatTok:
    eos_token_id = 2
    pad_token_id = 0
    padding_side = "left"

    def apply_chat_template(self, messages, add_generation_prompt=True, enable_thinking=False, return_dict=False):
        return [1, 3, 4]

    def pad(self, d, padding=True, return_tensors="pt"):
        ids = d["input_ids"]
        m = max(len(x) for x in ids)
        out = [[0] * (m - len(x)) + list(x) for x in ids]
        mask = [[0] * (m - len(x)) + [1] * len(x) for x in ids]
        return _BatchDict({"input_ids": torch.tensor(out, dtype=torch.long), "attention_mask": torch.tensor(mask, dtype=torch.long)})

    def encode(self, a: str, b: str | None = None, add_special_tokens=False):
        text = a if b is None else f"{a} {b}"
        return [3 + (ord(c) % 16) for c in text] or [1]

    def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        table = {5: "Hi", 6: "!"}
        return "".join(table.get(i, "") for i in ids)


class MockChatModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(max_position_embeddings=128, vocab_size=32, num_hidden_layers=1, model_type="qwen3_5_text")
        self.generation_config = SimpleNamespace(eos_token_id=2)
        self.device = torch.device("cpu")
        self.step = 0
        self.proj = nn.Linear(1024, 128, bias=False)

    def forward(self, input_ids, attention_mask, position_ids, cache, use_cache=True, logits_to_keep=1):
        b = input_ids.shape[0]
        seq = [5, 6, 2]
        nxt = seq[min(self.step, len(seq) - 1)]
        self.step = 0 if nxt == 2 else self.step + 1
        logits = torch.full((b, 1, 32), -10.0)
        logits[:, 0, nxt] = 10.0
        return SimpleNamespace(logits=logits, cache="cached")


class MockEmbedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(max_position_embeddings=128, num_hidden_layers=1, model_type="qwen3_5_text")
        self.device = torch.device("cpu")
        self.embed = nn.Embedding(32, 8)
        nn.init.normal_(self.embed.weight, std=0.5)

    def forward(self, input_ids, attention_mask=None, output_hidden_states=True, use_cache=False):
        h = self.embed(input_ids).to(torch.float32)
        return SimpleNamespace(last_hidden_state=h)


class MockRerankModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(max_position_embeddings=128, num_hidden_layers=1, model_type="qwen3_5_text")
        self.device = torch.device("cpu")

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        scores = input_ids.to(torch.float32).sum(dim=1, keepdim=True) / 20.0
        return SimpleNamespace(logits=scores)


def _req(url: str, method: str = "GET", body: dict | None = None, token: str | None = None):
    headers = {}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read()


def test_byo_miner_lifecycle_and_plain_shares_guard():
    with pytest.raises(ValueError, match="pool mode"):
        BombyxMiner(backend="mining", rpc="127.0.0.1:1", payee="00" * 32, plain_shares=True)
    with pytest.raises(ValueError, match="rpc/payee"):
        BombyxMiner(backend="mining")

    torch.manual_seed(0)
    block = MockVllmBlock()
    with enable_pouw_mining(block, backend="reference", vllm=True, layout="all") as miner:
        assert len(miner.patched_layers) == 3
        x_prefill = torch.randn(80, 1024, dtype=torch.bfloat16)
        with miner.phase("prefill"):
            out, out_bias = block.qkv_proj(x_prefill)
            assert out.shape == (80, 128) and out_bias is None
            assert block.o_proj(x_prefill).shape == (80, 128)
        x_decode = torch.randn(4, 1024, dtype=torch.bfloat16)
        with miner.phase("decode"):
            _ = block.o_proj(x_decode)
        st = miner.stats()
        assert st["plain_shares"] is False
        assert st["patched_layers"] == 3
        assert st["int7_gemms"] == 3
        assert st["minable_gemms"] == 2
        assert st["prefill_minable_ratio"] == 1.0
        assert st["decode_minable_ratio"] == 0.0
        assert miner.drain() is True


def test_patch_vllm_model_mixed_skips_down_proj_and_preserves_bias():
    torch.manual_seed(1)
    block = MockVllmBlock()
    block.qkv_proj.skip_bias_add = True
    log = GemmLog()
    patched = patch_vllm_model(block, ReferenceBackend(), layout="mixed", log=log)
    assert "qkv_proj" in patched and "o_proj" in patched
    assert "down_proj" not in patched
    x = torch.randn(8, 1024, dtype=torch.bfloat16)
    out, bias = block.qkv_proj(x)
    assert out.shape == (8, 128) and bias is not None and bias.shape == (128,)
    assert len(log.shapes) == 1


def test_byo_server_chat_json_sse_auth_and_stats():
    miner = BombyxMiner(backend="reference")
    runtime = ByoRuntime(
        tok=MockChatTok(),
        model=MockChatModel(),
        miner=miner,
        model_name="byo-chat",
        kind="chat",
        api_key="secret-token",
        max_body_bytes=4096,
    )
    srv = create_server("127.0.0.1", 0, runtime)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        st, _, raw = _req(f"{base}/health")
        assert st == 200 and json.loads(raw)["model"] == "byo-chat"

        st, _, _ = _req(f"{base}/v1/models")
        assert st == 401
        st, _, raw = _req(f"{base}/v1/models", token="secret-token")
        assert st == 200 and json.loads(raw)["data"][0]["id"] == "byo-chat"

        st, _, raw = _req(
            f"{base}/v1/chat/completions",
            method="POST",
            token="secret-token",
            body={"model": "byo-chat", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8},
        )
        assert st == 200
        j = json.loads(raw)
        assert j["choices"][0]["message"]["content"] == "Hi!"
        assert j["choices"][0]["finish_reason"] == "stop"

        st, ctype, raw = _req(
            f"{base}/v1/chat/completions",
            method="POST",
            token="secret-token",
            body={"model": "byo-chat", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "stream": True},
        )
        assert st == 200 and "text/event-stream" in ctype
        text = raw.decode("utf-8")
        assert "data: [DONE]" in text
        deltas = []
        for frame in text.split("\n\n"):
            if frame.startswith("data: ") and frame != "data: [DONE]":
                ev = json.loads(frame[6:])
                d = ev["choices"][0]["delta"].get("content")
                if d:
                    deltas.append(d)
        assert "".join(deltas) == "Hi!"

        st, _, raw = _req(f"{base}/v1/mining/stats", token="secret-token")
        assert st == 200 and json.loads(raw)["backend"] == "reference"

        st, _, _ = _req(
            f"{base}/v1/chat/completions",
            method="POST",
            token="secret-token",
            body={"model": "byo-chat", "messages": [{"role": "user", "content": "x" * 5000}]},
        )
        assert st == 413
    finally:
        srv.shutdown()
        srv.server_close()


def test_byo_server_embeddings_and_rerank():
    miner = BombyxMiner(backend="reference")
    emb_rt = ByoRuntime(
        tok=MockChatTok(),
        model=MockEmbedModel(),
        miner=miner,
        model_name="byo-embed",
        kind="embedding",
        dimensions=4,
    )
    srv = create_server("127.0.0.1", 0, emb_rt)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        st, _, raw = _req(f"{base}/v1/embeddings", method="POST", body={"model": "byo-embed", "input": ["alpha", "beta"]})
        assert st == 200
        body = json.loads(raw)
        assert len(body["data"]) == 2
        vec = body["data"][0]["embedding"]
        assert len(vec) == 4
        assert abs(math.sqrt(sum(v * v for v in vec)) - 1.0) < 1e-4
    finally:
        srv.shutdown()
        srv.server_close()

    rr_rt = ByoRuntime(
        tok=MockChatTok(),
        model=MockRerankModel(),
        miner=miner,
        model_name="byo-rerank",
        kind="rerank",
        scoring="sigmoid",
    )
    srv2 = create_server("127.0.0.1", 0, rr_rt)
    t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
    t2.start()
    base2 = f"http://127.0.0.1:{srv2.server_address[1]}"
    try:
        st, _, raw = _req(
            f"{base2}/v1/rerank",
            method="POST",
            body={"model": "byo-rerank", "query": "bombyx", "documents": ["a", "zzzzzz", "mm"], "top_n": 2, "return_documents": True},
        )
        assert st == 200
        body = json.loads(raw)
        assert len(body["results"]) == 2
        assert body["results"][0]["relevance_score"] >= body["results"][1]["relevance_score"]
        docs = ["a", "zzzzzz", "mm"]
        assert body["results"][0]["document"] == {"text": docs[body["results"][0]["index"]]}
    finally:
        srv2.shutdown()
        srv2.server_close()


def test_dynamic_decode_batching_reaches_minable_threshold_and_streams():
    from concurrent.futures import ThreadPoolExecutor

    miner = BombyxMiner(backend="reference")
    rt = ByoRuntime(
        tok=MockChatTok(),
        model=MockChatModel(),
        miner=miner,
        model_name="byo-chat",
        kind="chat",
        batch_window_ms=40,
        max_batch_size=128,
    )
    # Launch 76 concurrent requests (>= 74 minable decode threshold) including streaming callbacks.
    n_req = 76
    deltas: list[list[str]] = [[] for _ in range(n_req)]

    def call_one(i: int):
        cb = (lambda d: deltas[i].append(d)) if i % 2 == 0 else None
        return rt.chat_completion(
            {"model": "byo-chat", "messages": [{"role": "user", "content": f"hi {i}"}], "max_tokens": 8},
            on_delta=cb,
        )

    with ThreadPoolExecutor(max_workers=n_req) as ex:
        results = list(ex.map(call_one, range(n_req)))

    assert len(results) == n_req
    for i, res in enumerate(results):
        assert res["choices"][0]["message"]["content"] == "Hi!"
        if i % 2 == 0:
            assert "".join(deltas[i]) == "Hi!"
    stats = rt.mining_stats()["dynamic_batching"]
    assert stats["requests_batched"] == n_req
    assert stats["max_observed_batch"] >= 74
    assert stats["minable_decode_batches"] >= 1


def test_multi_family_patch_model_llama_gemma_phi4():
    from bombyx_worker.linear import ReferenceBackend, patch_model

    class Phi4Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("C", (), {"model_type": "phi3", "num_hidden_layers": 2})()
            self.model = nn.Module()
            layers = []
            for _ in range(2):
                l = nn.Module()
                l.self_attn = nn.Module()
                l.self_attn.qkv_proj = nn.Linear(64, 192, bias=False)
                l.self_attn.o_proj = nn.Linear(64, 64, bias=False)
                l.mlp = nn.Module()
                l.mlp.gate_up_proj = nn.Linear(64, 128, bias=False)
                l.mlp.down_proj = nn.Linear(64, 64, bias=False)
                layers.append(l)
            self.model.layers = nn.ModuleList(layers)

    class Gemma3Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("C", (), {"text_config": type("TC", (), {"model_type": "gemma3_text", "num_hidden_layers": 1})()})()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            l = nn.Module()
            l.self_attn = nn.Module()
            l.self_attn.q_proj = nn.Linear(64, 64, bias=False)
            l.mlp = nn.Module()
            l.mlp.gate_proj = nn.Linear(64, 128, bias=False)
            l.mlp.down_proj = nn.Linear(128, 64, bias=False)
            self.model.language_model.layers = nn.ModuleList([l])

    phi_patched = patch_model(Phi4Tiny(), ReferenceBackend(), layout="all")
    assert "model.layers.0.self_attn.qkv_proj" in phi_patched
    assert "model.layers.0.mlp.gate_up_proj" in phi_patched
    assert len(phi_patched) == 8

    gemma_patched = patch_model(Gemma3Tiny(), ReferenceBackend(), layout="all")
    assert "model.language_model.layers.0.self_attn.q_proj" in gemma_patched
    assert "model.language_model.layers.0.mlp.down_proj" in gemma_patched
    assert len(gemma_patched) == 3
