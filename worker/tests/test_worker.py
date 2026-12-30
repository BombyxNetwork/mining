import json

import numpy as np
import pytest
import torch
from torch import nn

import bombyx_native
from bombyx_worker.decode import generate, pick
from bombyx_worker import conv
from bombyx_worker.linear import GemmLog, Int7Linear, PlainBackend, ReferenceBackend, default_layout, patch_model, scheme
from bombyx_worker.openai import Request, error_line, ok_line, parse_batch
from bombyx_worker.quant import INT7_MAX, quant_rows


def test_quant_rows_range_rounding_zero_row():
    x = torch.tensor([[0.0, 0.0, 0.0], [63.0, -31.5, 32.5], [126.0, 3.0, -1.0]])
    q, s = quant_rows(x)
    assert q.dtype == torch.int8 and q.is_contiguous()
    assert q[0].tolist() == [0, 0, 0] and s[0].item() == 1.0
    assert q[1].tolist() == [63, -32, 32]
    assert int(q.abs().max()) <= INT7_MAX
    assert q[2].tolist() == [63, 2, 0] and s[2].item() == 2.0


def test_native_constants_and_shapes():
    assert (bombyx_native.INT7_MIN, bombyx_native.INT7_MAX) == (-64, 63)
    assert bombyx_native.minable(128, 2048, 2048)
    assert bombyx_native.minable(74, 74, 6144)
    assert not bombyx_native.minable(73, 2048, 2048)
    assert bombyx_native.minable(128, 2048, 1024)
    assert bombyx_native.minable(128, 2048, 1984)
    assert not bombyx_native.minable(128, 2048, 960)
    assert not bombyx_native.minable(128, 2048, 2050)


def test_plain_shares_choice():
    from bombyx_worker.cli import plain_shares_enabled

    assert plain_shares_enabled(True, None) and plain_shares_enabled(True, "allow")
    assert not plain_shares_enabled(True, "forbid")
    assert not plain_shares_enabled(False, "allow")
    with pytest.raises(SystemExit):
        plain_shares_enabled(True, "Forbid")


def test_output_limit_comes_from_the_model_manifest(tmp_path):
    from bombyx_worker.cli import manifest_max_output

    assert manifest_max_output(str(tmp_path)) == 1024
    (tmp_path / "manifest.json").write_text(json.dumps({"name": "qwen3.5-4b", "max_output_tokens": 512}))
    assert manifest_max_output(str(tmp_path)) == 512
    (tmp_path / "manifest.json").write_text(json.dumps({"max_output_tokens": "512"}))
    with pytest.raises(SystemExit):
        manifest_max_output(str(tmp_path))


def test_plain_shares_needs_pool():
    with pytest.raises(ValueError, match="pool mode"):
        bombyx_native.Miner(rpc="127.0.0.1:1", payee="00" * 32, plain_shares=True)


def test_plain_gemm_rejects_bad_input():
    a = np.zeros((4, 8), dtype=np.int8)
    w = bombyx_native.Weights(a, 4, 8)
    assert (w.n, w.k) == (4, 8)
    with pytest.raises(ValueError):
        bombyx_native.Weights(a, 4, 9)
    with pytest.raises(ValueError):
        bombyx_native.Weights(np.full((4, 8), 64, dtype=np.int8), 4, 8)
    with pytest.raises(ValueError):
        bombyx_native.Weights(np.zeros((4, 8), dtype=np.int32), 4, 8)
    with pytest.raises(ValueError):
        bombyx_native.plain(np.zeros((3, 8), dtype=np.int8), w, 4)
    with pytest.raises(ValueError):
        bombyx_native.plain(np.full((4, 8), -65, dtype=np.int8), w, 4)
    with pytest.raises(TypeError):
        bombyx_native.plain(a, a, 4)


@pytest.mark.parametrize("m,k,n", [(130, 2048, 256), (16, 2048, 96), (128, 6144, 80)])
def test_int7_linear_native_equals_reference(m, k, n):
    torch.manual_seed(m + k + n)
    lin = nn.Linear(k, n, bias=True).to(torch.bfloat16)
    x = torch.randn(2, m // 2 if m % 2 == 0 else m, k, dtype=torch.bfloat16)
    ref = Int7Linear(lin, ReferenceBackend())(x)
    nat = Int7Linear(lin, PlainBackend())(x)
    assert ref.dtype == torch.bfloat16 and ref.shape == (*x.shape[:-1], n)
    assert torch.equal(ref, nat)


def test_mixed_layout():
    L = 28
    assert scheme("model.layers.0.self_attn.o_proj", L, "mixed")
    assert scheme("model.layers.0.mlp.gate_proj", L, "mixed")
    assert not scheme("model.layers.0.self_attn.q_proj", L, "mixed")
    assert scheme("model.layers.14.self_attn.q_proj", L, "mixed")
    assert not scheme("model.layers.27.mlp.down_proj", L, "mixed")
    assert scheme("model.layers.27.mlp.down_proj", L, "all")
    assert not scheme("lm_head", L, "all")


def test_qwen35_layers_and_default_layout():
    for proj in ("in_proj_qkv", "in_proj_z", "out_proj"):
        assert scheme(f"model.layers.0.linear_attn.{proj}", 24, "all")
    for proj in ("in_proj_a", "in_proj_b", "conv1d"):
        assert not scheme(f"model.layers.0.linear_attn.{proj}", 24, "all")
    assert default_layout("qwen3_5_text") == "all" and default_layout("qwen3") == "mixed"


def test_xlm_roberta_encoder_layers_and_default_layout():
    for prefix in ("", "roberta.", "bert.", "model."):
        for proj in (
            "attention.self.query",
            "attention.self.key",
            "attention.self.value",
            "attention.output.dense",
            "intermediate.dense",
            "output.dense",
        ):
            assert scheme(f"{prefix}encoder.layer.0.{proj}", 24, "all")
            assert scheme(f"{prefix}encoder.layer.23.{proj}", 24, "mixed")
    assert not scheme("pooler.dense", 24, "all")
    assert not scheme("classifier.out_proj", 24, "all")
    assert default_layout("xlm-roberta") == "all"
    assert default_layout("bert") == "all"


def tiny_qwen35(dtype=torch.bfloat16):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(
        vocab_size=512,
        hidden_size=2048,
        intermediate_size=2048,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )
    return Qwen3_5ForCausalLM(cfg).to(dtype).eval()


@pytest.fixture
def fast_conv(monkeypatch):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    for name in ("causal_conv1d_update", "causal_conv1d_fn"):
        monkeypatch.setattr(m, name, getattr(m, name))
    return m


def test_conv_install_keeps_qwen35_outputs(fast_conv):
    model, (ids, mask) = tiny_qwen35(torch.float32), tiny_batch()
    reqs = [Request(str(i), "m", [], 4) for i in range(3)]
    with torch.inference_mode():
        before = model(ids, attention_mask=mask).logits
    plain = generate(model, ids, mask, reqs, set(), words)
    assert conv.install(model.config.model_type) and not conv.install("qwen3")
    assert fast_conv.causal_conv1d_update is conv.conv1d_update
    with torch.inference_mode():
        after = model(ids, attention_mask=mask).logits
    torch.testing.assert_close(after, before, rtol=1e-4, atol=1e-4)
    assert generate(model, ids, mask, reqs, set(), words) == plain


def test_qwen35_left_padding_matches_single_lines(fast_conv):
    conv.install("qwen3_5_text")
    model, (ids, mask) = tiny_qwen35(torch.float32), tiny_batch()
    reqs = [Request(str(i), "m", [], 6) for i in range(3)]
    batch = generate(model, ids, mask, reqs, set(), words)
    for i, r in enumerate(reqs):
        keep = mask[i].bool()
        one = generate(model, ids[i : i + 1, keep], mask[i : i + 1, keep], [r], set(), words)
        assert one[0] == batch[i]


def test_tiny_qwen35_native_logits_equal_reference(fast_conv):
    conv.install("qwen3_5_text")
    ids = torch.randint(0, 512, (1, 128), generator=torch.Generator().manual_seed(1))
    logits = []
    for backend in (ReferenceBackend(), PlainBackend()):
        model = tiny_qwen35()
        log = GemmLog()
        assert len(patch_model(model, backend, "auto", log)) == 25
        with torch.inference_mode():
            logits.append(model(ids).logits)
        assert len(log.shapes) == 25
        assert all(bombyx_native.minable(m, n, k) for _, m, n, k in log.shapes)
    assert torch.equal(logits[0], logits[1])


def tiny_qwen3():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=512,
        hidden_size=2048,
        intermediate_size=6144,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )
    return Qwen3ForCausalLM(cfg).to(torch.bfloat16).eval()


@pytest.mark.parametrize("layout,expect_layers", [("mixed", 9), ("all", 14)])
def test_tiny_qwen3_native_logits_equal_reference(layout, expect_layers):
    ids = torch.randint(0, 512, (1, 128), generator=torch.Generator().manual_seed(1))
    logits = []
    for backend in (ReferenceBackend(), PlainBackend()):
        model = tiny_qwen3()
        log = GemmLog()
        assert len(patch_model(model, backend, layout, log)) == expect_layers
        with torch.inference_mode():
            logits.append(model(ids).logits)
        assert len(log.shapes) == expect_layers
        assert all(bombyx_native.minable(m, n, k) for _, m, n, k in log.shapes)
    assert torch.equal(logits[0], logits[1])


def line(custom_id="r1", **body):
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], **body}
    return json.dumps({"custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions", "body": body}).encode()


def test_parse_batch_defaults_and_limits():
    a, b = parse_batch(line() + b"\n" + line("r2", max_tokens=5, temperature=0.7, top_p=0.9, seed=-3, stop="x") + b"\n", 64)
    assert (a.max_out, a.temperature, a.top_p, a.seed, a.stop) == (64, 0.0, 1.0, 0, ())
    assert (b.max_out, b.temperature, b.top_p, b.seed, b.stop) == (5, 0.7, 0.9, -3, ("x",))


def test_response_format_is_parsed_to_a_schema():
    obj = {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object"}, "strict": True}}
    a, b, c = parse_batch(b"\n".join([line(), line("r2", response_format={"type": "json_object"}), line("r3", response_format=obj)]), 64)
    assert (a.schema, b.schema, c.schema) == (None, '{"type":"object"}', '{"type":"object"}')
    assert parse_batch(line(response_format={"type": "text"}), 64)[0].schema is None


@pytest.mark.parametrize(
    "fmt,why",
    [
        ("json", "type"),
        ({"type": "xml"}, "type"),
        ({"type": "json_object", "x": 1}, "only the key"),
        ({"type": "json_schema"}, "keys"),
        ({"type": "json_schema", "json_schema": {"name": "a b", "schema": {}}}, "name"),
        ({"type": "json_schema", "json_schema": {"name": "a", "schema": []}}, "schema must"),
        ({"type": "json_schema", "json_schema": {"name": "a", "schema": {}, "strict": 1}}, "strict"),
        ({"type": "json_schema", "json_schema": {"name": "a", "schema": {"d": "x" * 8185}}}, "8192"),
    ],
)
def test_response_format_rejects(fmt, why):
    with pytest.raises(ValueError, match=why):
        parse_batch(line(response_format=fmt), 64)


def test_grammar_forces_schema_and_stops():
    import xgrammar as xgr

    vocab = [chr(c) for c in range(32, 127)] + [f"<{i}>" for i in range(95, 511)] + ["<eos>"]
    info = xgr.TokenizerInfo(vocab, xgr.VocabType.RAW, vocab_size=512, stop_token_ids=[511])
    schema = '{"additionalProperties":false,"properties":{"a":{"enum":[12,345]}},"required":["a"],"type":"object"}'
    grammar = xgr.GrammarCompiler(info).compile_json_schema(schema, any_whitespace=False)
    model, (ids, mask) = tiny_qwen3(), tiny_batch()
    reqs = [Request(str(i), "m", [], 32) for i in range(3)]
    detok = lambda t: "".join(vocab[i] for i in t)
    free = generate(model, ids, mask, reqs, {511}, detok)
    got = generate(model, ids, mask, reqs, {511}, detok, [grammar, None, grammar])
    assert got[1] == free[1]
    for text, reason in (got[0], got[2]):
        assert reason == "stop" and json.loads(text)["a"] in (12, 345), text


@pytest.mark.parametrize(
    "data,why",
    [
        (b"\n", "empty"),
        (b'{"id":1,"text":"hi"}\n', "line 1: a request line"),
        (line() + b"\n" + line(), "unique"),
        (line(max_tokens=65), "output limit"),
        (line(max_tokens=0), "output limit"),
        (line(max_tokens=True), "output limit"),
        (line(max_tokens=1, max_completion_tokens=1), "not both"),
        (line(messages=[]), "non-empty"),
        (line(messages=[{"role": "tool", "content": "x"}]), "role"),
        (line(temperature=2.5), "temperature"),
        (line(top_p=0), "top_p"),
    ],
)
def test_parse_batch_rejects(data, why):
    with pytest.raises(ValueError, match=why):
        parse_batch(data, 64)


def test_result_lines_follow_the_metering_rule():
    (req,) = parse_batch(line(max_tokens=2, messages=[{"role": "system", "content": "a b"}, {"role": "user", "content": "c"}]), 64)
    row = json.loads(ok_line(req, "x y z", "length", lambda s: len(s.split())))
    assert set(row) == {"id", "custom_id", "response", "error"} and row["error"] is None and row["custom_id"] == "r1"
    assert row["response"]["body"]["choices"][0]["message"]["content"] == "x y z"
    assert row["response"]["body"]["usage"] == {"prompt_tokens": 16, "completion_tokens": 2, "total_tokens": 18}
    bad = json.loads(error_line(req, "c", "m"))
    assert bad["response"] is None and bad["error"] == {"code": "c", "message": "m"}


def tiny_batch():
    ids = torch.randint(1, 512, (3, 12), generator=torch.Generator().manual_seed(2))
    mask = torch.ones_like(ids)
    ids[0, :5], mask[0, :5] = 0, 0
    return ids, mask


def words(ids):
    return "".join(f"<{t}>" for t in ids)


def test_greedy_decode_equals_transformers_and_honours_each_limit():
    model, (ids, mask) = tiny_qwen3(), tiny_batch()
    reqs = [Request(str(i), "m", [], n) for i, n in enumerate((3, 6, 1))]
    got = generate(model, ids, mask, reqs, set(), words)
    want = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=6, do_sample=False, eos_token_id=None, pad_token_id=0)
    for row, r, (text, reason) in zip(want[:, 12:].tolist(), reqs, got):
        assert (text, reason) == (words(row[: r.max_out]), "length")


def test_streaming_on_delta_matches_final_and_holds_stop_and_utf8():
    from bombyx_worker.decode import safe_stream_prefix

    assert safe_stream_prefix("hello\ufffd", ()) == "hello"
    assert safe_stream_prefix("hello EN", ("END",)) == "hello "
    assert safe_stream_prefix("hello E", ("END",)) == "hello "
    assert safe_stream_prefix("hello X", ("END",)) == "hello X"

    model, (ids, mask) = tiny_qwen3(), tiny_batch()
    reqs = [Request(str(i), "m", [], n) for i, n in enumerate((3, 6, 1))]
    chunks: list[list[str]] = [[] for _ in reqs]
    got = generate(model, ids, mask, reqs, set(), words, on_delta=lambda i, d: chunks[i].append(d))
    for i, (text, _reason) in enumerate(got):
        assert "".join(chunks[i]) == text
        assert len(chunks[i]) >= 1


def test_eos_and_stop_strings_end_one_line_only():
    model, (ids, mask) = tiny_qwen3(), tiny_batch()
    reqs = [Request(str(i), "m", [], 4) for i in range(3)]
    plain = [text for text, _ in generate(model, ids, mask, reqs, set(), words)]
    second = "<" + plain[1].split("<")[2]
    reqs[1] = Request("1", "m", [], 4, stop=(second,))
    got = generate(model, ids, mask, reqs, set(), words)
    assert got[1] == (plain[1][: plain[1].index(second)], "stop")
    assert got[0] == (plain[0], "length") and got[2] == (plain[2], "length")
    first = int(plain[2][1:].split(">")[0])
    assert generate(model, ids, mask, reqs, {first}, words)[2] == ("", "stop")


def test_sampling_is_reproducible_per_seed():
    logits = torch.zeros(512)
    draw = lambda seed: [pick(logits, Request("", "", [], 1, 1.0), g) for g in [torch.Generator().manual_seed(seed)] for _ in range(8)]
    assert draw(1) == draw(1) and draw(1) != draw(2)
    logits[7] = 20.0
    assert pick(logits, Request("", "", [], 1, 1.0, 0.5), torch.Generator().manual_seed(3)) == 7


def test_hold_lock_blocks_an_exclusive_lock(tmp_path):
    import fcntl

    from bombyx_worker.cli import hold_lock

    path = tmp_path / "mining.lock"
    a, b = hold_lock(str(path)), hold_lock(str(path))
    with open(path, "a") as probe:
        with pytest.raises(BlockingIOError):
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        a.close()
        b.close()
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.skipif(not (torch.cuda.is_available() and hasattr(bombyx_native, "plain_cuda")), reason="needs CUDA")
def test_cuda_device_gemm_matches_host():
    backend = PlainBackend()
    g = torch.Generator().manual_seed(3)
    for n, k in [(2048, 2048), (6144, 2048), (2048, 6144), (77, 1088)]:
        bt = torch.randint(-64, 64, (n, k), generator=g, dtype=torch.int8).numpy()
        w = backend.prepare(bt)
        for m in [1, 2, 4, 17, 31, 32, 33, 74, 200]:
            a = torch.randint(-64, 64, (m, k), generator=g, dtype=torch.int8)
            dev = backend.gemm_device(a.cuda(), w)
            assert dev is not None and dev.shape == (m, n) and dev.dtype == torch.int32
            assert torch.equal(dev.cpu(), torch.from_numpy(np.array(backend.gemm(a.numpy(), w)))), (m, n, k)


@pytest.mark.skipif(not (torch.cuda.is_available() and hasattr(bombyx_native, "plain_cuda")), reason="needs CUDA")
def test_cuda_int7_linear_matches_cpu_path():
    torch.manual_seed(5)
    lin = nn.Linear(2048, 6144, bias=True).to(torch.bfloat16)
    x = torch.randn(3, 5, 2048, dtype=torch.bfloat16)
    cpu = Int7Linear(lin, PlainBackend())
    gpu = Int7Linear(lin, PlainBackend()).cuda()
    with torch.inference_mode():
        q_cpu, _ = quant_rows(x.reshape(-1, 2048))
        q_gpu, _ = quant_rows(x.cuda().reshape(-1, 2048))
        same = torch.equal(q_cpu, q_gpu.cpu())
        y_cpu, y_gpu = cpu(x), gpu(x.cuda()).cpu()
    assert y_gpu.shape == y_cpu.shape
    if same:
        torch.testing.assert_close(y_gpu, y_cpu, rtol=1e-2, atol=1e-2)


def test_economy_breakeven_and_phase_summary():
    from bombyx_worker.economy import decode_breakeven_price_per_1k, summarize_gemm_economy

    assert decode_breakeven_price_per_1k(1000, 50, 0) == 20_000
    assert decode_breakeven_price_per_1k(1000, 50, 1000) == 0
    assert decode_breakeven_price_per_1k(1000, 50, 500) == 10_000
    assert decode_breakeven_price_per_1k(1, 3, 0) == 334
    with pytest.raises(ValueError):
        decode_breakeven_price_per_1k(-1, 10, 0)
    with pytest.raises(ValueError):
        decode_breakeven_price_per_1k(10, 0, 0)
    with pytest.raises(ValueError):
        decode_breakeven_price_per_1k(10, 10, 1001)

    entries = [
        ("prefill", "l0", 128, 2048, 2048),
        ("decode", "l0", 4, 2048, 2048),
        ("decode", "l1", 74, 2048, 2048),
    ]
    s = summarize_gemm_economy(entries, lambda m, n, k: m >= 74 and n >= 512 and k >= 1024)
    assert s["prefill_gemms"] == 1 and s["minable_prefill_gemms"] == 1
    assert s["decode_gemms"] == 2 and s["minable_decode_gemms"] == 1
    assert s["minable_prefill_macs"] == 128 * 2048 * 2048
    assert s["minable_decode_macs"] == 74 * 2048 * 2048
    assert s["minable_mac_ratio"] == round((128 + 74) / (128 + 4 + 74), 4)


def test_gemm_log_tracks_prefill_and_decode_phases():
    log = GemmLog()
    log.set_phase("prefill")
    log.add("layer0", 80, 2048, 1024)
    log.set_phase("decode")
    log.add("layer0", 74, 2048, 1024)
    assert log.shapes == [("layer0", 80, 2048, 1024), ("layer0", 74, 2048, 1024)]
    assert log.entries == [("prefill", "layer0", 80, 2048, 1024), ("decode", "layer0", 74, 2048, 1024)]


def test_infer_length_sorting_preserves_custom_id_order():
    from bombyx_worker.cli import infer

    class MiniTok:
        eos_token_id = 0
        def apply_chat_template(self, msgs, **kw):
            return list(range(1, 1 + len(msgs[0]["content"].split())))
        def pad(self, d, **kw):
            xs = d["input_ids"]
            w = max(len(x) for x in xs)
            ids = torch.tensor([[0] * (w - len(x)) + x for x in xs], dtype=torch.long)
            mask = torch.tensor([[0] * (w - len(x)) + [1] * len(x) for x in xs], dtype=torch.long)
            class Enc(dict):
                def to(self, _):
                    return self
            return Enc({"input_ids": ids, "attention_mask": mask})
        def encode(self, s, **kw):
            return s.split()
        def decode(self, ids, **kw):
            return " ".join(str(i) for i in ids)

    class MiniModel:
        device = torch.device("cpu")
        class config:
            max_position_embeddings = 64
            vocab_size = 32
        class generation_config:
            eos_token_id = 0
        def __call__(self, input_ids, attention_mask, position_ids, cache, use_cache, logits_to_keep):
            b = input_ids.shape[0]
            logits = torch.full((b, 1, 32), -10.0)
            if cache is None:
                for i in range(b):
                    tok_id = int(attention_mask[i].sum().item())
                    logits[i, 0, tok_id] = 10.0
                return type("O", (), {"logits": logits, "cache": 1})()
            logits[:, 0, 0] = 10.0
            return type("O", (), {"logits": logits, "cache": cache + 1})()

    reqs = [
        Request("r-long", "m", [{"role": "user", "content": "a b c d e"}], 4),
        Request("r-short", "m", [{"role": "user", "content": "x"}], 4),
        Request("r-mid", "m", [{"role": "user", "content": "p q r"}], 4),
    ]
    log = GemmLog()
    out = [json.loads(l) for l in infer(MiniTok(), MiniModel(), reqs, batch_lines=2, log=log, sort_by_length=True)]
    assert [r["custom_id"] for r in out] == ["r-long", "r-short", "r-mid"]
    assert [r["response"]["body"]["choices"][0]["message"]["content"] for r in out] == ["5", "1", "3"]
    assert log.phase == "decode"


def test_retrieval_embeddings_and_rerank_pure_prefill():
    from bombyx_worker.retrieval import (
        EMBEDDING_ENDPOINT,
        RERANK_ENDPOINT,
        detect_endpoint,
        infer_embeddings,
        infer_rerank,
        parse_embedding_batch,
        parse_rerank_batch,
    )

    class Tok:
        eos_token_id = 0
        def encode(self, a, b=None, **kw):
            text = a if b is None else f"{a} {b}"
            return [len(w) for w in text.split()] or [1]
        def pad(self, d, **kw):
            xs = d["input_ids"]
            w = max(len(x) for x in xs)
            ids = torch.tensor([[0] * (w - len(x)) + x for x in xs], dtype=torch.long)
            mask = torch.tensor([[0] * (w - len(x)) + [1] * len(x) for x in xs], dtype=torch.long)
            class Enc(dict):
                def to(self, _):
                    return self
            return Enc({"input_ids": ids, "attention_mask": mask})

    class EmbedModel:
        device = torch.device("cpu")
        class config:
            max_position_embeddings = 64
        def __call__(self, input_ids, attention_mask, output_hidden_states=True, use_cache=False):
            b, t = input_ids.shape
            h = torch.zeros(b, t, 4, dtype=torch.float32)
            for i in range(b):
                h[i, :, 0] = 3.0
                h[i, :, 1] = 4.0
                h[i, :, 2] = float(attention_mask[i].sum().item())
            return type("O", (), {"last_hidden_state": h})()

    emb_raw = (
        json.dumps({"custom_id": "e1", "method": "POST", "url": EMBEDDING_ENDPOINT, "body": {"model": "bmx-embed-1", "input": ["hello world", "hi"]}}) + "\n"
        + json.dumps({"custom_id": "e2", "method": "POST", "url": EMBEDDING_ENDPOINT, "body": {"model": "bmx-embed-1", "input": "single"}}) + "\n"
    ).encode()
    assert detect_endpoint(emb_raw) == EMBEDDING_ENDPOINT
    emb_reqs = parse_embedding_batch(emb_raw)
    log = GemmLog()
    out = [json.loads(l) for l in infer_embeddings(Tok(), EmbedModel(), emb_reqs, batch_lines=2, pooling="mean", dimensions=2, normalize=True, log=log)]
    assert log.phase == "prefill"
    assert [r["custom_id"] for r in out] == ["e1", "e2"]
    v = out[0]["response"]["body"]["data"][0]["embedding"]
    assert len(v) == 2 and abs(v[0] - 0.6) < 1e-5 and abs(v[1] - 0.8) < 1e-5

    out_i8 = [json.loads(l) for l in infer_embeddings(Tok(), EmbedModel(), emb_reqs, batch_lines=2, pooling="last", dimensions=2, normalize=True, encoding_format="int8")]
    vi8 = out_i8[0]["response"]["body"]["data"][0]["embedding"]
    assert all(type(x) is int and -127 <= x <= 127 for x in vi8)

    class RerankModel:
        device = torch.device("cpu")
        class config:
            max_position_embeddings = 64
        def __call__(self, input_ids, attention_mask, use_cache=False):
            scores = attention_mask.sum(dim=1, keepdim=True).to(torch.float32) * 0.5
            return type("O", (), {"logits": scores})()

    rr_raw = (
        json.dumps({"custom_id": "r1", "method": "POST", "url": RERANK_ENDPOINT, "body": {"model": "bmx-rerank-1", "query": "q", "documents": ["a", "a b c", "a b"], "top_n": 2}}) + "\n"
    ).encode()
    assert detect_endpoint(rr_raw) == RERANK_ENDPOINT
    rr_reqs = parse_rerank_batch(rr_raw)
    rr_out = [json.loads(l) for l in infer_rerank(Tok(), RerankModel(), rr_reqs, batch_lines=2, scoring="sigmoid", log=log)]
    res = rr_out[0]["response"]["body"]["results"]
    assert [x["index"] for x in res] == [1, 2]
    assert 0.0 <= res[1]["relevance_score"] <= res[0]["relevance_score"] <= 1.0


def test_retrieval_cls_special_tokens_and_xlmr_context_limit():
    from bombyx_worker.retrieval import (
        EMBEDDING_ENDPOINT,
        RERANK_ENDPOINT,
        _max_context_length,
        infer_embeddings,
        infer_rerank,
        parse_embedding_batch,
        parse_rerank_batch,
    )

    CLS_ID, EOS_ID, PAD_ID = 100, 102, 1

    class XlmrTok:
        eos_token_id = EOS_ID
        def encode(self, a, b=None, add_special_tokens=True):
            body = [len(w) + 10 for w in a.split()]
            if b is not None:
                body = body + [EOS_ID] + [len(w) + 20 for w in b.split()]
            return ([CLS_ID] + body + [EOS_ID]) if add_special_tokens else body
        def pad(self, d, **kw):
            xs = d["input_ids"]
            w = max(len(x) for x in xs)
            ids = torch.tensor([x + [PAD_ID] * (w - len(x)) for x in xs], dtype=torch.long)
            mask = torch.tensor([[1] * len(x) + [0] * (w - len(x)) for x in xs], dtype=torch.long)
            class Enc(dict):
                def to(self, _):
                    return self
            return Enc({"input_ids": ids, "attention_mask": mask})

    class XlmrEmbedModel:
        device = torch.device("cpu")
        class config:
            model_type = "xlm-roberta"
            max_position_embeddings = 8194
            pad_token_id = 1
        def __call__(self, input_ids, attention_mask, output_hidden_states=True, use_cache=False):
            b, t = input_ids.shape
            h = torch.zeros(b, t, 2, dtype=torch.float32)
            for i in range(b):
                for j in range(t):
                    if int(input_ids[i, j].item()) == CLS_ID:
                        h[i, j, 0] = 1.0
                    else:
                        h[i, j, 1] = 1.0
            return type("O", (), {"last_hidden_state": h})()

    assert _max_context_length(XlmrEmbedModel()) == 8192

    emb_raw = (json.dumps({"custom_id": "c1", "method": "POST", "url": EMBEDDING_ENDPOINT, "body": {"model": "bge-m3", "input": "hello world"}}) + "\n").encode()
    emb_out = [json.loads(l) for l in infer_embeddings(XlmrTok(), XlmrEmbedModel(), parse_embedding_batch(emb_raw), batch_lines=4, pooling="cls", dimensions=2, normalize=True)]
    body = emb_out[0]["response"]["body"]
    assert body["data"][0]["embedding"] == [1.0, 0.0]
    assert body["usage"]["prompt_tokens"] == 2

    class XlmrRerankModel:
        device = torch.device("cpu")
        class config:
            model_type = "xlm-roberta"
            max_position_embeddings = 8194
            pad_token_id = 1
        def __call__(self, input_ids, attention_mask, use_cache=False):
            cls_ok = (input_ids[:, 0] == CLS_ID).to(torch.float32)
            scores = (cls_ok * 2.0 + attention_mask.sum(dim=1).to(torch.float32) * 0.1).unsqueeze(-1)
            return type("O", (), {"logits": scores})()

    rr_raw = (json.dumps({"custom_id": "r1", "method": "POST", "url": RERANK_ENDPOINT, "body": {"model": "bge-reranker-v2-m3", "query": "q", "documents": ["short", "much longer doc here"]}}) + "\n").encode()
    rr_out = [json.loads(l) for l in infer_rerank(XlmrTok(), XlmrRerankModel(), parse_rerank_batch(rr_raw), batch_lines=4, scoring="sigmoid")]
    res = rr_out[0]["response"]["body"]["results"]
    assert [x["index"] for x in res] == [1, 0]
    assert res[1]["relevance_score"] > 0.85
