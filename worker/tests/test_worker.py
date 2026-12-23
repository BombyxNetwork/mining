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
