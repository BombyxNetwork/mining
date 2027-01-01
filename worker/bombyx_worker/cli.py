import argparse
import fcntl
import json
import os
import re
import sys
import time

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import torch

from . import conv
from .byo import BombyxMiner
from .decode import generate
from .economy import summarize_gemm_economy
from .linear import LAYOUTS, GemmLog, MiningBackend, PlainBackend, ReferenceBackend, create_native_miner, default_layout, patch_model
from .openai import error_line, ok_line, parse_batch
from .retrieval import (
    EMBEDDING_ENDPOINT,
    RERANK_ENDPOINT,
    detect_endpoint,
    infer_embeddings,
    infer_rerank,
    parse_embedding_batch,
    parse_rerank_batch,
)
from .server import DEFAULT_MAX_BODY_BYTES, ByoRuntime, create_server


def plain_shares_enabled(flag: bool, env: str | None) -> bool:
    if env not in (None, "allow", "forbid"):
        raise SystemExit(f"BOMBYX_PLAIN_SHARES must be 'allow' or 'forbid', got {env!r}")
    return flag and env != "forbid"


def build_backend(args):
    if args.backend == "reference":
        return ReferenceBackend(), None
    if args.backend == "plain":
        return PlainBackend(), None
    import bombyx_native

    plain = plain_shares_enabled(args.plain_shares, os.environ.get("BOMBYX_PLAIN_SHARES"))
    if args.plain_shares and not args.pool:
        raise SystemExit("--plain-shares requires --pool")
    if args.rpc:
        miner = create_native_miner(
            bombyx_native,
            rpc=args.rpc,
            payee=args.payee,
            refresh_ms=args.refresh_ms,
            rpc_cookie=args.rpc_cookie,
            rpc_user=args.rpc_user,
            rpc_password_file=args.rpc_password_file,
            prove_threads=args.prove_threads,
        )
    elif args.pool:
        miner = create_native_miner(
            bombyx_native,
            pool=args.pool,
            pool_id=args.pool_id,
            key=args.key,
            refresh_ms=args.refresh_ms,
            worker=args.worker,
            plain_shares=plain,
            prove_threads=args.prove_threads,
        )
    else:
        raise SystemExit("mining backend needs --rpc/--payee (solo) or --pool/--key (pool)")
    return MiningBackend(miner), miner


def pick_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda: torch sees no CUDA device")
    return torch.device(name)


def load(model_dir: str, backend, layout: str, log: GemmLog, device: torch.device, kind: str = "chat"):
    from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    tok.padding_side = "left" if kind == "chat" else "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    load_kw = dict(dtype=torch.bfloat16, use_safetensors=True, local_files_only=True, trust_remote_code=False)
    if kind == "rerank":
        try:
            model = AutoModelForSequenceClassification.from_pretrained(model_dir, **load_kw)
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(model_dir, **load_kw)
    elif kind == "embedding":
        try:
            model = AutoModel.from_pretrained(model_dir, **load_kw)
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(model_dir, **load_kw)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_dir, **load_kw)
    model.eval()
    conv.install(model.config.model_type)
    if layout == "auto":
        layout = default_layout(model.config.model_type)
    patched = patch_model(model, backend, layout, log)
    model.to(device)
    return tok, model, patched, layout


def compile_grammars(tok, vocab_size: int, eos: set[int], reqs, lines: list) -> list:
    grammars = [None] * len(reqs)
    if not any(r.schema for r in reqs):
        return grammars
    import xgrammar as xgr

    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tok, vocab_size=vocab_size, stop_token_ids=sorted(eos)))
    for i, r in enumerate(reqs):
        if r.schema and lines[i] is None:
            try:
                grammars[i] = compiler.compile_json_schema(r.schema, any_whitespace=False)
            except Exception as e:
                lines[i] = error_line(r, "invalid_response_format", re.sub(r"^\[[^\]]*\]\s*\S+:\d+:\s*", "", str(e))[:200])
    return grammars


def infer(tok, model, reqs, batch_lines: int, log: GemmLog | None = None, sort_by_length: bool = True, stream_writer=None) -> list[str]:
    def count(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    def detok(ids: list[int]) -> str:
        return tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    eos = model.generation_config.eos_token_id
    eos = {tok.eos_token_id} if eos is None else set(eos) if isinstance(eos, list) else {eos}
    context = model.config.max_position_embeddings
    prompts = [tok.apply_chat_template(r.messages, add_generation_prompt=True, enable_thinking=False, return_dict=False) for r in reqs]
    lines: list[str | None] = [None] * len(reqs)
    fits = []
    for i, (r, p) in enumerate(zip(reqs, prompts)):
        if len(p) + r.max_out <= context:
            fits.append(i)
        else:
            lines[i] = error_line(r, "context_length_exceeded", f"{len(p)} prompt tokens + {r.max_out} output tokens > {context}")
    grammars = compile_grammars(tok, model.config.vocab_size, eos, reqs, lines)
    fits = [i for i in fits if lines[i] is None]
    if sort_by_length:
        fits.sort(key=lambda i: (len(prompts[i]), reqs[i].max_out, i))
    for at in range(0, len(fits), batch_lines):
        group = fits[at : at + batch_lines]
        enc = tok.pad({"input_ids": [prompts[i] for i in group]}, padding=True, return_tensors="pt").to(model.device)
        chosen = [grammars[i] for i in group] if any(grammars[i] for i in group) else None
        group_reqs = [reqs[i] for i in group]
        on_delta = None
        if stream_writer is not None:
            def _on_delta(local_idx: int, delta: str, _reqs=group_reqs) -> None:
                stream_writer(_reqs[local_idx].custom_id, delta)
            on_delta = _on_delta
        outs = generate(model, enc["input_ids"], enc["attention_mask"], group_reqs, eos, detok, chosen, log=log, on_delta=on_delta)
        for i, (text, reason) in zip(group, outs):
            lines[i] = ok_line(reqs[i], text, reason, count)
    return lines


def hold_lock(path: str):
    f = open(path, "a")
    fcntl.flock(f, fcntl.LOCK_SH)
    return f


def read_manifest(model_dir: str) -> dict:
    path = os.path.join(model_dir, "manifest.json")
    if not os.path.isfile(path):
        return {}
    with open(path, "rb") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def run(args) -> int:
    raw = sys.stdin.buffer.read()
    manifest = read_manifest(args.model)
    try:
        endpoint = detect_endpoint(raw)
        if endpoint == EMBEDDING_ENDPOINT:
            reqs = parse_embedding_batch(raw)
            kind = "embedding"
        elif endpoint == RERANK_ENDPOINT:
            reqs = parse_rerank_batch(raw)
            kind = "rerank"
        else:
            reqs = parse_batch(raw, args.max_output_tokens)
            kind = "chat"
    except ValueError as e:
        print(f"input: {e}", file=sys.stderr)
        return 2
    held = hold_lock(args.hold_lock) if args.hold_lock else None
    torch.set_num_threads(args.threads)
    log = GemmLog()
    device = pick_device(args.device)
    if args.prove_threads is None:
        args.prove_threads = max(1, min(8, (os.cpu_count() or 1) - 2)) if device.type == "cuda" else 0
    backend, miner = build_backend(args)
    t0 = time.time()
    tok, model, patched, layout = load(args.model, backend, args.layout, log, device, kind=kind)
    t1 = time.time()
    stream_path = args.stream_file or os.environ.get("BOMBYX_STREAM_FILE")
    stream_fp = open(stream_path, "a", encoding="utf-8", buffering=1) if (stream_path and kind == "chat") else None
    try:
        if kind == "embedding":
            lines = infer_embeddings(
                tok,
                model,
                reqs,
                args.batch_lines,
                pooling=str(manifest.get("pooling", "mean")),
                dimensions=manifest.get("dimensions"),
                normalize=bool(manifest.get("normalize", True)),
                encoding_format=str(manifest.get("encoding_format", "float")),
                log=log,
                sort_by_length=not args.no_sort_by_length,
            )
        elif kind == "rerank":
            lines = infer_rerank(
                tok,
                model,
                reqs,
                args.batch_lines,
                scoring=str(manifest.get("scoring", "sigmoid")),
                log=log,
                sort_by_length=not args.no_sort_by_length,
            )
        else:
            def emit_chunk(custom_id: str, delta: str) -> None:
                if stream_fp is not None:
                    stream_fp.write(json.dumps({"custom_id": custom_id, "delta": delta}, ensure_ascii=False) + "\n")
                    stream_fp.flush()

            lines = infer(
                tok,
                model,
                reqs,
                args.batch_lines,
                log=log,
                sort_by_length=not args.no_sort_by_length,
                stream_writer=emit_chunk if stream_fp is not None else None,
            )
    finally:
        if stream_fp is not None:
            stream_fp.close()
    t2 = time.time()
    sys.stdout.buffer.write("".join(lines).encode())
    sys.stdout.buffer.flush()

    import bombyx_native

    gemms = len(log.shapes)
    minable = [s for s in log.shapes if bombyx_native.minable(s[1], s[2], s[3])]
    macs = sum(m * n * k for _, m, n, k in log.shapes)
    mined_macs = sum(m * n * k for _, m, n, k in minable)
    econ = summarize_gemm_economy(log.entries, bombyx_native.minable)
    stats = {
        "device": bombyx_native.device(),
        "torch_device": str(device),
        "layout": layout,
        "int7_layers": len(patched),
        "load_s": round(t1 - t0, 2),
        "generate_s": round(t2 - t1, 2),
        "int7_gemms": gemms,
        "minable_gemms": len(minable),
        "int7_macs": macs,
        "minable_macs": mined_macs,
        **econ,
    }
    if miner is not None:
        idle = miner.wait_idle(args.proof_wait_s)
        stats.update({"proofs_drained": idle, "prove_threads": args.prove_threads, **miner.stats()})
    print("WORKER_STATS " + json.dumps(stats), file=sys.stderr)
    return 0


def manifest_max_output(model_dir: str) -> int:
    m = read_manifest(model_dir)
    if "max_output_tokens" not in m:
        return 1024
    value = m["max_output_tokens"]
    if type(value) is not int:
        raise SystemExit(f"{model_dir}/manifest.json: max_output_tokens must be an integer")
    return value


def serve(args) -> int:
    manifest = read_manifest(args.model)
    kind = args.kind
    if kind == "auto":
        m_kind = manifest.get("kind")
        kind = m_kind if m_kind in ("chat", "embedding", "rerank") else "chat"
    model_name = args.model_name or str(manifest.get("name") or os.path.basename(os.path.abspath(args.model)))
    api_key = args.api_key
    if args.api_key_file:
        with open(args.api_key_file, encoding="utf-8") as f:
            api_key = f.readline().strip()
    if args.host not in ("127.0.0.1", "localhost", "::1") and not api_key:
        raise SystemExit(
            f"refusing to bind non-loopback address {args.host!r} without --api-key-file (or --api-key)"
        )
    torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    if args.prove_threads is None:
        args.prove_threads = max(1, min(8, (os.cpu_count() or 1) - 2)) if device.type == "cuda" else 0
    miner = BombyxMiner(
        backend=args.backend,
        rpc=args.rpc,
        payee=args.payee,
        rpc_cookie=args.rpc_cookie,
        rpc_user=args.rpc_user,
        rpc_password_file=args.rpc_password_file,
        pool=args.pool,
        pool_id=args.pool_id,
        key=args.key,
        worker=args.worker,
        plain_shares=args.plain_shares,
        refresh_ms=args.refresh_ms,
        prove_threads=args.prove_threads,
        proof_wait_s=args.proof_wait_s,
    )
    tok, model, patched, layout = load(args.model, miner.backend, args.layout, miner.log, device, kind=kind)
    miner.patched_layers.extend(patched)
    runtime = ByoRuntime(
        tok=tok,
        model=model,
        miner=miner,
        model_name=model_name,
        kind=kind,
        max_output_tokens=args.max_output_tokens,
        batch_lines=args.batch_lines,
        batch_window_ms=args.batch_window_ms,
        max_batch_size=args.max_batch_size,
        pooling=str(manifest.get("pooling", "mean")),
        dimensions=manifest.get("dimensions"),
        normalize=bool(manifest.get("normalize", True)),
        encoding_format=str(manifest.get("encoding_format", "float")),
        scoring=str(manifest.get("scoring", "sigmoid")),
        api_key=api_key,
        max_body_bytes=args.max_body_bytes,
    )
    httpd = create_server(args.host, args.port, runtime)
    print(
        f"bombyx-worker BYO server listening on http://{args.host}:{args.port} "
        f"(model={model_name}, kind={kind}, layout={layout}, int7_layers={len(patched)}, plain_shares={args.plain_shares})",
        file=sys.stderr,
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        miner.close()
    return 0


def _add_common_args(subparser) -> None:
    subparser.add_argument("--model", required=True, help="Hugging Face model directory (Qwen3.5-2B or Qwen3)")
    subparser.add_argument("--backend", choices=("mining", "plain", "reference"), default="mining")
    subparser.add_argument("--layout", choices=LAYOUTS, default="auto", help="int7 layers: auto is all for Qwen3.5 and mixed for Qwen3")
    subparser.add_argument("--rpc", help="solo: node JSON-RPC host:port (bombyxd run --json-rpc)")
    subparser.add_argument("--rpc-cookie", help="solo: node cookie file (<node data file>.cookie)")
    subparser.add_argument("--rpc-user", help="solo: RPC user (with --rpc-password-file)")
    subparser.add_argument("--rpc-password-file", help="solo: RPC password file (first line)")
    subparser.add_argument("--payee", help="solo: block reward address")
    subparser.add_argument("--pool", help="pool endpoint host:port (encrypted) or plain://host:port")
    subparser.add_argument("--pool-id", help="pool: expected pool address")
    subparser.add_argument("--key", help="pool: login key file")
    subparser.add_argument("--worker", default="", help="pool: worker name (<= 32 chars, A-Z a-z 0-9 . _ -)")
    subparser.add_argument(
        "--plain-shares",
        action="store_true",
        help="pool: submit plaintext witness shares (pool sees the winning tile's 8 activation rows); "
        "skipped for batches whose customer forbids it (BOMBYX_PLAIN_SHARES=forbid)",
    )
    subparser.add_argument("--refresh-ms", type=int, default=500)
    subparser.add_argument(
        "--max-output-tokens", type=int, help="per-request output limit; defaults to max_output_tokens of manifest.json in --model, else 1024"
    )
    subparser.add_argument("--batch-lines", type=int, default=16, help="maximum request lines per forward pass")
    subparser.add_argument("--threads", type=int, default=8)
    subparser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="where torch runs the non-int7 layers; int7 GEMMs use bombyx_native's device")
    subparser.add_argument("--prove-threads", type=int, help="threads for proof generation; 0 uses every core; default: min(8, cores - 2) on CUDA, else 0")
    subparser.add_argument("--proof-wait-s", type=float, default=120.0, help="wait for queued proofs before exiting")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bombyx-worker", description="Bombyx inference worker: run a model on OpenAI Batch lines and mine with its integer matrix multiplications")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="OpenAI Batch request lines on stdin → result lines on stdout, mining while inferring")
    _add_common_args(r)
    r.add_argument(
        "--hold-lock",
        help="hold a shared lock on this file while running, so a random-matrix miner started with --yield-to pauses",
    )
    r.add_argument("--no-sort-by-length", action="store_true", help="disable length-sorted micro-batching")
    r.add_argument("--stream-file", help="optional JSONL file path for incremental token delta streaming (also read from BOMBYX_STREAM_FILE)")

    s = sub.add_parser("serve", help="BYO Workload: serve private OpenAI-compatible HTTP endpoints while mining PoUW blocks/shares")
    _add_common_args(s)
    s.add_argument("--kind", choices=("auto", "chat", "embedding", "rerank"), default="auto")
    s.add_argument("--model-name", help="model ID exposed on /v1/models (defaults to manifest name or directory basename)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--api-key", help="optional Bearer token required for /v1/* endpoints")
    s.add_argument("--api-key-file", help="file containing Bearer token on first line")
    s.add_argument("--max-body-bytes", type=int, default=DEFAULT_MAX_BODY_BYTES)
    s.add_argument("--batch-window-ms", type=int, default=20, help="dynamic decode batching coalesce window in ms (0 disables wait)")
    s.add_argument("--max-batch-size", type=int, default=128, help="max concurrent chat requests coalesced per decode batch (>=74 enables minable decode)")

    args = p.parse_args(argv)
    if args.max_output_tokens is None:
        args.max_output_tokens = manifest_max_output(args.model)
    if args.prove_threads is not None and args.prove_threads < 0:
        p.error("--prove-threads must be at least 0")
    if args.batch_lines < 1 or args.max_output_tokens < 1:
        p.error("--batch-lines and --max-output-tokens must be at least 1")
    if args.cmd == "serve":
        if args.plain_shares and not args.pool:
            p.error("--plain-shares requires --pool")
        if args.api_key and args.api_key_file:
            p.error("use at most one of --api-key and --api-key-file")
        if args.max_body_bytes < 1024:
            p.error("--max-body-bytes must be at least 1024")
        return serve(args)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
