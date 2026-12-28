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
from .decode import generate
from .economy import summarize_gemm_economy
from .linear import LAYOUTS, GemmLog, MiningBackend, PlainBackend, ReferenceBackend, default_layout, patch_model
from .openai import error_line, ok_line, parse_batch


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
        miner = bombyx_native.Miner(
            rpc=args.rpc,
            payee=args.payee,
            refresh_ms=args.refresh_ms,
            rpc_cookie=args.rpc_cookie,
            rpc_user=args.rpc_user,
            rpc_password_file=args.rpc_password_file,
            prove_threads=args.prove_threads,
        )
    elif args.pool:
        miner = bombyx_native.Miner(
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


def load(model_dir: str, backend, layout: str, log: GemmLog, device: torch.device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16)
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


def infer(tok, model, reqs, batch_lines: int, log: GemmLog | None = None, sort_by_length: bool = True) -> list[str]:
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
        outs = generate(model, enc["input_ids"], enc["attention_mask"], [reqs[i] for i in group], eos, detok, chosen, log=log)
        for i, (text, reason) in zip(group, outs):
            lines[i] = ok_line(reqs[i], text, reason, count)
    return lines


def hold_lock(path: str):
    f = open(path, "a")
    fcntl.flock(f, fcntl.LOCK_SH)
    return f


def run(args) -> int:
    try:
        reqs = parse_batch(sys.stdin.buffer.read(), args.max_output_tokens)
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
    tok, model, patched, layout = load(args.model, backend, args.layout, log, device)
    t1 = time.time()
    lines = infer(tok, model, reqs, args.batch_lines, log=log, sort_by_length=not args.no_sort_by_length)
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
    path = os.path.join(model_dir, "manifest.json")
    if not os.path.isfile(path):
        return 1024
    with open(path, "rb") as f:
        value = json.load(f).get("max_output_tokens")
    if type(value) is not int:
        raise SystemExit(f"{path}: max_output_tokens must be an integer")
    return value


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bombyx-worker", description="Bombyx inference worker: run a model on OpenAI Batch lines and mine with its integer matrix multiplications")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="OpenAI Batch request lines on stdin → result lines on stdout, mining while inferring")
    r.add_argument("--model", required=True, help="Hugging Face model directory (Qwen3.5-2B or Qwen3)")
    r.add_argument("--backend", choices=("mining", "plain", "reference"), default="mining")
    r.add_argument("--layout", choices=LAYOUTS, default="auto", help="int7 layers: auto is all for Qwen3.5 and mixed for Qwen3")
    r.add_argument("--rpc", help="solo: node JSON-RPC host:port (bombyxd run --json-rpc)")
    r.add_argument("--rpc-cookie", help="solo: node cookie file (<node data file>.cookie)")
    r.add_argument("--rpc-user", help="solo: RPC user (with --rpc-password-file)")
    r.add_argument("--rpc-password-file", help="solo: RPC password file (first line)")
    r.add_argument("--payee", help="solo: block reward address")
    r.add_argument("--pool", help="pool endpoint host:port (encrypted) or plain://host:port")
    r.add_argument("--pool-id", help="pool: expected pool address")
    r.add_argument("--key", help="pool: login key file")
    r.add_argument("--worker", default="", help="pool: worker name (<= 32 chars, A-Z a-z 0-9 . _ -)")
    r.add_argument(
        "--plain-shares",
        action="store_true",
        help="pool: submit plaintext witness shares (pool sees the winning tile's 8 activation rows); "
        "skipped for batches whose customer forbids it (BOMBYX_PLAIN_SHARES=forbid)",
    )
    r.add_argument(
        "--hold-lock",
        help="hold a shared lock on this file while running, so a random-matrix miner started with --yield-to pauses",
    )
    r.add_argument("--refresh-ms", type=int, default=500)
    r.add_argument(
        "--max-output-tokens", type=int, help="per-request output limit; defaults to max_output_tokens of manifest.json in --model, else 1024"
    )
    r.add_argument("--batch-lines", type=int, default=16, help="maximum request lines per forward pass")
    r.add_argument("--no-sort-by-length", action="store_true", help="disable length-sorted micro-batching")
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="where torch runs the non-int7 layers; int7 GEMMs use bombyx_native's device")
    r.add_argument("--prove-threads", type=int, help="threads for proof generation; 0 uses every core; default: min(8, cores - 2) on CUDA, else 0")
    r.add_argument("--proof-wait-s", type=float, default=120.0, help="wait for queued proofs before exiting")
    args = p.parse_args(argv)
    if args.max_output_tokens is None:
        args.max_output_tokens = manifest_max_output(args.model)
    if args.prove_threads is not None and args.prove_threads < 0:
        p.error("--prove-threads must be at least 0")
    if args.batch_lines < 1 or args.max_output_tokens < 1:
        p.error("--batch-lines and --max-output-tokens must be at least 1")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
