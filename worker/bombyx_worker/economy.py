def decode_breakeven_price_per_1k(
    pouw_atoms_per_sec: int,
    decode_tok_per_sec: int,
    decode_minable_permille: int = 0,
) -> int:
    if pouw_atoms_per_sec < 0:
        raise ValueError("pouw_atoms_per_sec must be non-negative")
    if decode_tok_per_sec <= 0:
        raise ValueError("decode_tok_per_sec must be positive")
    if not 0 <= decode_minable_permille <= 1000:
        raise ValueError("decode_minable_permille must be in 0..=1000")
    lost_permille = 1000 - decode_minable_permille
    num = pouw_atoms_per_sec * lost_permille
    return (num + decode_tok_per_sec - 1) // decode_tok_per_sec


def summarize_gemm_economy(entries: list[tuple[str, str, int, int, int]], minable_fn) -> dict:
    prefill_gemms = 0
    minable_prefill_gemms = 0
    decode_gemms = 0
    minable_decode_gemms = 0
    prefill_macs = 0
    minable_prefill_macs = 0
    decode_macs = 0
    minable_decode_macs = 0
    for phase, _, m, n, k in entries:
        macs = m * n * k
        ok = bool(minable_fn(m, n, k))
        if phase == "decode":
            decode_gemms += 1
            decode_macs += macs
            if ok:
                minable_decode_gemms += 1
                minable_decode_macs += macs
        else:
            prefill_gemms += 1
            prefill_macs += macs
            if ok:
                minable_prefill_gemms += 1
                minable_prefill_macs += macs
    total_macs = prefill_macs + decode_macs
    minable_macs = minable_prefill_macs + minable_decode_macs
    return {
        "prefill_gemms": prefill_gemms,
        "minable_prefill_gemms": minable_prefill_gemms,
        "decode_gemms": decode_gemms,
        "minable_decode_gemms": minable_decode_gemms,
        "prefill_macs": prefill_macs,
        "minable_prefill_macs": minable_prefill_macs,
        "decode_macs": decode_macs,
        "minable_decode_macs": minable_decode_macs,
        "minable_mac_ratio": round(minable_macs / total_macs, 4) if total_macs else 0.0,
    }
