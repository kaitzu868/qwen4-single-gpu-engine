#!/usr/bin/env python3
"""Stage 1 Precision Alignment Harness (Golden Reference Dump & Engine Verification).

Two-mode workflow:
  1) Dump Golden Reference from official `transformers` (or `vLLM` eager):
     python scripts/verify_alignment.py --mode dump-ref \
       --model-dir /root/autodl-tmp/Qwen4-35B-A3B-FP8 \
       --out docs/benchmarks/golden_ref.pt \
       --max-new-tokens 64

  2) Verify your custom Qwen4 engine (or PLE sync vs async arm) against Golden Reference:
     python scripts/verify_alignment.py --mode check \
       --ref docs/benchmarks/golden_ref.pt \
       --cand docs/benchmarks/cand_stage1_async.pt

     Or directly invoke a Python probe function `module.path:probe_fn(prompt_ids, max_new_tokens, anchor_layers)`:
     python scripts/verify_alignment.py --mode check \
       --ref docs/benchmarks/golden_ref.pt \
       --engine-probe qwen4_engine.engine:run_alignment_probe
"""

import argparse
import importlib
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

DEFAULT_PROMPTS = [
    "Explain the key difference between PagedAttention and linear attention in three concise bullet points.",
    "请用简洁的语言解释什么是 KV Cache 量化，以及为什么在非过载场景下可能出现吞吐回退？",
    "Write a Python function `lru_evict(cache, key)` implementing an O(1) LRU cache update using OrderedDict:\n```python\n",
    "Calculate step by step: (17 * 23) + (144 / 12) - 89 =",
    # Long-range exact recall stress test (specifically exercises GDN + QSA sparse indexer)
    "Remember these codes: ALPHA=7391, BETA=2048, GAMMA=9917, DELTA=4402. "
    + ("Filler sentence for context spacing. " * 20)
    + "Now list the exact values of ALPHA, BETA, GAMMA, and DELTA:",
]

DEFAULT_ANCHOR_LAYERS = [0, 3, 19, 39]  # Layer 0 (GDN), Layer 3 (first QSA), Mid, Final


def find_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """Finds the text decoder layer ModuleList across Qwen4 causal/multimodal wrappers."""
    candidates = [
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
    ]
    for path in candidates:
        obj: Any = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, torch.nn.ModuleList) and len(obj) > 0:
            return obj
    raise RuntimeError("Could not locate decoder ModuleList; pass layer path explicitly.")


def dump_reference(model_dir: str, out_path: Path, max_new_tokens: int, anchor_layers: list[int]):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[dump-ref] Loading tokenizer & model from {model_dir} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    layers = find_decoder_layers(model)
    valid_anchors = [idx for idx in anchor_layers if 0 <= idx < len(layers)]
    print(f"[dump-ref] Found {len(layers)} decoder layers; anchoring layers {valid_anchors}")

    records = []
    with torch.inference_mode():
        for p_idx, prompt in enumerate(DEFAULT_PROMPTS):
            enc = tokenizer(prompt, return_tensors="pt")
            input_ids = enc["input_ids"].to(model.device)

            # 1. Single prefill pass with hooks to capture anchor layer hidden states + step-0 logits
            captured_hidden: dict[int, torch.Tensor] = {}
            handles = []

            def make_hook(layer_id: int):
                def _hook(_mod, _inp, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    # Save last prompt token hidden vector in FP32 on CPU
                    captured_hidden[layer_id] = hs[0, -1, :].detach().to(torch.float32).cpu()

                return _hook

            for lid in valid_anchors:
                handles.append(layers[lid].register_forward_hook(make_hook(lid)))

            prefill_out = model(input_ids=input_ids, use_cache=False)
            for h in handles:
                h.remove()

            step0_logits = prefill_out.logits[0, -1, :].detach().to(torch.float32).cpu()
            top5_vals, top5_ids = torch.topk(step0_logits, k=5)

            # 2. Full greedy generation
            gen_ids = model.generate(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )
            new_ids = gen_ids[0, input_ids.shape[1] :].detach().cpu().tolist()
            decoded = tokenizer.decode(new_ids, skip_special_tokens=False)

            records.append(
                {
                    "prompt_idx": p_idx,
                    "prompt": prompt,
                    "prompt_ids": input_ids[0].detach().cpu().tolist(),
                    "generated_ids": new_ids,
                    "decoded_text": decoded,
                    "step0_top5_ids": top5_ids.tolist(),
                    "step0_top5_logits": top5_vals.tolist(),
                    "anchor_hidden": captured_hidden,
                }
            )
            print(f"  [Prompt {p_idx}] prompt_len={input_ids.shape[1]}, gen_len={len(new_ids)}, top1_id={top5_ids[0].item()}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_dir": model_dir, "anchor_layers": valid_anchors, "records": records}, out_path)
    print(f"[dump-ref] Saved golden reference to {out_path}")


def load_probe(spec: str):
    mod_name, fn_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, fn_name)


def compare_records(
    ref_payload: dict,
    cand_records: list[dict],
    cos_thresh: float,
    require_exact_tokens: bool,
) -> bool:
    ref_records = ref_payload.get("records", [])
    anchors = ref_payload.get("anchor_layers", [])

    total_tokens = 0
    matched_tokens = 0
    all_pass = True

    print("=" * 88)
    print(f"Alignment Check | Prompts: {len(ref_records)} | Anchors: {anchors} | Cos Thresh: {cos_thresh}")
    print("=" * 88)

    if not ref_records:
        print("[FAIL] Reference payload contains 0 records.")
        print("-" * 88)
        print("Overall Verdict: FAIL")
        return False

    if not cand_records or len(cand_records) != len(ref_records):
        print(f"[FAIL] Record count mismatch: ref={len(ref_records)} vs cand={len(cand_records)}")
        all_pass = False

    for ref, cand in zip(ref_records, cand_records):
        p_idx = ref["prompt_idx"]
        cand_p_idx = cand.get("prompt_idx")
        prompt_idx_ok = cand_p_idx is None or cand_p_idx == p_idx
        if not prompt_idx_ok:
            all_pass = False

        r_ids = ref.get("generated_ids", [])
        c_ids = cand.get("generated_ids", [])
        n = min(len(r_ids), len(c_ids))
        first_diff = next((i for i in range(n) if r_ids[i] != c_ids[i]), None)
        exact_prefix = n if first_diff is None else first_diff
        total_tokens += len(r_ids)
        matched_tokens += exact_prefix

        # Check anchor layers in ascending order to pinpoint first diverging or missing layer
        layer_msgs = []
        first_bad_layer = None
        ref_anchors = ref.get("anchor_hidden") or {}
        cand_anchors = cand.get("anchor_hidden") or {}
        for lid in anchors:
            r_h = ref_anchors.get(lid)
            c_h = cand_anchors.get(lid)
            if r_h is None or c_h is None:
                all_pass = False
                if first_bad_layer is None:
                    first_bad_layer = lid
                layer_msgs.append(f"L{lid}:MISSING[FAIL]")
                continue
            r_h = r_h.to(torch.float32)
            c_h = c_h.to(torch.float32)
            cos = F.cosine_similarity(r_h.unsqueeze(0), c_h.unsqueeze(0)).item()
            max_err = (r_h - c_h).abs().max().item()
            flag = "OK" if cos >= cos_thresh else "FAIL"
            if cos < cos_thresh:
                all_pass = False
                if first_bad_layer is None:
                    first_bad_layer = lid
            layer_msgs.append(f"L{lid}:cos={cos:.6f},max={max_err:.4f}[{flag}]")

        # Step-0 top1 check
        r_top5_ids = ref.get("step0_top5_ids") or []
        c_top5_ids = cand.get("step0_top5_ids") or []
        r_top5_logits = ref.get("step0_top5_logits") or []
        c_top5_logits = cand.get("step0_top5_logits") or []
        if r_top5_ids and c_top5_ids and r_top5_logits and c_top5_logits:
            r_top1 = r_top5_ids[0]
            c_top1 = c_top5_ids[0]
            logit_diff = abs(r_top5_logits[0] - c_top5_logits[0])
            top1_msg = f"ref={r_top1} vs cand={c_top1} (|d_logit|={logit_diff:.4f})"
        else:
            all_pass = False
            top1_msg = "MISSING[FAIL]"

        tok_ok = (first_diff is None) and (len(r_ids) == len(c_ids)) and (len(r_ids) > 0)
        if require_exact_tokens and not tok_ok:
            all_pass = False

        status = "PASS" if (prompt_idx_ok and tok_ok and first_bad_layer is None and top1_msg != "MISSING[FAIL]") else "FAIL"
        print(
            f"[Prompt {p_idx}] {status} | exact_prefix={exact_prefix}/{len(r_ids)} "
            f"| step0_top1: {top1_msg}"
        )
        if not prompt_idx_ok:
            print(f"    [DIAG] Prompt index mismatch: ref={p_idx} vs cand={cand_p_idx}")
        if layer_msgs:
            print("    Layers: " + "  ".join(layer_msgs))
        if first_diff is not None:
            print(f"    First token divergence at step {first_diff}: ref={r_ids[first_diff]} vs cand={c_ids[first_diff]}")
        if first_bad_layer is not None:
            print(f"    [DIAG] Hidden state first diverged or missing at Layer {first_bad_layer}!")

    print("-" * 88)
    pct = 100.0 * matched_tokens / max(1, total_tokens)
    print(f"Summary: Exact Greedy Prefix Match = {matched_tokens}/{total_tokens} ({pct:.2f}%)")
    print(f"Overall Verdict: {'PASS' if all_pass else 'FAIL'}")
    return all_pass


def main():
    parser = argparse.ArgumentParser(description="Qwen4 Stage 1 Golden Reference & Precision Alignment Harness")
    parser.add_argument("--mode", choices=("dump-ref", "check"), required=True)
    parser.add_argument("--model-dir", type=str, help="HF model path for dump-ref mode")
    parser.add_argument("--out", type=Path, default=Path("docs/benchmarks/golden_ref.pt"))
    parser.add_argument("--ref", type=Path, default=Path("docs/benchmarks/golden_ref.pt"))
    parser.add_argument("--cand", type=Path, help="Pre-saved candidate .pt file (same schema as golden_ref.pt)")
    parser.add_argument("--engine-probe", type=str, help="Python callable `pkg.mod:fn(prompt_ids, max_new_tokens, anchors)`")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--anchors", type=int, nargs="+", default=DEFAULT_ANCHOR_LAYERS)
    parser.add_argument("--cos-thresh", type=float, default=0.9995, help="Min cosine similarity for anchor hidden states")
    parser.add_argument("--allow-token-diff", action="store_true", help="Do not fail exit code on token mismatch")
    args = parser.parse_args()

    if args.mode == "dump-ref":
        if not args.model_dir:
            parser.error("--model-dir is required for --mode dump-ref")
        dump_reference(args.model_dir, args.out, args.max_new_tokens, args.anchors)
        return

    ref_payload = torch.load(args.ref, map_location="cpu", weights_only=False)
    if args.cand:
        cand_payload = torch.load(args.cand, map_location="cpu", weights_only=False)
        cand_records = cand_payload["records"]
    elif args.engine_probe:
        probe_fn = load_probe(args.engine_probe)
        cand_records = []
        anchors = ref_payload["anchor_layers"]
        for rec in ref_payload["records"]:
            res = probe_fn(rec["prompt_ids"], len(rec["generated_ids"]), anchors)
            res["prompt_idx"] = rec["prompt_idx"]
            cand_records.append(res)
    else:
        parser.error("Provide either --cand or --engine-probe for --mode check")

    ok = compare_records(
        ref_payload=ref_payload,
        cand_records=cand_records,
        cos_thresh=args.cos_thresh,
        require_exact_tokens=not args.allow_token_diff,
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
