#!/usr/bin/env python3
"""Build a transformers oracle -> ref_<arch>.json for validating the generic MoE engine (c/moe.c).

Two modes:
  --tiny            build a TINY random model of the chosen family (runs on any laptop in seconds).
                    Weights + config are saved to --out so convert_moe.py can produce the container.
  --repo / --model  use a REAL HuggingFace checkpoint (big box). Weights are NOT re-saved; convert
                    them separately with convert_moe.py from the same source.

Why it is a fair oracle: the engine streams experts as int-N (lossy). Before computing the reference,
this script round-trips the EXPERT weights through the SAME per-row int-N quantization the engine and
convert_moe.py use (dense/embeddings stay full precision, exactly as the engine keeps them). So the
reference reflects the int-N model the engine actually runs, and a correct engine matches it
token-exact — not merely "close". This mirrors make_glm_oracle.py's --fp8 round-trip.

Output ref_<arch>.json = {prompt_ids, full_ids, tf_pred, ref_nll, ref_ppl}, the format c/moe.c reads.

Usage:
  python tools/make_ref.py --arch mixtral --tiny --out ./mixtral_tiny --ebits 4
  python tools/make_ref.py --repo mistralai/Mixtral-8x7B-Instruct-v0.1 --ebits 4 --prompt "The capital of France is"
"""
import argparse, json, math, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import torch
    from convert_moe import quantize_row, EXPERT_RE, detect_arch, MODEL_TYPE_HINT
except ImportError as exc:
    sys.exit(f"Missing dependency: {exc}. Install: pip install torch transformers safetensors")

# short arbitrary prompt token ids for --tiny (no tokenizer needed; kept < any sliding window)
TINY_PROMPT = [3, 14, 159, 26, 53, 58, 200, 11, 77, 240, 5, 99]


def build_tiny(arch: str):
    """Return a tiny random model of `arch` with non-trivial weights (eager attention)."""
    torch.manual_seed(1234)
    if arch == "mixtral":
        from transformers import MixtralConfig, MixtralForCausalLM
        cfg = MixtralConfig(
            vocab_size=256, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=2,  # real GQA (group=4)
            num_local_experts=4, num_experts_per_tok=2, max_position_embeddings=512,
            rms_norm_eps=1e-5, rope_theta=1000000.0, sliding_window=None,
            tie_word_embeddings=False, output_router_logits=False)
        cfg._attn_implementation = "eager"
        model = MixtralForCausalLM(cfg).eval()
    elif arch == "olmoe":
        from transformers import OlmoeConfig, OlmoeForCausalLM
        cfg = OlmoeConfig(
            vocab_size=256, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=8,  # MHA + QK-norm
            num_experts=8, num_experts_per_tok=4, max_position_embeddings=512,
            rms_norm_eps=1e-5, rope_theta=10000.0, norm_topk_prob=False,
            tie_word_embeddings=False)
        cfg._attn_implementation = "eager"
        model = OlmoeForCausalLM(cfg).eval()
    else:
        sys.exit(f"--tiny supports arch in {sorted(MODEL_TYPE_HINT.values())}, got {arch}")
    with torch.no_grad():                       # default init is near-zero -> scale for real margins
        for _, p in model.named_parameters():
            if p.dim() >= 2:
                p.normal_(0, 0.05)
    return model, cfg


def roundtrip_experts_int8(model, arch: str, ebits: int) -> int:
    """In-place: replace each expert weight W with dequant(quantize(W, ebits)), matching the engine.
       Dense/attention/embedding weights are left at full precision (the engine keeps them f32)."""
    expert_re = re.compile(EXPERT_RE[arch])
    n = 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if expert_re.search(name):
                q, scales = quantize_row(p.data, ebits)          # int8 + per-row f32 scale
                p.data.copy_((q.float() * scales.unsqueeze(1)).to(p.dtype))
                n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description="transformers oracle -> ref_<arch>.json")
    ap.add_argument("--arch", choices=sorted(MODEL_TYPE_HINT.values()), help="family (required for --tiny)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--tiny", action="store_true", help="build a tiny random oracle")
    src.add_argument("--repo", help="HuggingFace repo id (real model)")
    src.add_argument("--model", help="local HF checkpoint dir (real model)")
    ap.add_argument("--out", default=None, help="dir to save tiny weights+config (required for --tiny)")
    ap.add_argument("--ebits", type=int, default=4, help="expert quant bits for the round-trip (match convert_moe)")
    ap.add_argument("--ntokens", type=int, default=20, help="greedy continuation length")
    ap.add_argument("--prompt", default="The capital of France is", help="text prompt for real models")
    args = ap.parse_args()
    if not 2 <= args.ebits <= 8:
        sys.exit(f"--ebits must be 2..8 (got {args.ebits})")

    tokenizer = None
    if args.tiny:
        if not args.arch: sys.exit("--tiny requires --arch")
        if not args.out:  sys.exit("--tiny requires --out")
        arch = args.arch
        model, cfg = build_tiny(arch)
        prompt = list(TINY_PROMPT)
    else:
        srcdir = args.repo or args.model
        if not srcdir: sys.exit("give one of --tiny / --repo / --model")
        from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
        conf = AutoConfig.from_pretrained(srcdir)
        arch = args.arch or detect_arch_from_type(conf)
        print(f"loading {srcdir} (arch={arch}) ...")
        model = AutoModelForCausalLM.from_pretrained(srcdir, torch_dtype=torch.float32,
                                                     attn_implementation="eager").eval()
        tokenizer = AutoTokenizer.from_pretrained(srcdir)
        prompt = tokenizer(args.prompt, return_tensors="pt").input_ids[0].tolist()

    n_rt = roundtrip_experts_int8(model, arch, args.ebits)
    print(f"round-tripped {n_rt} expert tensors through int{args.ebits} (reference == the int-N model)")

    ids = torch.tensor([prompt])
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=args.ntokens, do_sample=False, use_cache=True)
    full = out[0].tolist()

    with torch.no_grad():                                   # teacher-forcing argmax + reference NLL
        logits = model(torch.tensor([full]), use_cache=False).logits[0]  # [seq, vocab]
    tf_pred = logits.argmax(-1).tolist()
    logp = torch.log_softmax(logits.float(), dim=-1)
    np_ = len(prompt)
    nlls = [-logp[i - 1, full[i]].item() for i in range(np_, len(full))]  # predict full[i] from pos i-1
    ref_nll = sum(nlls) / max(len(nlls), 1)

    ref = {"prompt_ids": prompt, "full_ids": full, "tf_pred": tf_pred,
           "ref_nll": ref_nll, "ref_ppl": math.exp(ref_nll), "arch": arch, "ebits": args.ebits}

    if args.tiny:
        out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
        from safetensors.torch import save_file
        sd = {k: v.contiguous() for k, v in model.state_dict().items()}
        save_file(sd, str(out / "model.safetensors"))
        json.dump(cfg.to_dict(), open(out / "config.json", "w"))
        print(f"saved tiny weights+config -> {out}")

    refpath = f"ref_{arch}.json"
    json.dump(ref, open(refpath, "w"))
    print(f"prompt tokens: {np_}  continuation: {len(full) - np_}")
    print(f"reference ppl (int{args.ebits} experts, teacher-forced): {ref['ref_ppl']:.3f}")
    print(f"saved {refpath}")
    print(f"\nnext: convert + run, e.g.")
    if args.tiny:
        print(f"  python tools/convert_moe.py --model {args.out} --out {args.out}_i4 --ebits {args.ebits} --arch {arch}")
        print(f"  COLI_ARCH={arch} SNAP={args.out}_i4 IDOT=0 ./moe 64 {args.ebits} {refpath}")
        print(f"  PPL=1 COLI_ARCH={arch} SNAP={args.out}_i4 IDOT=0 ./moe 64 {args.ebits} {refpath}")


def detect_arch_from_type(conf) -> str:
    mt = (getattr(conf, "model_type", "") or "").lower()
    for needle, arch in MODEL_TYPE_HINT.items():
        if needle in mt:
            return arch
    sys.exit(f"could not detect arch from model_type='{mt}'; pass --arch")


if __name__ == "__main__":
    main()
