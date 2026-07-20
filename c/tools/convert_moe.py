#!/usr/bin/env python3
"""Convert a GQA-family MoE HuggingFace checkpoint to the colibri int-N container,
for the generic engine (c/moe.c). Supersedes convert_olmoe.py for the multi-family fork.

Dense weights pass through unchanged (the engine reads BF16/F16/F32 -> F32 on load).
Expert weights get row-wise symmetric quantization to --ebits bits (2..8) with float32
scales, stored one value per int8 byte — byte-for-byte the layout c/moe.c load_expert_w
expects (int8 tensor + a sibling "<name>.qs" f32 scale tensor). This mirrors moe.c
quantize_rows() exactly, so the container is token-identical to on-the-fly quantization.

The only thing that differs per family is the expert tensor naming; it is selected by
--arch (or auto-detected from config.json model_type), matching c/arch.h:

  olmoe    experts: model.layers.N.mlp.experts.E.{gate_proj,up_proj,down_proj}.weight
  mixtral  experts: model.layers.N.block_sparse_moe.experts.E.{w1,w3,w2}.weight

Usage:
  python tools/convert_moe.py --repo mistralai/Mixtral-8x7B-Instruct-v0.1 --out ./mixtral_i4
  python tools/convert_moe.py --model ./Mixtral-8x7B --out ./mixtral_i4 --ebits 4
  python tools/convert_moe.py --model ./OLMoE-1B-7B --out ./olmoe_i4 --arch olmoe
"""

import argparse, json, os, re, sys, shutil
from pathlib import Path

if sys.platform == "win32":
    for s in (sys.stdout, sys.stderr):
        try: s.reconfigure(encoding="utf-8")
        except (AttributeError, OSError): pass

try:
    import torch
    from safetensors.torch import load_file, save_file
except ImportError as exc:
    sys.exit(f"Missing dependencies: {exc}. Install: pip install torch safetensors")

# expert-tensor regex per architecture — keep in sync with c/arch.h name templates
EXPERT_RE = {
    "olmoe":   r"model\.layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)\.weight",
    "mixtral": r"model\.layers\.\d+\.block_sparse_moe\.experts\.\d+\.(w1|w2|w3)\.weight",
}
# substring (case-insensitive) of config.json model_type -> arch key
MODEL_TYPE_HINT = {"mixtral": "mixtral", "olmoe": "olmoe"}


def detect_arch(src: Path, override: str | None) -> str:
    if override:
        if override not in EXPERT_RE: sys.exit(f"--arch must be one of {sorted(EXPERT_RE)}")
        return override
    cfg = json.loads((src / "config.json").read_text())
    mt = (cfg.get("model_type") or "").lower()
    if not mt:
        archs = cfg.get("architectures") or [""]
        mt = archs[0].lower()
    for needle, arch in MODEL_TYPE_HINT.items():
        if needle in mt:
            return arch
    sys.exit(f"Could not detect arch from model_type='{mt}'. Pass --arch {sorted(EXPERT_RE)}.")


def quantize_row(w, bits: int = 8):
    """Row-wise symmetric quantization to `bits` (2..8) — mirrors moe.c quantize_rows():
        qmax=2**(bits-1)-1 ; scale=amax(|w|,row)/qmax ; q=clamp(round(w/scale),-qmax-1,qmax)."""
    qmax = (1 << (bits - 1)) - 1
    w_f32 = w.float()
    row_max = w_f32.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scales = row_max / qmax
    q = (w_f32 / scales).round().clamp(-qmax - 1, qmax).to(torch.int8)
    return q, scales.squeeze(1)


def main():
    ap = argparse.ArgumentParser(description="Convert a GQA MoE HF checkpoint -> colibri int-N container")
    srcg = ap.add_mutually_exclusive_group(required=True)
    srcg.add_argument("--repo", help="HuggingFace repo ID")
    srcg.add_argument("--model", help="Local HF checkpoint directory")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--ebits", type=int, default=4, help="Expert quant bits (2..8, default 4)")
    ap.add_argument("--arch", choices=sorted(EXPERT_RE), help="Force arch (else auto from model_type)")
    args = ap.parse_args()

    if not 2 <= args.ebits <= 8:
        sys.exit(f"--ebits must be 2..8 (got {args.ebits})")

    if args.repo:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        print(f"Downloading {args.repo}...")
        try:
            src_dir = snapshot_download(args.repo, local_files_only=True, max_workers=4)
        except LocalEntryNotFoundError:
            src_dir = None
        if src_dir is None or not any(Path(src_dir).glob("*.safetensors")):
            print("Downloading safetensors...")
            src_dir = snapshot_download(args.repo, max_workers=4)
    else:
        src_dir = args.model

    src = Path(src_dir)
    if not src.is_dir():                 sys.exit(f"Model directory not found: {src}")
    if not (src / "config.json").is_file(): sys.exit(f"config.json missing in {src}")

    arch = detect_arch(src, args.arch)
    expert_re = re.compile(EXPERT_RE[arch])
    print(f"arch: {arch}  (expert pattern: {EXPERT_RE[arch]})")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "config.json", out / "config.json")
    for extra in ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "tokenizer.model"):
        if (src / extra).is_file(): shutil.copy2(src / extra, out / extra)
    print(f"config + tokenizer -> {out}")

    shards = sorted(src.glob("*.safetensors"))
    if not shards: sys.exit(f"No safetensors found in {src}")

    expert_count = 0
    total_expert_f32 = total_expert_q = 0
    for si, shard in enumerate(shards, 1):
        print(f"[{si}/{len(shards)}] {shard.name}...", end=" ", flush=True)
        tensors = load_file(str(shard))
        out_tensors = {}
        for name, tensor in tensors.items():
            if expert_re.search(name):
                expert_count += 1
                q, scales = quantize_row(tensor, args.ebits)
                total_expert_f32 += tensor.numel() * tensor.element_size()
                total_expert_q += q.numel() + scales.numel() * 4
                out_tensors[name] = q
                out_tensors[name + ".qs"] = scales
            else:
                out_tensors[name] = tensor
        save_file(out_tensors, str(out / shard.name))
        print("ok")

    ratio = total_expert_q / max(total_expert_f32, 1) * 100
    print(f"\nDone. {expert_count} expert tensors quantized to int{args.ebits}.")
    print(f"Expert storage: {total_expert_f32/1e9:.1f} GB -> {total_expert_q/1e9:.1f} GB ({ratio:.0f}%)")
    print(f"Model ready at: {out}")
    print(f"\nRun: COLI_ARCH={arch} SNAP={out} ./moe 32 {args.ebits} ref.json")


if __name__ == "__main__":
    main()
