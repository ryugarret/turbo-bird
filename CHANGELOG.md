# Changelog

All notable changes to colibrì are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/).

## Fork: turbo-bird — [Unreleased]

`turbo-bird` is a fork of [JustVugg/colibri](https://github.com/JustVugg/colibri)
(upstream commit `72874f3`). Goal: turn the single-model (GLM-5.2) runtime into a
config-driven, multi-family MoE engine for local speed benchmarking, keeping
per-model token-exact validation. First non-GLM target: **Mixtral**.

### Added
- `NOTICE` — Apache-2.0 attribution to upstream colibrì.
- `docs/multi-arch.md` — multi-architecture design, GLM↔Mixtral mapping, roadmap.
- `c/arch.h` — architecture descriptor + registry (GLM-5.2, Mixtral, OLMoE): per-family
  attention/routing axes, tensor-name templates, and config-key aliases, with a passing
  standalone self-test (`cc -DARCH_SELFTEST -x c arch.h`).
- `c/moe.c` — generic, config-driven **GQA + softmax-routed MoE engine**, derived from the
  validated upstream `olmoe.c` and driven by `arch.h`. One engine for OLMoE, Mixtral, and
  (next) Qwen3-MoE. Generalises `olmoe.c` with true GQA (`n_kv_heads < n_heads`), optional
  QK-norm, and descriptor-supplied tensor names / config-key aliases; the validated core
  maths (attention, softmax top-k routing, SwiGLU, int8 expert streaming, `ref.json`
  token-exact check, PPL meter) are kept byte-for-byte. `make moe` target added.
- `c/tools/convert_moe.py` — HF→int-N container converter for the generic engine, selecting
  the expert-name scheme by `--arch`/`model_type` (supersedes `convert_olmoe.py`).

### Verified
- `arch.h` self-test passes (3 archs).
- `moe.c` compiles clean (`-Wall -Wextra`) and runs end-to-end on synthetic toy snapshots:
  a GQA Mixtral toy (2 q-heads → 1 kv-head, softmax top-2, no QK-norm) and an MHA OLMoE toy
  (QK-norm, `num_experts` alias) both exercise the full attention + expert-streaming path;
  the arch guard rejects an MLA arch (`COLI_ARCH=glm_moe_dsa`).
- **Pending (Phase 3):** token-exact validation on real Mixtral weights vs a `transformers`
  oracle — the correctness gate, deliberately not claimed until measured.

### Unchanged
- `c/glm.c` (GLM-5.2 MLA/DSA/MTP engine) is untouched; GLM behaviour is unaffected.

## Fork: turbo-bird — README, cleanup & validation harness

### Changed
- `README.md` rewritten as turbo-bird's own project page (config-driven multi-family MoE engine,
  two-engine design, quickstart, add-a-family guide) with clear upstream attribution — no longer a
  banner on colibrì's README.
- `c/moe.c`: in PPL mode, also report **teacher-forcing greedy agreement** vs the reference
  continuation (the strong per-step forward-correctness signal).

### Added
- `c/tools/make_ref.py` — transformers oracle → `ref_<arch>.json`. Builds a **tiny random** model
  (any laptop) or loads a real checkpoint; round-trips expert weights through the same int-N
  quantization the engine uses, so the reference is token-exact against the int-N model.
- `c/tools/validate.sh` — one-command harness: build → tiny oracle → convert → run → PASS/FAIL
  verdict (greedy match, teacher-forcing agreement, engine-vs-reference ppl).
- `docs/validation.md` — how to validate on your machine (tiny + real), what the numbers mean,
  known limitations.

### Removed (minimal prune — upstream branding/CI only)
- `README.zh-TW.md`, `assets/colibri*.svg`, `.github/workflows/{ci,check,release}.yml`.
- Kept: both engines, all runtime headers, `web/`, `desktop/`, `docs/`, and all upstream tooling.

## [1.0.0] — 2026-07-19

First tagged release. The engine has been running in production since late June
2026; this tag marks the baseline for semantic versioning going forward.

### Highlights

- **GLM-5.2 (744B MoE)** runs on ~25 GB RAM in pure C, streaming experts from disk
- **Three-tier placement**: VRAM (hot) / RAM (warm) / NVMe (cold), with a learning
  cache that pins your workload's hottest experts automatically
- **CUDA backend**: multi-GPU expert tier, dense tensor distribution, batched
  ragged attention, resident pipeline (`COLI_CUDA_PIPE=2`)
- **Metal backend** (Apple Silicon): batched expert SwiGLU + fused decode attention
  on unified memory GPU
- **MTP speculation**: native GLM-5.2 draft heads, grammar-forced drafts, kernel-
  pinned verification (`SPEC_PIN=1`)
- **OpenAI-compatible API**: `coli serve` with SSE streaming, KV slots, bounded
  queue, web dashboard (`coli web`)
- **Web UI**: chat with live metrics, expert cortex brain page, profiling breakdown,
  expert atlas 3-D galaxy
- **Cross-platform**: Linux, macOS, Windows 11 (native MinGW), PowerPC; CI on all three
- **Auto-tune**: `coli plan --auto-tier` classifies the bottleneck and derives
  MTP/PIPE/NUMA/PIN settings with explanations

### Engine

- Token-exact validation against `transformers` oracle (teacher-forcing 32/32)
- Compressed MLA KV cache (576 floats/token, 57× smaller), persisted across
  restarts (`.coli_kv`, zero re-prefill)
- DSA sparse attention (lightning indexer), faithfully implemented
- Router-lookahead prefetch (`PILOT=1`, 71.6% predictive)
- Async expert I/O pool (`PIPE=1`), io_uring batching (`URING=1`)
- NUMA-aware expert placement (`COLI_NUMA=1`, +13–40% on multi-socket)
- AVX2 / AVX-512 / AVX-VNNI / ARM NEON / NEON-i8mm / POWER VSX kernels
- int4 / int8 / int2 / grouped-int4 (fmt=4) quantization formats

### Tools

- `coli convert` — FP8→int4 one-shard-at-a-time converter
- `coli doctor` — read-only setup diagnostics
- `coli plan` — resource planner with auto-tune prescription
- `coli bench` — MMLU / HellaSwag / ARC quality benchmarks
- Expert atlas (`tools/analyze.py --web`) — measured topic affinity for 19,456 experts

### Community

- 30+ hardware datapoints in the benchmark tracker
- Contributions from 20+ authors across engine, docs, tooling, and ports
