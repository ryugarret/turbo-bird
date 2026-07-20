# Multi-architecture MoE engine — design & roadmap

This fork turns colibrì's single-model runtime (GLM-5.2, architecture
`glm_moe_dsa`) into a **config-driven engine that can load several Mixture-of-Experts
families**, so different MoE models can be run and **benchmarked for speed** locally on
a small box. First non-GLM target: **Mixtral** (Mistral AI — chosen for European
digital sovereignty and because it is one of the simplest MoE architectures to bring up).

Two principles, kept together:

- **Flexibility** — adding a family should be config + a small descriptor, not a rewrite.
- **Fidelity** — every family is gated by a **token-exact** teacher-forcing check against a
  `transformers` oracle before it is considered correct (the same discipline upstream uses
  with `ref_glm.json`). Flexibility never silently trades away correctness.

The tiered-memory machinery (expert cache, learning cache/`.coli_usage`, prefetch/`PILOT`,
`PIPE`/`URING`/`DIRECT` I/O, KV persistence, the int4 container + group-size autodetect) is
**architecture-agnostic and reused unchanged**. Only the *forward shape* is abstracted.

## What is GLM-specific today (anchors in `c/glm.c`)

| Concern | Today (GLM-5.2) | Line(s) |
|---|---|---|
| Config keys | `n_routed_experts`, `moe_intermediate_size`, `first_k_dense_replace`, MLA LoRA ranks, DSA `index_*` | `load_cfg` @ 1346–1420 |
| Hard group gate | `if(n_group!=1) exit(1)` | 1407 |
| Attention | **MLA**: `q_a/q_b` + `kv_a/kv_b` LoRA, `q_a_layernorm`, compressed KV (576 f/token) | 1545–1551 |
| Router | **sigmoid + bias** (`e_score_correction_bias`), group-limited, `routed_scale` | 2923, 3479–3493 |
| Experts | `mlp.experts.{e}.{gate,up,down}_proj`, SwiGLU (silu) | 1769, 3318 |
| Shared experts | `mlp.shared_experts.*` (always present) | 1568–1571 |
| Sparse attention | **DSA** lightning indexer (`indexer`), gated by `has_dsa`/`idx_type` | 1397–1404 |
| Spec head | **MTP** (`eh_proj`, layer `n_layers`) | 1585–1599 |
| Metal fast-path | hard-wired to exact GLM shape (`D==6144 && n_experts==256 …`) | 3873–3877 |

## The abstraction: an architecture descriptor

`c/arch.h` introduces an `Arch` descriptor selected by `model_type` (with an explicit
`COLI_ARCH=` / `--arch` override and an optional `colibri_arch.json` sidecar). It captures
the axes on which MoE families differ:

- **attention**: `MLA` (GLM, DeepSeek) vs `GQA` (Mixtral, Qwen3, GPT-OSS) vs `MHA`;
- **routing**: `SOFTMAX` (Mixtral, Qwen3) vs `SIGMOID_BIAS` (GLM, DeepSeek); grouped or not;
  renormalise top-k; routed scaling;
- **shared experts**: count (0 = none, as in Mixtral/Qwen3);
- **sparse attention**: `NONE` vs `DSA`;
- **spec head**: `NONE` vs `MTP`;
- **activation**: `SWIGLU` vs `GELU`;
- **tensor name map**: per-tensor templates (`{layer}`, `{expert}`);
- **config key aliases**: e.g. Mixtral's `num_local_experts` vs GLM's `n_routed_experts`.

The forward dispatches on these at the few divergent points; everything else is shared.

## GLM-5.2 vs Mixtral, side by side

| axis | GLM-5.2 (`glm_moe_dsa`) | Mixtral (`mixtral`) |
|---|---|---|
| attention | MLA (LoRA q/kv, compressed KV) | GQA (`q/k/v/o_proj`, `num_key_value_heads`) |
| head_dim | qk_nope 192 + qk_rope 64, v 256 | `hidden/heads` = 128 (or `head_dim`) |
| routing | sigmoid(logit)+bias, group-limited | softmax(logits), top-2 |
| renorm top-k | `norm_topk_prob` | yes (renormalise the 2 selected) |
| routed scaling | `routed_scaling_factor` | none (1.0) |
| experts / top-k | 256 / 8 | 8 / 2 |
| expert tensors | `mlp.experts.{e}.{gate,up,down}_proj` | `block_sparse_moe.experts.{e}.{w1,w3,w2}` |
| router tensor | `mlp.gate` (+ bias) | `block_sparse_moe.gate` (no bias) |
| shared experts | 1 | 0 |
| dense layers | `first_k_dense_replace` | 0 (all layers MoE) |
| sparse attn | DSA lightning indexer | none |
| spec head | MTP | none |
| activation | SwiGLU (silu) | SwiGLU (silu) |
| expert config keys | `n_routed_experts`, `moe_intermediate_size` | `num_local_experts`, `intermediate_size` |

Practically, ~70% of the porting effort for the whole non-MLA world is a **single new item:
the GQA attention path** (a normal KV layout + kernel, instead of MLA's compressed one).
Once GQA exists, Mixtral is otherwise "the easy MoE": softmax top-2, no bias/groups/shared/
MTP/DSA. Qwen3-MoE and GPT-OSS then reuse the GQA path with different name maps/routing.

## Benchmark harness (why this fork exists)

The engine already reports disk-service vs foreground-visible wait, cache hit rate, and
tokens/forward. This fork adds a reproducible matrix runner (`coli bench`) that, given a
fixed prompt set and a list of models, emits a comparable table per model:

- **TTFT**, **decode tok/s** (warm & cold), **tokens/forward** (if speculating),
  **cache hit rate**, **disk service time**, **resident RAM/VRAM**, optional **tok/s per watt**;
- output to JSON/CSV + a Markdown table, so families can be compared on *your* small box;
- `ref_*.json` teacher-forcing stays the **fidelity gate**: a model is not "green" until it
  matches its `transformers` oracle on a short forced sequence.

## Roadmap

- **Phase 0 — Fork** ✅ colibrì imported into `turbo-bird` with Apache-2.0 attribution
  (`NOTICE`); GLM baseline intact.
- **Phase 1 — Descriptor** 🔜 `c/arch.h` (this commit adds the header + registry for GLM +
  Mixtral) → route the hard-wired GLM assumptions in `glm.c` through it; **GLM stays
  token-exact** (non-regression guard).
- **Phase 2 — GQA + generic converter** bring up a **tiny** MoE end-to-end first (smoke
  test), validate token-exact vs transformers.
- **Phase 3 — Mixtral** `block_sparse_moe` name map, softmax top-2 routing, no shared;
  token-exact gate on Mixtral-8x7B (or a small proxy). Then Qwen3-MoE / GPT-OSS reuse GQA.
- **Phase 4 — `coli bench`** matrix runner + results table on the target hardware.

## Fitting a small local box

The streaming premise scales with **active params/token**, not total size. Good EU-local
targets: **Mixtral-8x7B** (~13B active — fewer/bigger experts, so streaming pays less but it
is the priority baseline), plus small MoEs for fast iteration during bring-up. All run fully
offline; the runtime path stays pure C with no network dependency.
