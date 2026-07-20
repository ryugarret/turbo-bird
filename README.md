# turbo-bird

**A tiny, fully-local engine for running and speed-benchmarking Mixture-of-Experts models
by streaming experts from disk.** Pure C, zero dependencies on the runtime path. One managed
memory hierarchy (VRAM → RAM → disk); insufficient fast memory costs speed, never precision.

turbo-bird is **config-driven and multi-family**: you point it at a converted checkpoint and it
picks the right forward pass from an architecture registry. The goal is to load *different* MoE
models on a small local box and compare how fast they run — with per-model **token-exact**
validation so "it runs" never quietly means "it runs wrong".

> **Origin & credit.** turbo-bird is a fork of **[JustVugg/colibri](https://github.com/JustVugg/colibri)**
> (Apache-2.0), an engine specialised for a single model (GLM-5.2). All credit for the streaming
> runtime, the tiered-memory design, and the validated GLM/OLMoE cores belongs to the colibrì
> authors — see [`NOTICE`](NOTICE). This fork's contribution is the generalisation across MoE
> families and the validation/benchmark tooling around it.

## The idea

A Mixture-of-Experts model activates only a small fraction of its parameters per token. So the
model doesn't need to *fit* in fast memory — it needs to be **placed**: the dense part (attention,
router, norms, embeddings) stays resident in RAM, while the routed experts are streamed from disk
on demand and cached (int8, per-layer LRU). That placement idea is architecture-independent, which
is exactly why it can be made multi-family.

## Two engines, one registry

The architecture registry lives in [`c/arch.h`](c/arch.h) — a small descriptor per family
(attention kind, routing kind, tensor-name templates, config-key aliases). Two engines consume it:

| engine | family | attention | routing | models |
|---|---|---|---|---|
| **`c/moe.c`** | generic GQA-MoE | GQA / MHA | softmax top-k | **Mixtral**, **OLMoE**, (next) Qwen3-MoE, GPT-OSS |
| **`c/glm.c`** | MLA-MoE (specialised) | MLA + DSA | sigmoid + bias, grouped | **GLM-5.2**, (later) DeepSeek |

`moe.c` is the new, generic engine — derived from colibrì's validated `olmoe.c` and generalised
with true GQA (`n_kv_heads < n_heads`), optional QK-norm, and descriptor-supplied tensor names.
`glm.c` is colibrì's specialised MLA engine, kept untouched for the GLM/DeepSeek path. Adding a new
GQA-family model is normally **one registry entry + a token-exact check**, not a new engine.

See [`docs/multi-arch.md`](docs/multi-arch.md) for the full design, the GLM↔Mixtral mapping, and the roadmap.

## Dependencies — read this before "pip install"

**The engine is pure C with zero runtime dependencies.** Running inference on an
already-converted model needs only a C compiler + OpenMP — no Python, no libraries. Python
(torch/transformers) is used **only** by host-side, one-time tooling, exactly as in upstream
colibrì ("*the engine at runtime is pure C — python is only used by the one-time converter*").

| plane | what it does | needs |
|---|---|---|
| **Run the engine** | inference / benchmark on a converted model | **C only** — compiler + OpenMP, zero deps |
| **Convert weights** | HF checkpoint → int-N streaming container (once, offline) | Python: `torch`, `safetensors` |
| **Validate** | build the oracle, check token-exact | Python: `torch`, `transformers` |

The Python tooling and its `requirements.txt` live in [`c/tools/`](c/tools/) — installing it does
**not** add any dependency to the engine binary. If you already have a converted `*_i4/` container,
`./moe …` runs with nothing installed but a C toolchain.

```bash
pip install -r c/tools/requirements.txt      # host tooling only (convert + validate); NOT the engine
```

## Quickstart

### Build

```bash
cd c && make moe          # generic GQA-MoE engine  (make glm builds the MLA engine)
```

### Validate on any machine (no big download)

The validation harness builds a **tiny random model** with `transformers` as an oracle, converts it,
runs the C engine, and checks the engine reproduces the reference token-for-token. It runs on a
laptop in seconds and is how you confirm the engine's maths (GQA, routing, RoPE, streaming) is correct.

```bash
cd c
pip install -r tools/requirements.txt                 # host tooling only (see Dependencies above)
./tools/validate.sh mixtral                           # or: ./tools/validate.sh olmoe
```

A correct engine matches the oracle **token-exact** and reports a matching perplexity. See
[`docs/validation.md`](docs/validation.md) for what the numbers mean and how to validate a **real**
model (e.g. `mistralai/Mixtral-8x7B-Instruct-v0.1`) on a bigger box.

### Run a real model

```bash
cd c
python3 tools/convert_moe.py --repo mistralai/Mixtral-8x7B-Instruct-v0.1 --out ./mixtral_i4 --ebits 4
COLI_ARCH=mixtral SNAP=./mixtral_i4 ./moe 64 4 ref.json
```

`COLI_ARCH` is optional — the engine reads `model_type` from `config.json` and picks the family
itself; set it only to override.

## Adding a model family

1. Add an entry to `ARCH_REGISTRY` in [`c/arch.h`](c/arch.h): attention/routing axes, tensor-name
   templates, config-key aliases. Run the self-test: `cc -DARCH_SELFTEST -x c arch.h -o /tmp/t && /tmp/t`.
2. If the family is GQA + softmax-routed without shared experts, `moe.c` already handles it. If it
   needs MLA / grouped routing / shared experts, that path lives in `glm.c`.
3. Add a token-exact check (`tools/validate.sh <arch>`), and only then call it supported.

## Repo layout

```
c/
  arch.h            architecture registry (the multi-family descriptor)
  moe.c             generic GQA-MoE engine (Mixtral, OLMoE, …)
  glm.c             specialised MLA-MoE engine (GLM-5.2)
  olmoe.c           reference OLMoE engine (kept as the validated template)
  st.h json.h ...   runtime headers (safetensors reader, JSON, platform shims)
  tools/
    convert_moe.py  HF checkpoint → int-N streaming container (any GQA family)
    make_ref.py     transformers oracle → ref_<arch>.json (tiny or real)
    validate.sh     one-command token-exact validation harness
docs/
  multi-arch.md     design, GLM↔Mixtral mapping, roadmap
  validation.md     how to validate on your machine
```

## Status

- ✅ `arch.h` registry (GLM-5.2, Mixtral, OLMoE) + generic `moe.c` engine; builds clean, runs
  end-to-end on synthetic GQA/MHA models.
- 🔜 **Phase 3:** token-exact fidelity gate on real Mixtral-8x7B weights (the harness in this repo).
- 🔜 `coli bench` matrix runner for cross-model speed tables.

Contributions of benchmark datapoints from real hardware are the most useful thing you can add.

## License

Apache-2.0 (see [`LICENSE`](LICENSE)). This is a fork of [colibrì](https://github.com/JustVugg/colibri);
retained upstream copyright and the statement of changes are in [`NOTICE`](NOTICE).
