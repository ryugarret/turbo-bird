# Validating the generic MoE engine on your machine

The generic engine (`c/moe.c`) is only "correct" for a family once it reproduces a
`transformers` **oracle** token-for-token. This harness lets you check that yourself — on a
laptop with a tiny model, or on a big box with real weights.

## Dependencies

The runtime is pure C. The oracle/converter are Python (host-side only):

```bash
pip install torch transformers safetensors
```

## Quick check (tiny model, any machine)

```bash
cd c
./tools/validate.sh mixtral        # or: ./tools/validate.sh olmoe   (2nd arg = expert bits, default 4)
```

It builds the engine, generates a **tiny random** model of the family with `transformers`,
quantizes it to the int-N container, runs the engine, and prints a verdict:

```
RESULT: PASS ✓  engine matches the oracle token-exact (greedy 20/20, teacher-forcing 20/20)
```

The tiny Mixtral exercises **real GQA** (8 query heads → 2 KV heads); the tiny OLMoE exercises
**QK-norm + MHA**. A `PASS` means the engine's attention, RoPE, softmax top-k routing, expert
streaming and the arch descriptor are all correct for that family.

## What makes it a fair, exact test

The engine streams experts as int-N (lossy). Before generating the reference, `make_ref.py`
round-trips the **expert** weights through the *same* per-row int-N quantization the engine and
`convert_moe.py` use (dense/attention/embeddings stay full precision, exactly as the engine keeps
them). So the oracle is the int-N model the engine actually runs — the match is expected to be
**exact**, not merely close. (`make_glm_oracle.py --fp8` does the same for GLM.)

Run the engine with `IDOT=0` for validation: on ARM this forces the byte-exact scalar dot path
instead of the int8-activation kernel (the harness sets it for you).

## What the numbers mean

- **Matching tokens N/M** — greedy decode agreement with the oracle continuation.
- **TF greedy agreement N/M** — per-position teacher-forcing agreement (isolates the forward pass
  from decode drift; the strongest correctness signal).
- **engine ppl vs reference ppl** — should match to ~1e-3. A correct forward with identical int-N
  weights gives (near-)identical perplexity.

A `MISMATCH` points to a real bug for that family: compare the `cfg:` line the engine prints with
the model's `config.json`, and check the family's entry in [`c/arch.h`](../c/arch.h) (tensor-name
templates, routing/attention axes, config-key aliases).

## Validating a real model (big box)

```bash
cd c
# 1) reference from the real checkpoint (experts round-tripped to int4 in memory):
python3 tools/make_ref.py --repo mistralai/Mixtral-8x7B-Instruct-v0.1 --ebits 4 \
        --prompt "The capital of France is" --ntokens 32
# 2) convert the same checkpoint to the streaming container:
python3 tools/convert_moe.py --repo mistralai/Mixtral-8x7B-Instruct-v0.1 --out ./mixtral_i4 --ebits 4
# 3) run + compare:
COLI_ARCH=mixtral SNAP=./mixtral_i4 IDOT=0 ./moe 64 4 ref_mixtral.json
PPL=1 COLI_ARCH=mixtral SNAP=./mixtral_i4 IDOT=0 ./moe 64 4 ref_mixtral.json
```

Commit the resulting `ref_mixtral.json` as the family's fidelity fixture once it passes.

## Known limitations (by design, today)

- **Full causal attention only.** If a model uses an *active* sliding window shorter than the
  sequence (some Mistral configs), long-context results diverge — not yet implemented. Mixtral-8x7B
  **Instruct**-v0.1 sets `sliding_window: null`, so it is unaffected; the tiny oracle sets it `None`.
- **GQA + softmax routing, no shared experts.** MLA / grouped routing / shared experts / MTP / DSA
  live in the specialised `glm.c` engine; the arch guard in `moe.c` rejects those and points there.
- **Greedy exact-match on tiny random models** can, in rare near-tie cases, flip one token from
  f32 accumulation-order differences. The teacher-forcing agreement and ppl comparison are the
  robust signals; a single greedy flip with `TF 20/20` and matching ppl is numerical, not a bug.
