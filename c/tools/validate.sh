#!/usr/bin/env bash
# validate.sh — one-command token-exact validation of the generic MoE engine (c/moe.c).
#
# Builds a TINY random model of the given family with transformers as an oracle, quantizes it
# to the int-N streaming container, runs the C engine, and checks the engine reproduces the
# oracle token-for-token. Runs on any machine in seconds; needs: pip install torch transformers safetensors.
#
#   ./tools/validate.sh mixtral        # or: olmoe        (optional 2nd arg = expert bits, default 4)
#
# To validate a REAL model instead, see docs/validation.md (make_ref.py --repo … + convert_moe.py).
set -euo pipefail

ARCH="${1:-mixtral}"
EBITS="${2:-4}"
cd "$(dirname "$0")/.."                      # -> c/
TINY="/tmp/tb_${ARCH}_tiny"
CONT="/tmp/tb_${ARCH}_i4"
REF="ref_${ARCH}.json"

echo "== turbo-bird validation :: arch=${ARCH} experts=int${EBITS} =="

echo "[1/4] building engine (make moe)"
make -s moe

echo "[2/4] building tiny transformers oracle (round-tripped to int${EBITS})"
python3 tools/make_ref.py --arch "$ARCH" --tiny --out "$TINY" --ebits "$EBITS" --ntokens 20

echo "[3/4] converting oracle weights -> int${EBITS} streaming container"
python3 tools/convert_moe.py --model "$TINY" --out "$CONT" --ebits "$EBITS" --arch "$ARCH" >/dev/null
echo "     container ready: $CONT"

echo "[4/4] running the C engine (IDOT=0 for the byte-exact scalar path)"
GREEDY_OUT="$(COLI_ARCH="$ARCH" SNAP="$CONT" IDOT=0 ./moe 64 "$EBITS" "$REF" 2>&1)"
PPL_OUT="$(PPL=1 COLI_ARCH="$ARCH" SNAP="$CONT" IDOT=0 ./moe 64 "$EBITS" "$REF" 2>&1)"

echo "-------------------------------------------------------------"
echo "$GREEDY_OUT" | grep -E "cfg:|Matching tokens" || true
echo "$PPL_OUT"    | grep -E "TF greedy agreement|TF-NLL" || true

# reference ppl from the oracle
REF_PPL="$(python3 -c "import json;print(f\"{json.load(open('$REF'))['ref_ppl']:.3f}\")")"
ENG_PPL="$(echo "$PPL_OUT" | sed -n 's/.*ppl = \([0-9.]*\).*/\1/p' | head -1)"
echo "engine ppl = ${ENG_PPL}   reference ppl = ${REF_PPL}"

# verdict: token-exact greedy match AND full teacher-forcing agreement
GM="$(echo "$GREEDY_OUT" | sed -n 's/.*Matching tokens: \([0-9]*\)\/\([0-9]*\).*/\1 \2/p' | head -1)"
TF="$(echo "$PPL_OUT"    | sed -n 's/.*TF greedy agreement vs reference: \([0-9]*\)\/\([0-9]*\).*/\1 \2/p' | head -1)"
echo "-------------------------------------------------------------"
ok=1
[ -n "$GM" ] && [ "${GM% *}" = "${GM#* }" ] || ok=0
[ -n "$TF" ] && [ "${TF% *}" = "${TF#* }" ] || ok=0
if [ "$ok" = 1 ]; then
  echo "RESULT: PASS ✓  engine matches the oracle token-exact (greedy ${GM/ /\/}, teacher-forcing ${TF/ /\/})"
else
  echo "RESULT: MISMATCH ✗  greedy=${GM:-?} teacher-forcing=${TF:-?}"
  echo "  A mismatch means an engine/config bug for this family — compare cfg above with the model's"
  echo "  config.json, and check the arch descriptor in arch.h. See docs/validation.md."
  exit 1
fi
