/* arch.h — architecture descriptor for the multi-family MoE engine (turbo-bird fork).
 *
 * Upstream colibrì hard-wires GLM-5.2 (architecture `glm_moe_dsa`) throughout glm.c:
 * tensor names, MLA attention, sigmoid+bias grouped routing, shared experts, DSA, MTP.
 * This header captures the axes on which MoE families differ so the forward can dispatch
 * on a small descriptor instead of #ifdefs, while the tiered-memory machinery stays shared.
 *
 * Selection order (see arch_detect): explicit COLI_ARCH / --arch override, then an optional
 * `colibri_arch.json` sidecar, then config.json `model_type`. A NULL name template means the
 * arch does not use that tensor (e.g. Mixtral has no shared experts, no MLA LoRA tensors).
 *
 * Fidelity gate: adding an arch here is necessary but NOT sufficient — a family is only
 * "correct" once it passes a token-exact teacher-forcing check vs a transformers oracle
 * (ref_<arch>.json), the same discipline upstream uses for GLM. See docs/multi-arch.md.
 *
 * This file compiles standalone:  cc -DARCH_SELFTEST -x c arch.h -o arch_selftest && ./arch_selftest
 */
#ifndef ARCH_H
#define ARCH_H
#include <string.h>

typedef enum { ATTN_MLA, ATTN_GQA, ATTN_MHA } ArchAttn;      /* MLA=GLM/DeepSeek, GQA=Mixtral/Qwen3 */
typedef enum { ROUTE_SOFTMAX, ROUTE_SIGMOID_BIAS } ArchRoute;/* Mixtral softmax vs GLM sigmoid+bias */
typedef enum { ACT_SWIGLU, ACT_GELU } ArchAct;               /* expert/MLP activation */

/* Tensor name templates. Top-level names are literal; per-layer suffixes are appended after
 * "model.layers.<L>." by the loader. Expert suffixes carry one %d (the expert index). NULL =
 * tensor absent for this architecture. Keeping names here removes every hard-wired string in
 * the loader (glm.c:1526-1599). */
typedef struct {
    /* top level */
    const char *embed;        /* e.g. "model.embed_tokens.weight" */
    const char *lm_head;      /* e.g. "lm_head.weight" */
    const char *final_norm;   /* e.g. "model.norm.weight" */
    /* per-layer suffixes (appended after "model.layers.<L>.") */
    const char *input_ln;     /* "input_layernorm.weight" */
    const char *post_ln;      /* "post_attention_layernorm.weight" */
    /* attention — MLA set (NULL for GQA/MHA) */
    const char *mla_q_a, *mla_q_a_ln, *mla_q_b;
    const char *mla_kv_a, *mla_kv_a_ln, *mla_kv_b;
    /* attention — GQA/MHA set (NULL for MLA) */
    const char *attn_q, *attn_k, *attn_v;
    const char *attn_qn, *attn_kn; /* optional GQA QK-norm (OLMoE has it; Mixtral does not) — NULL = none */
    /* attention — common */
    const char *attn_o;       /* "self_attn.o_proj.weight" */
    /* routing */
    const char *router;       /* "mlp.gate.weight" | "block_sparse_moe.gate.weight" */
    const char *router_bias;  /* GLM: "mlp.gate.e_score_correction_bias"; NULL for softmax archs */
    /* routed experts (one %d = expert index) */
    const char *expert_gate;  /* "mlp.experts.%d.gate_proj.weight" | "block_sparse_moe.experts.%d.w1.weight" */
    const char *expert_up;    /* "...up_proj.weight" | "...w3.weight" */
    const char *expert_down;  /* "...down_proj.weight" | "...w2.weight" */
    /* shared experts (NULL if none) */
    const char *shared_gate, *shared_up, *shared_down;
} ArchNames;

/* config.json key aliases — families name the same concept differently. */
typedef struct {
    const char *n_experts;      /* "n_routed_experts" | "num_local_experts" */
    const char *experts_per_tok;/* "num_experts_per_tok" (common) */
    const char *expert_inter;   /* "moe_intermediate_size" | "intermediate_size" */
    const char *n_kv_heads;     /* GQA: "num_key_value_heads"; NULL for MLA */
    const char *rope_theta;     /* "rope_theta" | nested under "rope_parameters" (NULL) */
} ArchCfgKeys;

typedef struct {
    const char *name;           /* canonical id: "glm_moe_dsa", "mixtral" */
    const char *model_type;     /* substring matched (case-insensitive) against config.json model_type */
    ArchAttn   attn;
    ArchRoute  route;
    ArchAct    act;
    int  grouped_route;         /* 1 = group-limited top-k (n_group>1); 0 = flat */
    int  norm_topk;             /* renormalise the selected top-k weights */
    int  has_shared;            /* shared experts present */
    int  has_dsa;               /* DSA lightning sparse attention */
    int  has_mtp;               /* native MTP speculative head */
    ArchNames names;
    ArchCfgKeys keys;
} Arch;

/* ---- registry -------------------------------------------------------------------------- */

static const Arch ARCH_REGISTRY[] = {
  { /* GLM-5.2 — upstream baseline, unchanged behaviour */
    .name="glm_moe_dsa", .model_type="glm",
    .attn=ATTN_MLA, .route=ROUTE_SIGMOID_BIAS, .act=ACT_SWIGLU,
    .grouped_route=0 /*n_group==1 for GLM-5.2*/, .norm_topk=1,
    .has_shared=1, .has_dsa=1, .has_mtp=1,
    .names={
      .embed="model.embed_tokens.weight", .lm_head="lm_head.weight", .final_norm="model.norm.weight",
      .input_ln="input_layernorm.weight", .post_ln="post_attention_layernorm.weight",
      .mla_q_a="self_attn.q_a_proj.weight", .mla_q_a_ln="self_attn.q_a_layernorm.weight",
      .mla_q_b="self_attn.q_b_proj.weight",
      .mla_kv_a="self_attn.kv_a_proj_with_mqa.weight", .mla_kv_a_ln="self_attn.kv_a_layernorm.weight",
      .mla_kv_b="self_attn.kv_b_proj.weight",
      .attn_q=0, .attn_k=0, .attn_v=0, .attn_o="self_attn.o_proj.weight",
      .router="mlp.gate.weight", .router_bias="mlp.gate.e_score_correction_bias",
      .expert_gate="mlp.experts.%d.gate_proj.weight", .expert_up="mlp.experts.%d.up_proj.weight",
      .expert_down="mlp.experts.%d.down_proj.weight",
      .shared_gate="mlp.shared_experts.gate_proj.weight", .shared_up="mlp.shared_experts.up_proj.weight",
      .shared_down="mlp.shared_experts.down_proj.weight",
    },
    .keys={ .n_experts="n_routed_experts", .experts_per_tok="num_experts_per_tok",
            .expert_inter="moe_intermediate_size", .n_kv_heads=0, .rope_theta=0 },
  },
  { /* Mixtral (Mistral AI) — first non-GLM target: GQA + softmax top-2, no bias/shared/DSA/MTP */
    .name="mixtral", .model_type="mixtral",
    .attn=ATTN_GQA, .route=ROUTE_SOFTMAX, .act=ACT_SWIGLU,
    .grouped_route=0, .norm_topk=1 /*Mixtral renormalises the 2 selected*/,
    .has_shared=0, .has_dsa=0, .has_mtp=0,
    .names={
      .embed="model.embed_tokens.weight", .lm_head="lm_head.weight", .final_norm="model.norm.weight",
      .input_ln="input_layernorm.weight", .post_ln="post_attention_layernorm.weight",
      .mla_q_a=0, .mla_q_a_ln=0, .mla_q_b=0, .mla_kv_a=0, .mla_kv_a_ln=0, .mla_kv_b=0,
      .attn_q="self_attn.q_proj.weight", .attn_k="self_attn.k_proj.weight",
      .attn_v="self_attn.v_proj.weight", .attn_o="self_attn.o_proj.weight",
      .router="block_sparse_moe.gate.weight", .router_bias=0,
      .expert_gate="block_sparse_moe.experts.%d.w1.weight",
      .expert_up  ="block_sparse_moe.experts.%d.w3.weight",
      .expert_down="block_sparse_moe.experts.%d.w2.weight",
      .shared_gate=0, .shared_up=0, .shared_down=0,
    },
    .keys={ .n_experts="num_local_experts", .experts_per_tok="num_experts_per_tok",
            .expert_inter="intermediate_size", .n_kv_heads="num_key_value_heads", .rope_theta="rope_theta" },
  },
  { /* OLMoE (allenai) — upstream already ships a standalone engine (olmoe.c). Registered here
       so the generic GQA-MoE engine can drive it too: GQA + softmax top-k, QK-norm, no shared. */
    .name="olmoe", .model_type="olmoe",
    .attn=ATTN_GQA, .route=ROUTE_SOFTMAX, .act=ACT_SWIGLU,
    .grouped_route=0, .norm_topk=1,
    .has_shared=0, .has_dsa=0, .has_mtp=0,
    .names={
      .embed="model.embed_tokens.weight", .lm_head="lm_head.weight", .final_norm="model.norm.weight",
      .input_ln="input_layernorm.weight", .post_ln="post_attention_layernorm.weight",
      .attn_q="self_attn.q_proj.weight", .attn_k="self_attn.k_proj.weight",
      .attn_v="self_attn.v_proj.weight", .attn_o="self_attn.o_proj.weight",
      .attn_qn="self_attn.q_norm.weight", .attn_kn="self_attn.k_norm.weight",
      .router="mlp.gate.weight", .router_bias=0,
      .expert_gate="mlp.experts.%d.gate_proj.weight", .expert_up="mlp.experts.%d.up_proj.weight",
      .expert_down="mlp.experts.%d.down_proj.weight",
    },
    .keys={ .n_experts="num_experts", .experts_per_tok="num_experts_per_tok",
            .expert_inter="intermediate_size", .n_kv_heads="num_key_value_heads", .rope_theta="rope_theta" },
  },
};
#define ARCH_COUNT ((int)(sizeof(ARCH_REGISTRY)/sizeof(ARCH_REGISTRY[0])))

/* case-insensitive substring, portable (no strcasestr on MinGW/MSVC — mirrors glm.c:mt_is_glm) */
static int arch_ci_contains(const char *hay, const char *needle){
    if(!hay||!needle||!*needle) return 0;
    size_t nl=strlen(needle);
    for(; *hay; hay++){
        size_t i=0; for(; i<nl && hay[i]; i++){ char a=hay[i]|32, b=needle[i]|32; if(a!=b) break; }
        if(i==nl) return 1;
    }
    return 0;
}

/* exact canonical name lookup (for COLI_ARCH / --arch override) */
static const Arch *arch_by_name(const char *name){
    if(!name) return 0;
    for(int i=0;i<ARCH_COUNT;i++) if(!strcmp(ARCH_REGISTRY[i].name,name)) return &ARCH_REGISTRY[i];
    return 0;
}

/* detect from config.json model_type (substring, case-insensitive). Returns NULL if unknown —
 * caller decides whether to error or fall back. `override` (COLI_ARCH/--arch) wins when set. */
static const Arch *arch_detect(const char *model_type, const char *override){
    if(override && *override){ const Arch *a=arch_by_name(override); if(a) return a; }
    if(model_type) for(int i=0;i<ARCH_COUNT;i++)
        if(arch_ci_contains(model_type, ARCH_REGISTRY[i].model_type)) return &ARCH_REGISTRY[i];
    return 0;
}

#ifdef ARCH_SELFTEST
#include <stdio.h>
int main(void){
    int fail=0;
    const Arch *glm = arch_detect("glm_moe_dsa", 0);
    const Arch *mix = arch_detect("MixtralForCausalLM", 0);   /* case-insensitive substring */
    const Arch *olm = arch_detect("OlmoeForCausalLM", 0);     /* case-insensitive substring */
    const Arch *qwn = arch_detect("qwen3_moe", 0);            /* not registered yet -> NULL */
    const Arch *ovr = arch_detect("glm_moe_dsa", "mixtral");  /* override wins */

    if(!glm || strcmp(glm->name,"glm_moe_dsa")){ printf("FAIL: glm detect\n"); fail=1; }
    if(!mix || strcmp(mix->name,"mixtral")){ printf("FAIL: mixtral detect\n"); fail=1; }
    if(!olm || strcmp(olm->name,"olmoe")){ printf("FAIL: olmoe detect\n"); fail=1; }
    if(qwn){ printf("FAIL: qwen should be unknown\n"); fail=1; }
    if(!ovr || strcmp(ovr->name,"mixtral")){ printf("FAIL: override\n"); fail=1; }

    /* QK-norm distinguishes the two GQA archs: OLMoE has it, Mixtral does not */
    if(olm && !olm->names.attn_qn){ printf("FAIL: olmoe should have qk-norm\n"); fail=1; }
    if(mix && mix->names.attn_qn){ printf("FAIL: mixtral should have no qk-norm\n"); fail=1; }

    /* invariants that the forward will rely on */
    if(glm){
        if(glm->attn!=ATTN_MLA || glm->route!=ROUTE_SIGMOID_BIAS){ printf("FAIL: glm axes\n"); fail=1; }
        if(!glm->names.mla_q_a || glm->names.attn_q){ printf("FAIL: glm should be MLA-only\n"); fail=1; }
        if(!glm->has_shared || !glm->names.router_bias){ printf("FAIL: glm shared/bias\n"); fail=1; }
    }
    if(mix){
        if(mix->attn!=ATTN_GQA || mix->route!=ROUTE_SOFTMAX){ printf("FAIL: mixtral axes\n"); fail=1; }
        if(mix->names.mla_q_a || !mix->names.attn_q){ printf("FAIL: mixtral should be GQA-only\n"); fail=1; }
        if(mix->has_shared || mix->names.router_bias){ printf("FAIL: mixtral no shared/bias\n"); fail=1; }
        if(!mix->keys.n_kv_heads || strcmp(mix->keys.n_experts,"num_local_experts")){ printf("FAIL: mixtral keys\n"); fail=1; }
        /* expert-name template must accept the expert index */
        char b[128]; snprintf(b,sizeof(b),mix->names.expert_gate,3);
        if(strcmp(b,"block_sparse_moe.experts.3.w1.weight")){ printf("FAIL: expert template '%s'\n",b); fail=1; }
    }
    printf(fail?"arch.h self-test: FAIL\n":"arch.h self-test: OK (%d archs)\n", ARCH_COUNT);
    return fail;
}
#endif
#endif /* ARCH_H */
