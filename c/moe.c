/* moe.c — generic config-driven GQA + softmax-routed MoE engine (turbo-bird fork).
 *
 * Derived from upstream colibrì's olmoe.c (validated token-exact vs a transformers oracle),
 * generalised along the axes that differ between GQA-family MoE models so ONE engine drives
 * several families selected by an Arch descriptor (arch.h): OLMoE and Mixtral today, Qwen3-MoE
 * next. GLM-5.2 (MLA + DSA + MTP + shared experts) keeps its dedicated engine in glm.c.
 *
 * What is generalised over olmoe.c:
 *   - true GQA: num_key_value_heads < num_attention_heads (OLMoE is the MHA special case);
 *   - QK-norm is optional (OLMoE has it; Mixtral does not) — driven by the descriptor;
 *   - all tensor names (router + expert gate/up/down) come from the Arch descriptor
 *     (OLMoE: mlp.experts.*.{gate,up,down}_proj ; Mixtral: block_sparse_moe.experts.*.{w1,w3,w2});
 *   - config-key aliases (num_experts / num_local_experts, etc.).
 *
 * Everything else — expert streaming from disk, per-layer int8 LRU cache, SwiGLU experts,
 * softmax top-k routing with optional renormalisation, RoPE, the ref.json token-exact check
 * and the PPL loss-meter — is kept byte-for-byte from olmoe.c so the validated core is intact.
 *
 * Fidelity gate: a family is only "correct" once it matches its transformers oracle on a short
 * forced sequence (ref_<arch>.json). Loading here is necessary, not sufficient. See
 * docs/multi-arch.md.
 *
 * build:  make moe           run:  COLI_ARCH=mixtral SNAP=<dir> ./moe <cache> <expert_bits> [ref.json]
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <limits.h>
#if defined(__APPLE__) || defined(__linux__) || defined(__FreeBSD__)
#include <sys/resource.h>
#endif
#include "st.h"
#include "arch.h"

/* ---------- config ---------- */
typedef struct {
    int hidden, n_layers, n_heads, n_kv_heads, head_dim;
    int n_experts, topk, inter, vocab;
    float theta, eps; int norm_topk;
} Cfg;

/* ---------- dense per-layer weights ---------- */
typedef struct {
    float *in_ln, *post_ln, *q, *k, *v, *o, *qn, *kn, *gate;
} Layer;

/* ---------- expert LRU cache (quantised weights) — identical to olmoe.c ---------- */
typedef struct { int eid; int8_t *g, *u, *d; float *gs, *us, *ds; uint64_t used; } Slot;
typedef struct { Slot *slots; int n, cap; } LCache;

typedef struct {
    Cfg c;
    const Arch *arch;      /* selected family descriptor (arch.h) */
    int has_qk_norm;       /* arch->names.attn_qn != NULL */
    shards S;
    int quant_bits;
    float *embed, *lm_head, *final_norm;
    Layer *L;
    LCache *cache;
    uint64_t clock, hits, miss;
    float **K, **V; int kv_len, max_t;   /* KV cache sized by n_kv_heads */
    double dense_load_s;
} Model;

/* ---------- utility (identical to olmoe.c) ---------- */
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec*1e-9; }
#if defined(__APPLE__)
static double rss_gb(void) { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_maxrss / (1024.0*1024.0*1024.0); }
#else
static double rss_gb(void) { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_maxrss / (1024.0*1024.0); }
#endif
static float *falloc(int64_t n) { float *p = malloc(n*sizeof(float)); if(!p){fprintf(stderr,"OOM %ld\n",(long)n);exit(1);} return p; }

/* y[S,O] = x[S,I] @ W^T, W is [O,I] row-major (identical to olmoe.c) */
static void matmul(float *y, const float *x, const float *W, int S, int I, int O) {
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const float *w = W + (int64_t)o * I;
        for (int s = 0; s < S; s++) {
            const float *xs = x + (int64_t)s * I;
            float acc = 0.f;
            for (int i = 0; i < I; i++) acc += xs[i] * w[i];
            y[(int64_t)s * O + o] = acc;
        }
    }
}

#if defined(__ARM_NEON)
#include <arm_neon.h>
static inline int32_t dot_i8_16(const int8_t *a, const int8_t *b) {
    int32x4_t acc = vdupq_n_s32(0);
    int8x16_t va = vld1q_s8(a), vb = vld1q_s8(b);
#if defined(__ARM_FEATURE_DOTPROD)
    acc = vdotq_s32(acc, va, vb);
#else
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(va),  vget_low_s8(vb)));
    acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(va), vget_high_s8(vb)));
#endif
    return vaddvq_s32(acc);
}
#endif
/* quantised matmul (identical to olmoe.c) */
static void matmul_q(float *y, const float *x, const int8_t *q, const float *scale, int I, int O) {
#if defined(__ARM_NEON)
    static int idot = -1;
    if (idot < 0) { const char *e = getenv("IDOT"); idot = !(e && *e == '0'); }
    if (idot && I % 16 == 0 && I <= 4096) {
        int nb = I / 16; int8_t xi[4096]; float xs[256];
        for (int b = 0; b < nb; b++) {
            const float *xb = x + b*16;
            float am = 0.f; for (int i = 0; i < 16; i++) { float a = fabsf(xb[i]); if (a > am) am = a; }
            float s = am/127.f; if (s < 1e-12f) s = 1e-12f;
            xs[b] = s; float inv = 1.f/s;
            for (int i = 0; i < 16; i++) xi[b*16+i] = (int8_t)lrintf(xb[i]*inv);
        }
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < O; o++) {
            const int8_t *w = q + (int64_t)o * I;
            float acc = 0.f;
            for (int b = 0; b < nb; b++) acc += xs[b]*(float)dot_i8_16(xi+b*16, w+b*16);
            y[o] = acc * scale[o];
        }
        return;
    }
#endif
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const int8_t *w = q + (int64_t)o * I;
        float acc = 0.f;
        for (int i = 0; i < I; i++) acc += x[i] * (float)w[i];
        y[o] = acc * scale[o];
    }
}

/* per-row symmetric int8 quantisation (identical to olmoe.c) */
static void quantize_rows(const float *w, int8_t *q, float *scale, int O, int I, int bits) {
    int qmax = (1 << (bits - 1)) - 1;
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const float *wr = w + (int64_t)o * I;
        float amax = 0.f; for (int i = 0; i < I; i++) { float a = fabsf(wr[i]); if (a > amax) amax = a; }
        float s = amax / qmax; if (s < 1e-8f) s = 1e-8f;
        scale[o] = s;
        int8_t *qr = q + (int64_t)o * I;
        for (int i = 0; i < I; i++) {
            int v = (int)lrintf(wr[i] / s);
            if (v >  qmax) v =  qmax;
            if (v < -qmax-1) v = -qmax-1;
            qr[i] = (int8_t)v;
        }
    }
}

static void rmsnorm_row(float *out, const float *x, const float *w, int D, float eps) {
    double ms = 0; for (int i = 0; i < D; i++) ms += (double)x[i]*x[i];
    float r = 1.f / sqrtf((float)(ms / D) + eps);
    for (int i = 0; i < D; i++) out[i] = x[i] * r * w[i];
}
static void softmax_row(float *x, int n) {
    float m = -1e30f; for (int i = 0; i < n; i++) if (x[i] > m) m = x[i];
    float s = 0; for (int i = 0; i < n; i++) { x[i] = expf(x[i]-m); s += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= s;
}

/* ---------- config load: arch-aware key aliases ---------- */
static int ji(jval *r, const char *k, int def){ if(!k) return def; jval *v=json_get(r,k); return v?(int)v->num:def; }
/* try the arch alias first, then a fallback list, so a family's config just works */
static int ji_alias(jval *r, const char *primary, const char *const *fallbacks, int nf, int def){
    int v = ji(r, primary, INT_MIN); if(v!=INT_MIN) return v;
    for(int i=0;i<nf;i++){ v = ji(r, fallbacks[i], INT_MIN); if(v!=INT_MIN) return v; }
    return def;
}

static void load_cfg(Cfg *c, const Arch *A, const char *snap) {
    char path[2048]; snprintf(path, sizeof(path), "%s/config.json", snap);
    FILE *f = fopen(path, "rb"); if(!f){perror(path);exit(1);}
    fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
    char *buf = malloc(n+1); if(fread(buf,1,n,f)!=(size_t)n){} buf[n]=0; fclose(f);
    char *arena=NULL; jval *r = json_parse(buf, &arena);

    c->hidden    = ji(r,"hidden_size",0);
    c->n_layers  = ji(r,"num_hidden_layers",0);
    c->n_heads   = ji(r,"num_attention_heads",0);
    { const char *fb[]={"num_attention_heads"};      /* GQA: default to MHA if key absent */
      c->n_kv_heads = ji_alias(r, A->keys.n_kv_heads, fb, 1, c->n_heads); }
    { const char *fb[]={"num_local_experts","n_routed_experts","num_experts"};
      c->n_experts = ji_alias(r, A->keys.n_experts, fb, 3, 0); }
    c->topk      = ji(r, A->keys.experts_per_tok ? A->keys.experts_per_tok : "num_experts_per_tok", 0);
    { const char *fb[]={"moe_intermediate_size","intermediate_size"};
      c->inter = ji_alias(r, A->keys.expert_inter, fb, 2, 0); }
    c->vocab     = ji(r,"vocab_size",0);
    c->head_dim  = ji(r,"head_dim", c->n_heads ? c->hidden / c->n_heads : 0);
    jval *th = json_get(r,"rope_theta");  c->theta = th ? (float)th->num : 10000.f;
    jval *ep = json_get(r,"rms_norm_eps"); c->eps   = ep ? (float)ep->num : 1e-5f;
    /* norm_topk: honour config's norm_topk_prob when present, else the arch default.
       (Mixtral has no such key but always renormalises → arch default is 1.) */
    jval *nt = json_get(r,"norm_topk_prob");
    c->norm_topk = (nt && nt->t==J_BOOL) ? nt->boolean : A->norm_topk;

    /* validation choke point (mirrors glm.c CKR): hostile config dims must not pass */
    #define CKR(name,v,lo,hi) if((v)<(lo)||(v)>(hi)){ fprintf(stderr,"config: %s=%d outside [%d,%d]\n",name,(int)(v),(int)(lo),(int)(hi)); exit(1); }
    CKR("hidden_size",c->hidden,1,1<<20)          CKR("num_hidden_layers",c->n_layers,1,512)
    CKR("num_attention_heads",c->n_heads,1,4096)  CKR("num_key_value_heads",c->n_kv_heads,1,c->n_heads)
    CKR("num_experts",c->n_experts,1,4096)        CKR("num_experts_per_tok",c->topk,1,64)
    CKR("intermediate_size",c->inter,1,1<<24)     CKR("vocab_size",c->vocab,1,1<<24)
    CKR("head_dim",c->head_dim,1,1<<16)
    if(c->n_heads % c->n_kv_heads){ fprintf(stderr,"n_heads(%d) must be a multiple of n_kv_heads(%d)\n",c->n_heads,c->n_kv_heads); exit(1); }
    if(c->head_dim > 4096){ fprintf(stderr,"head_dim %d exceeds attention score buffer (4096)\n",c->head_dim); exit(1); }
    #undef CKR
    free(buf); free(arena);
}

static float *load_t(Model *m, const char *name) {
    int64_t n = st_numel(&m->S, name);
    if (n < 0) { fprintf(stderr, "missing %s\n", name); exit(1); }
    float *p = falloc(n);
    st_read_f32(&m->S, name, p, 0);
    return p;
}
/* per-layer suffix -> full name, then load resident (f32) */
static float *load_layer_t(Model *m, int layer, const char *suffix) {
    char nm[256]; snprintf(nm, sizeof(nm), "model.layers.%d.%s", layer, suffix);
    return load_t(m, nm);
}

static void model_init(Model *m, const Arch *A, const char *snap, int cap, int bits) {
    memset(m, 0, sizeof(*m));
    m->arch = A;
    m->has_qk_norm = A->names.attn_qn != NULL;
    m->quant_bits = bits;
    load_cfg(&m->c, A, snap);
    st_init(&m->S, snap);
    Cfg *c = &m->c;
    double t0 = now_s();
    m->embed      = load_t(m, A->names.embed);
    m->lm_head    = load_t(m, A->names.lm_head);
    m->final_norm = load_t(m, A->names.final_norm);
    m->L = calloc(c->n_layers, sizeof(Layer));
    for (int i = 0; i < c->n_layers; i++) {
        Layer *l = &m->L[i];
        l->in_ln   = load_layer_t(m, i, A->names.input_ln);
        l->post_ln = load_layer_t(m, i, A->names.post_ln);
        l->q = load_layer_t(m, i, A->names.attn_q);
        l->k = load_layer_t(m, i, A->names.attn_k);
        l->v = load_layer_t(m, i, A->names.attn_v);
        l->o = load_layer_t(m, i, A->names.attn_o);
        if (m->has_qk_norm) { l->qn = load_layer_t(m, i, A->names.attn_qn);
                              l->kn = load_layer_t(m, i, A->names.attn_kn); }
        l->gate = load_layer_t(m, i, A->names.router);
    }
    m->cache = calloc(c->n_layers, sizeof(LCache));
    for (int i = 0; i < c->n_layers; i++) { m->cache[i].cap = cap; m->cache[i].slots = calloc(cap, sizeof(Slot)); }
    m->dense_load_s = now_s() - t0;
}

/* expert weight loader (identical to olmoe.c: raw int8 container, else quantise on read) */
static void load_expert_w(Model *m, const char *name, int8_t *q, float *scale, int O, int I, float *tmp) {
    st_tensor *t = st_find(&m->S, name);
    if (t && t->dtype == 3) {                    /* I8/U8: colibri container */
        char qs[300]; snprintf(qs, sizeof(qs), "%s.qs", name);
        st_read_raw(&m->S, name, q, 1);
        st_read_f32(&m->S, qs, scale, 1);
        return;
    }
    st_read_f32(&m->S, name, tmp, 1);
    quantize_rows(tmp, q, scale, O, I, m->quant_bits);
}

/* build "model.layers.<L>.<expert-suffix-with-eid>" from the arch template (one %d = expert id) */
static void expert_name(const Model *m, char *nm, size_t sz, int layer, const char *tmpl, int eid) {
    char suf[192]; snprintf(suf, sizeof(suf), tmpl, eid);
    snprintf(nm, sz, "model.layers.%d.%s", layer, suf);
}

static void expert_get(Model *m, int layer, int eid, Slot **out) {
    LCache *lc = &m->cache[layer];
    for (int i = 0; i < lc->n; i++) if (lc->slots[i].eid == eid) {
        m->hits++; lc->slots[i].used = ++m->clock; *out = &lc->slots[i]; return;
    }
    m->miss++;
    Cfg *c = &m->c; const ArchNames *N = &m->arch->names;
    int64_t ng = (int64_t)c->inter * c->hidden, nd = (int64_t)c->hidden * c->inter;
    Slot *s;
    if (lc->n < lc->cap) {
        s = &lc->slots[lc->n++];
        s->g = malloc(ng); s->u = malloc(ng); s->d = malloc(nd);
        s->gs = falloc(c->inter); s->us = falloc(c->inter); s->ds = falloc(c->hidden);
    } else { int lru = 0; for (int i = 1; i < lc->n; i++) if (lc->slots[i].used < lc->slots[lru].used) lru = i; s = &lc->slots[lru]; }
    float *tmp = falloc(ng > nd ? ng : nd);
    char nm[256];
    expert_name(m,nm,sizeof(nm),layer,N->expert_gate,eid); load_expert_w(m,nm,s->g,s->gs,c->inter,c->hidden,tmp);
    expert_name(m,nm,sizeof(nm),layer,N->expert_up,  eid); load_expert_w(m,nm,s->u,s->us,c->inter,c->hidden,tmp);
    expert_name(m,nm,sizeof(nm),layer,N->expert_down,eid); load_expert_w(m,nm,s->d,s->ds,c->hidden,c->inter,tmp);
    free(tmp);
    s->eid = eid; s->used = ++m->clock;
    *out = s;
}

/* RoPE (NeoX/rotate_half convention, identical to olmoe.c) */
static void rope_head(float *x, int pos, const Cfg *c) {
    int h = c->head_dim / 2;
    for (int j = 0; j < h; j++) {
        float inv = powf(c->theta, -2.0f * j / c->head_dim);
        float ang = pos * inv, cs = cosf(ang), sn = sinf(ang);
        float a = x[j], b = x[j+h];
        x[j]   = a*cs - b*sn;
        x[j+h] = b*cs + a*sn;
    }
}

/* generic GQA attention. OLMoE (n_kv_heads==n_heads) is the MHA special case. */
static void attention(Model *m, Layer *l, int layer, float *x, int S, int pos_base, float *out) {
    Cfg *c = &m->c;
    int H = c->n_heads, KVH = c->n_kv_heads, hd = c->head_dim, D = c->hidden;
    int qdim = H*hd, kvdim = KVH*hd, group = H / KVH;   /* group = query heads per kv head */
    float *q = falloc((int64_t)S*qdim), *k = falloc((int64_t)S*kvdim), *vv = falloc((int64_t)S*kvdim);
    matmul(q,  x, l->q, S, D, qdim);
    matmul(k,  x, l->k, S, D, kvdim);
    matmul(vv, x, l->v, S, D, kvdim);
    for (int s = 0; s < S; s++) {
        if (m->has_qk_norm) {                            /* OLMoE: RMSNorm over the whole q/k vector */
            rmsnorm_row(q  + (int64_t)s*qdim,  q  + (int64_t)s*qdim,  l->qn, qdim,  c->eps);
            rmsnorm_row(k  + (int64_t)s*kvdim, k  + (int64_t)s*kvdim, l->kn, kvdim, c->eps);
        }
        int pos = pos_base + s;
        for (int hh = 0; hh < H;   hh++) rope_head(q + (int64_t)s*qdim  + hh*hd, pos, c);
        for (int hh = 0; hh < KVH; hh++) rope_head(k + (int64_t)s*kvdim + hh*hd, pos, c);
    }
    /* write k,v into the per-kv-head KV cache */
    for (int s = 0; s < S; s++) for (int hh = 0; hh < KVH; hh++) {
        int t = pos_base + s;
        memcpy(m->K[layer] + ((int64_t)hh*m->max_t + t)*hd, k  + (int64_t)s*kvdim + hh*hd, hd*sizeof(float));
        memcpy(m->V[layer] + ((int64_t)hh*m->max_t + t)*hd, vv + (int64_t)s*kvdim + hh*hd, hd*sizeof(float));
    }
    float scale = 1.f / sqrtf((float)hd);
    float *ctx = falloc((int64_t)S*qdim);
    #pragma omp parallel for collapse(2) schedule(static)
    for (int hh = 0; hh < H; hh++) {
        for (int s = 0; s < S; s++) {
            int kvh = hh / group;                        /* GQA: map query head -> kv head */
            int qpos = pos_base + s;
            const float *qv = q + (int64_t)s*qdim + hh*hd;
            float sc[4096];
            for (int t = 0; t <= qpos; t++) {
                const float *kv = m->K[layer] + ((int64_t)kvh*m->max_t + t)*hd;
                float acc = 0; for (int dd = 0; dd < hd; dd++) acc += qv[dd]*kv[dd];
                sc[t] = acc * scale;
            }
            softmax_row(sc, qpos+1);
            float *cx = ctx + (int64_t)s*qdim + hh*hd;
            for (int dd = 0; dd < hd; dd++) cx[dd] = 0;
            for (int t = 0; t <= qpos; t++) {
                const float *vrow = m->V[layer] + ((int64_t)kvh*m->max_t + t)*hd;
                float a = sc[t];
                for (int dd = 0; dd < hd; dd++) cx[dd] += a * vrow[dd];
            }
        }
    }
    matmul(out, ctx, l->o, S, qdim, D);                  /* o_proj: [D, qdim] */
    free(q); free(k); free(vv); free(ctx);
}

/* MoE (softmax over all experts -> top-k -> optional renorm -> SwiGLU). Identical maths to
   olmoe.c; Mixtral and OLMoE share this exact routing. */
static void moe(Model *m, Layer *l, int layer, float *x, int S, float *out) {
    Cfg *c = &m->c; int D = c->hidden, E = c->n_experts, K = c->topk, I = c->inter;
    float *logits = falloc((int64_t)S*E);
    matmul(logits, x, l->gate, S, D, E);
    memset(out, 0, (int64_t)S*D*sizeof(float));
    float *g = falloc(I), *u = falloc(I), *hh = falloc(D);
    for (int s = 0; s < S; s++) {
        float *pr = logits + (int64_t)s*E;
        softmax_row(pr, E);
        int idx[64]; float val[64];
        for (int kk = 0; kk < K; kk++) {
            int best = -1; float bv = -1e30f;
            for (int e = 0; e < E; e++) {
                int taken = 0; for (int j = 0; j < kk; j++) if (idx[j]==e){taken=1;break;}
                if (!taken && pr[e] > bv) { bv = pr[e]; best = e; }
            }
            idx[kk] = best; val[kk] = bv;
        }
        if (c->norm_topk) { float sm=0; for(int kk=0;kk<K;kk++) sm+=val[kk]; for(int kk=0;kk<K;kk++) val[kk]/=sm; }
        const float *xs = x + (int64_t)s*D;
        for (int kk = 0; kk < K; kk++) {
            Slot *e; expert_get(m, layer, idx[kk], &e);
            matmul_q(g, xs, e->g, e->gs, D, I);
            matmul_q(u, xs, e->u, e->us, D, I);
            for (int i = 0; i < I; i++) { float gv = g[i]; g[i] = (gv / (1.f + expf(-gv))) * u[i]; }
            matmul_q(hh, g, e->d, e->ds, I, D);
            float w = val[kk];
            float *os = out + (int64_t)s*D;
            for (int d = 0; d < D; d++) os[d] += w * hh[d];
        }
    }
    free(logits); free(g); free(u); free(hh);
}

static float *step(Model *m, const int *ids, int S, int pos_base) {
    Cfg *c = &m->c; int D = c->hidden;
    float *x = falloc((int64_t)S*D);
    for (int s = 0; s < S; s++) memcpy(x + (int64_t)s*D, m->embed + (int64_t)ids[s]*D, D*sizeof(float));
    float *nrm = falloc((int64_t)S*D), *tmp = falloc((int64_t)S*D);
    for (int i = 0; i < c->n_layers; i++) {
        Layer *l = &m->L[i];
        for (int s = 0; s < S; s++) rmsnorm_row(nrm + (int64_t)s*D, x + (int64_t)s*D, l->in_ln, D, c->eps);
        attention(m, l, i, nrm, S, pos_base, tmp);
        for (int64_t j = 0; j < (int64_t)S*D; j++) x[j] += tmp[j];
        for (int s = 0; s < S; s++) rmsnorm_row(nrm + (int64_t)s*D, x + (int64_t)s*D, l->post_ln, D, c->eps);
        moe(m, l, i, nrm, S, tmp);
        for (int64_t j = 0; j < (int64_t)S*D; j++) x[j] += tmp[j];
    }
    m->kv_len = pos_base + S;
    float *last = falloc(D);
    rmsnorm_row(last, x + (int64_t)(S-1)*D, m->final_norm, D, c->eps);
    float *logit = falloc(c->vocab);
    matmul(logit, last, m->lm_head, 1, D, c->vocab);
    free(x); free(nrm); free(tmp); free(last);
    return logit;
}

static void kv_alloc(Model *m, int max_t) {
    Cfg *c = &m->c; m->max_t = max_t;
    m->K = calloc(c->n_layers, sizeof(float*)); m->V = calloc(c->n_layers, sizeof(float*));
    for (int i = 0; i < c->n_layers; i++) {
        m->K[i] = falloc((int64_t)c->n_kv_heads * m->max_t * c->head_dim);
        m->V[i] = falloc((int64_t)c->n_kv_heads * m->max_t * c->head_dim);
    }
}

static void generate(Model *m, const int *prompt, int np, int n_new, int *out) {
    Cfg *c = &m->c;
    kv_alloc(m, np + n_new);
    for (int i = 0; i < np; i++) out[i] = prompt[i];
    float *logit = step(m, prompt, np, 0);
    int len = np;
    for (int s = 0; s < n_new; s++) {
        int best = 0; float bv = logit[0];
        for (int i = 1; i < c->vocab; i++) if (logit[i] > bv) { bv = logit[i]; best = i; }
        free(logit);
        out[len++] = best;
        if (s == n_new - 1) break;
        int one = best;
        logit = step(m, &one, 1, len - 1);
    }
}

/* teacher-forced NLL loss-meter (PPL=1). Also reports greedy agreement: at each teacher-forced
   step the engine's argmax is compared to the reference continuation token (full[i]). For a greedy
   oracle a correct forward agrees on every position — the strong per-step correctness signal, free
   of decode drift. *match_out receives the agreement count. */
static int tf_nll(Model *m, const int *full, int nfull, int np, double *nll_out, int *match_out) {
    Cfg *c = &m->c;
    kv_alloc(m, nfull);
    double nll = 0; int scored = 0, match = 0;
    float *logit = step(m, full, np, 0);
    for (int i = np; i < nfull; i++) {
        float mx = logit[0]; int am = 0;
        for (int v = 1; v < c->vocab; v++) if (logit[v] > mx) { mx = logit[v]; am = v; }
        double Z = 0; for (int v = 0; v < c->vocab; v++) Z += exp((double)logit[v] - mx);
        nll += -((double)logit[full[i]] - mx - log(Z));
        if (am == full[i]) match++;
        scored++;
        free(logit); logit = NULL;
        if (i == nfull - 1) break;
        logit = step(m, &full[i], 1, i);
    }
    if (logit) free(logit);
    *nll_out = nll / scored;
    if (match_out) *match_out = match;
    return scored;
}

static int *read_int_array(jval *o, const char *key, int *n_out) {
    jval *a = json_get(o, key);
    int *r = malloc(a->len * sizeof(int));
    for (int i = 0; i < a->len; i++) r[i] = (int)a->kids[i]->num;
    *n_out = a->len; return r;
}

/* resolve the arch: COLI_ARCH override, else config.json model_type / architectures[0] */
static const Arch *resolve_arch(const char *snap) {
    const char *override = getenv("COLI_ARCH");
    char path[2048]; snprintf(path, sizeof(path), "%s/config.json", snap);
    char *mt = NULL, *buf = NULL, *arena = NULL;
    FILE *f = fopen(path, "rb");
    if (f) {
        fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
        buf = malloc(n+1); if(fread(buf,1,n,f)!=(size_t)n){} buf[n]=0; fclose(f);
        jval *r = json_parse(buf, &arena);
        jval *j = r ? json_get(r,"model_type") : NULL;
        if (j && j->str) mt = j->str;
        if (!mt) { jval *a = r ? json_get(r,"architectures") : NULL;
                   if (a && a->t==J_ARR && a->len>0 && a->kids[0]->str) mt = a->kids[0]->str; }
    }
    const Arch *A = arch_detect(mt, override);
    if (A && A->attn==ATTN_GQA && A->route==ROUTE_SOFTMAX && !A->has_shared) {
        if (buf) free(buf); if (arena) free(arena); return A;
    }
    fprintf(stderr, "moe: this engine handles GQA + softmax-routed MoE without shared experts.\n");
    if (A) fprintf(stderr, "     arch '%s' needs the specialised engine (glm.c) or is not yet supported here.\n", A->name);
    else   fprintf(stderr, "     unknown model_type='%s'; set COLI_ARCH to one of the registered archs.\n", mt?mt:"(none)");
    if (buf) free(buf); if (arena) free(arena);
    exit(1);
}

int main(int argc, char **argv) {
    const char *snap = getenv("SNAP");
    if (!snap) { fprintf(stderr, "set SNAP=<snapshot directory>  (COLI_ARCH overrides model_type)\n"); return 1; }
    int cap  = argc > 1 ? atoi(argv[1]) : 16;
    int bits = argc > 2 ? atoi(argv[2]) : 8;
    if (bits < 2 || bits > 8) { fprintf(stderr, "quant_bits must be 2..8 (got %d); experts are int8-backed\n", bits); return 1; }
    const char *refpath = argc > 3 ? argv[3] : "ref.json";

    const Arch *A = resolve_arch(snap);

    FILE *f = fopen(refpath, "rb"); if(!f){perror(refpath);return 1;}
    fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
    char *buf=malloc(n+1); if(fread(buf,1,n,f)!=(size_t)n){} buf[n]=0; fclose(f);
    char *arena=NULL; jval *ref = json_parse(buf, &arena);
    int np, nfull; int *prompt = read_int_array(ref,"prompt_ids",&np); int *full = read_int_array(ref,"full_ids",&nfull);
    int n_new = nfull - np;

    printf("== Generic MoE engine [%s] · GQA+softmax · cache=%d experts/layer · experts@%d-bit ==\n", A->name, cap, bits);
    Model m; model_init(&m, A, snap, cap, bits);
    printf("cfg: hidden=%d layers=%d heads=%d kv_heads=%d head_dim=%d experts=%d top-%d inter=%d qk_norm=%d norm_topk=%d\n",
           m.c.hidden, m.c.n_layers, m.c.n_heads, m.c.n_kv_heads, m.c.head_dim, m.c.n_experts, m.c.topk, m.c.inter, m.has_qk_norm, m.c.norm_topk);
    printf("resident weights loaded in %.1fs | RSS after load: %.2f GB\n", m.dense_load_s, rss_gb());

    if (getenv("PPL") && atoi(getenv("PPL")) == 1) {
        double nll; int match; double t = now_s();
        int scored = tf_nll(&m, full, nfull, np, &nll, &match);
        double dt = now_s() - t;
        double tot = m.hits + m.miss;
        printf("TF greedy agreement vs reference: %d/%d\n", match, scored);
        printf("TF-NLL: %.4f nats/token over %d tokens  |  ppl = %.2f\n", nll, scored, exp(nll));
        printf("Expert cache hit rate: %.1f%%  (hit=%llu miss=%llu)\n", tot?100.0*m.hits/tot:0.0,
               (unsigned long long)m.hits, (unsigned long long)m.miss);
        printf("Speed: %.2f tok/s (%.1fs for %d tokens) | PEAK RSS: %.2f GB\n", scored/dt, dt, scored, rss_gb());
        free(buf); free(arena);
        return 0;
    }

    int *out = malloc((np + n_new) * sizeof(int));
    double t = now_s();
    generate(&m, prompt, np, n_new, out);
    double dt = now_s() - t;

    int match = 0;
    printf("\nReference: ");  for (int i=np;i<nfull;i++) printf("%d ", full[i]);
    printf("\nC engine : ");  for (int i=np;i<nfull;i++) { printf("%d ", out[i]); if (out[i]==full[i]) match++; }
    printf("\nMatching tokens: %d/%d\n", match, n_new);
    double tot = m.hits + m.miss;
    printf("\nPEAK RSS: %.2f GB\n", rss_gb());
    printf("Expert cache hit rate: %.1f%%  (hit=%llu miss=%llu)\n", tot?100.0*m.hits/tot:0.0,
           (unsigned long long)m.hits, (unsigned long long)m.miss);
    printf("Speed: %.2f tok/s (%.1fs for %d tokens)\n", n_new/dt, dt, n_new);
    free(buf); free(arena);
    return 0;
}
