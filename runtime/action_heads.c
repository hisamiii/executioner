#define _GNU_SOURCE
#include "action_heads.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__F16C__)
#include <immintrin.h>
#define AH_USE_AVX512 1
#else
#define AH_USE_AVX512 0
#endif

static const char *kTransitionNames[ACTION_MAX_TRANSITIONS] = {
    "stay",
    "advance_checklist",
    "retry",
    "backtrack",
    "done",
    "escalate",
};

static const char *kHidBitNames[ACTION_MAX_HID_BITS] = {
    "W", "A", "S", "D",
    "SHIFT", "SPACE", "R", "CTRL",
    "ALT", "ENTER", "ESC", "TAB",
    "BACKSPACE", "LMB", "RMB", "MMB",
};

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float fp16_to_fp32_scalar(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
#endif
}

typedef struct TensorRef {
    char name[128];
    int is_f32;
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t off_start;
    uint64_t off_end;
} TensorRef;

typedef struct StepWeights {
    const uint16_t *ptr_q_w;      // [pointer_dim, d_model]
    const uint16_t *ptr_k_w;      // [pointer_dim, d_model]
    const float    *head_logits_w;// [pointer_num_heads] if pointer_num_heads > 1
    float          *head_weights_sm; // precomputed softmax(head_logits_w)
    const uint16_t *sub0_w;       // [subpatch_hidden, d_model * 2]
    const float    *sub0_b;       // [subpatch_hidden] (pre-decoded F32)
    const uint16_t *sub2_w;       // [2, subpatch_hidden]
    const float    *sub2_b;       // [2]
    const uint16_t *pres0_w;      // [present_hidden, d_model * 2] (optional)
    const float    *pres0_b;      // [present_hidden]
    const uint16_t *pres2_w;      // [1, present_hidden]
    const float    *pres2_b;      // [1]
    const uint16_t *md0_w;        // [subpatch_hidden, d_model]
    const float    *md0_b;        // [subpatch_hidden]
    const uint16_t *md2_w;        // [2, subpatch_hidden]
    const float    *md2_b;        // [2]
    const uint16_t *hid_w;        // [num_hid_bits, d_model]
    const float    *hid_b;        // [num_hid_bits]
    const uint16_t *slot_w;       // [num_type_slots, d_model]
    const float    *slot_b;       // [num_type_slots]
    const uint16_t *trans_w;      // [num_transitions, d_model]
    const float    *trans_b;      // [num_transitions]
    int present;
    int has_present_head;
} StepWeights;

#define AH_MAX_THREADS 8

typedef void (*ah_job_fn)(void *ctx, uint32_t tid, uint32_t n_threads);

struct ActionHeads {
    ActionHeadConfig cfg;
    uint8_t *raw_data;            // contiguous tensor payload from safetensors (64-byte aligned)
    size_t raw_size;

    // Decoded small bias/norm arrays + optional fused F16 weight buffer (exact order from safetensors)
    float *aux_arena;
    size_t aux_used;
    size_t aux_cap;

    // motor_hist_enc
    const uint16_t *mh0_w;        // [d_model, motor_hist_dim]
    const float    *mh0_b;        // [d_model]
    const float    *mh2_w;        // [d_model] LayerNorm weight
    const float    *mh2_b;        // [d_model] LayerNorm bias
    const uint16_t *mh3_w;        // [d_model, d_model]
    const float    *mh3_b;        // [d_model]

    StepWeights step1;
    StepWeights step2;

    // Pre-allocated scratch buffers (zero malloc per tick!)
    float *scr_q;                 // [pointer_dim]
    float *scr_q_scaled;          // [pointer_dim] (scaled by head softmax weight / sqrt(head_dim))
    float *scr_k;                 // [ACTION_MAX_PATCHES_CAP * pointer_dim]
    float *scr_attended;          // [d_model]
    float *scr_sub_in;            // [d_model * 2]
    float *scr_sub_h;             // [subpatch_hidden]
    float *scr_pres_h;            // [max(1, present_hidden)]
    float *scr_md_h;              // [subpatch_hidden]
    float *scr_mh_h;              // [d_model]

    // Lightweight persistent worker pool (tid 0 = caller, tid 1..n_workers = threads)
    uint32_t n_threads;
    pthread_t workers[AH_MAX_THREADS];
    uint32_t worker_ids[AH_MAX_THREADS];
    void *worker_args[AH_MAX_THREADS];
    _Atomic uint32_t job_gen;
    _Atomic uint32_t done_count;
    _Atomic int stop_flag;
    ah_job_fn job_fn;
    void *job_ctx;
    pthread_mutex_t sleep_mu;
    pthread_cond_t sleep_cv;
    _Atomic uint32_t sleeping_count;
};

static float *alloc_aux(ActionHeads *ah, size_t n) {
    if (ah->aux_used + n > ah->aux_cap) {
        fprintf(stderr, "action_heads: aux arena overflow\n");
        return NULL;
    }
    float *p = ah->aux_arena + ah->aux_used;
    ah->aux_used += n;
    return p;
}

static float *decode_to_f32(ActionHeads *ah, const uint8_t *base, const TensorRef *t) {
    size_t numel = 1;
    for (uint32_t i = 0; i < t->ndim; i++) numel *= t->shape[i];
    float *dst = alloc_aux(ah, numel);
    if (!dst) return NULL;
    if (t->is_f32) {
        memcpy(dst, base + t->off_start, numel * sizeof(float));
    } else {
        const uint16_t *src = (const uint16_t *)(base + t->off_start);
        for (size_t i = 0; i < numel; i++) dst[i] = fp16_to_fp32_scalar(src[i]);
    }
    return dst;
}

// ---------- Minimal JSON helpers ----------

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

static const char *parse_json_str(const char *p, const char *end, char *out, size_t cap) {
    p = skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t n = 0;
    while (p < end && *p != '"') {
        char c = *p++;
        if (c == '\\' && p < end) {
            c = *p++;
        }
        if (n + 1 < cap) out[n++] = c;
    }
    if (p >= end || *p != '"') return NULL;
    if (cap > 0) out[n] = '\0';
    return p + 1;
}

static const char *parse_json_u64(const char *p, const char *end, uint64_t *out) {
    p = skip_ws(p, end);
    if (p >= end || !isdigit((unsigned char)*p)) return NULL;
    uint64_t v = 0;
    while (p < end && isdigit((unsigned char)*p)) {
        v = v * 10u + (uint64_t)(*p - '0');
        p++;
    }
    *out = v;
    return p;
}

static const char *skip_json_value(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') {
        char tmp[16];
        return parse_json_str(p, end, tmp, sizeof(tmp));
    }
    if (*p == '{' || *p == '[') {
        char open = *p, close = (*p == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (p < end && depth > 0) {
            if (*p == '"') {
                p++;
                while (p < end && *p != '"') {
                    if (*p == '\\' && p + 1 < end) p += 2;
                    else p++;
                }
                if (p < end) p++;
                continue;
            }
            if (*p == open) depth++;
            else if (*p == close) depth--;
            p++;
        }
        return (depth == 0) ? p : NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) p++;
    return p;
}

static int parse_safetensors_header(const char *hdr, size_t len, uint64_t data_size,
                                    TensorRef *refs, size_t max_refs, size_t *out_count)
{
    const char *p = hdr;
    const char *end = hdr + len;
    p = skip_ws(p, end);
    if (p >= end || *p != '{') return -1;
    p++;
    size_t count = 0;
    while (1) {
        p = skip_ws(p, end);
        if (p >= end) return -1;
        if (*p == '}') { p++; break; }
        char key[128];
        p = parse_json_str(p, end, key, sizeof(key));
        if (!p) return -1;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') return -1;
        p++;
        if (strcmp(key, "__metadata__") == 0) {
            p = skip_json_value(p, end);
            if (!p) return -1;
        } else {
            p = skip_ws(p, end);
            if (p >= end || *p != '{') return -1;
            p++;
            TensorRef r;
            memset(&r, 0, sizeof(r));
            strncpy(r.name, key, sizeof(r.name) - 1);
            int got_dtype = 0, got_shape = 0, got_offs = 0;
            while (1) {
                p = skip_ws(p, end);
                if (p >= end) return -1;
                if (*p == '}') { p++; break; }
                char fk[64];
                p = parse_json_str(p, end, fk, sizeof(fk));
                if (!p) return -1;
                p = skip_ws(p, end);
                if (p >= end || *p != ':') return -1;
                p++;
                if (strcmp(fk, "dtype") == 0) {
                    char dt[32];
                    p = parse_json_str(p, end, dt, sizeof(dt));
                    if (!p) return -1;
                    if (strcmp(dt, "F16") == 0) r.is_f32 = 0;
                    else if (strcmp(dt, "F32") == 0) r.is_f32 = 1;
                    else {
                        fprintf(stderr, "action_heads: unsupported dtype '%s' for tensor '%s'\n", dt, r.name);
                        return -1;
                    }
                    got_dtype = 1;
                } else if (strcmp(fk, "shape") == 0) {
                    p = skip_ws(p, end);
                    if (p >= end || *p != '[') return -1;
                    p++;
                    r.ndim = 0;
                    while (1) {
                        p = skip_ws(p, end);
                        if (p >= end) return -1;
                        if (*p == ']') { p++; break; }
                        uint64_t dv = 0;
                        p = parse_json_u64(p, end, &dv);
                        if (!p) return -1;
                        if (r.ndim < 4) r.shape[r.ndim++] = (uint32_t)dv;
                        p = skip_ws(p, end);
                        if (p < end && *p == ',') p++;
                    }
                    got_shape = 1;
                } else if (strcmp(fk, "data_offsets") == 0) {
                    p = skip_ws(p, end);
                    if (p >= end || *p != '[') return -1;
                    p++;
                    p = parse_json_u64(p, end, &r.off_start);
                    if (!p) return -1;
                    p = skip_ws(p, end);
                    if (p >= end || *p != ',') return -1;
                    p++;
                    p = parse_json_u64(p, end, &r.off_end);
                    if (!p) return -1;
                    p = skip_ws(p, end);
                    if (p >= end || *p != ']') return -1;
                    p++;
                    got_offs = 1;
                } else {
                    p = skip_json_value(p, end);
                    if (!p) return -1;
                }
                p = skip_ws(p, end);
                if (p < end && *p == ',') p++;
            }
            if (!got_dtype || !got_shape || !got_offs || r.off_end < r.off_start || r.off_end > data_size) {
                fprintf(stderr, "action_heads: malformed tensor entry '%s'\n", r.name);
                return -1;
            }
            size_t elem_sz = r.is_f32 ? 4u : 2u;
            uint64_t numel = 1;
            for (uint32_t i = 0; i < r.ndim; i++) numel *= r.shape[i];
            if (numel * elem_sz != (r.off_end - r.off_start)) {
                fprintf(stderr, "action_heads: size mismatch for tensor '%s'\n", r.name);
                return -1;
            }
            if (count < max_refs) refs[count++] = r;
        }
        p = skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
    *out_count = count;
    return 0;
}

static int parse_head_config_json(const char *path, ActionHeadConfig *cfg) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > 1024 * 1024) { fclose(f); return -1; }
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return -1; }
    fclose(f);
    buf[sz] = '\0';

    const char *p = skip_ws(buf, buf + sz);
    const char *end = buf + sz;
    if (p >= end || *p != '{') { free(buf); return -1; }
    p++;
    while (1) {
        p = skip_ws(p, end);
        if (p >= end || *p == '}') break;
        char k[64];
        p = parse_json_str(p, end, k, sizeof(k));
        if (!p) break;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') break;
        p++;
        p = skip_ws(p, end);
        if (p < end && isdigit((unsigned char)*p)) {
            uint64_t v = 0;
            const char *ns = p;
            p = parse_json_u64(p, end, &v);
            if (!p) break;
            // Safely skip fractional/exponent parts (e.g. "dropout": 0.0) without breaking!
            int is_float = 0;
            if (p < end && (*p == '.' || *p == 'e' || *p == 'E')) {
                is_float = 1;
                p = skip_json_value(ns, end);
                if (!p) break;
            }
            if (!is_float) {
                if (strcmp(k, "d_model") == 0) cfg->d_model = (uint32_t)v;
                else if (strcmp(k, "pointer_dim") == 0) cfg->pointer_dim = (uint32_t)v;
                else if (strcmp(k, "pointer_num_heads") == 0) cfg->pointer_num_heads = (uint32_t)v;
                else if (strcmp(k, "subpatch_hidden") == 0) cfg->subpatch_hidden = (uint32_t)v;
                else if (strcmp(k, "present_hidden") == 0) cfg->present_hidden = (uint32_t)v;
                else if (strcmp(k, "patch_ptr_dim") == 0) cfg->patch_ptr_dim = (uint32_t)v;
                else if (strcmp(k, "motor_hist_dim") == 0) cfg->motor_hist_dim = (uint32_t)v;
                else if (strcmp(k, "num_hid_bits") == 0) cfg->num_hid_bits = (uint32_t)v;
                else if (strcmp(k, "num_type_slots") == 0) cfg->num_type_slots = (uint32_t)v;
                else if (strcmp(k, "num_transitions") == 0) cfg->num_transitions = (uint32_t)v;
                else if (strcmp(k, "num_patches_total") == 0) cfg->num_patches_total = (uint32_t)v;
                else if (strcmp(k, "chunk_k") == 0) cfg->chunk_k = (uint32_t)v;
            }
        } else {
            p = skip_json_value(p, end);
            if (!p) break;
        }
        p = skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
    free(buf);
    return 0;
}

static const TensorRef *find_tensor(const TensorRef *refs, size_t n, const char *name) {
    for (size_t i = 0; i < n; i++) {
        if (strcmp(refs[i].name, name) == 0) return &refs[i];
    }
    return NULL;
}

static const uint16_t *bind_f16_2d(const uint8_t *base, const TensorRef *refs, size_t n,
                                   const char *name, uint32_t exp0, uint32_t exp1)
{
    const TensorRef *t = find_tensor(refs, n, name);
    if (!t) { fprintf(stderr, "action_heads: missing tensor '%s'\n", name); return NULL; }
    if (t->is_f32) { fprintf(stderr, "action_heads: expected F16 for '%s'\n", name); return NULL; }
    if (t->ndim != 2 || t->shape[0] != exp0 || t->shape[1] != exp1) {
        fprintf(stderr, "action_heads: shape mismatch for '%s': got [%u,%u] expected [%u,%u]\n",
                name, t->shape[0], t->shape[1], exp0, exp1);
        return NULL;
    }
    return (const uint16_t *)(base + t->off_start);
}

static const float *bind_f32_1d(ActionHeads *ah, const uint8_t *base, const TensorRef *refs, size_t n,
                                const char *name, uint32_t exp0)
{
    const TensorRef *t = find_tensor(refs, n, name);
    if (!t) { fprintf(stderr, "action_heads: missing tensor '%s'\n", name); return NULL; }
    if (t->ndim != 1 || t->shape[0] != exp0) {
        fprintf(stderr, "action_heads: shape mismatch for '%s': got [%u] expected [%u]\n",
                name, t->shape[0], exp0);
        return NULL;
    }
    return decode_to_f32(ah, base, t);
}

static int bind_step_weights(ActionHeads *ah, const uint8_t *base, const TensorRef *refs, size_t n,
                             const char *prefix, StepWeights *sw, int required)
{
    char nm[128];
    const ActionHeadConfig *c = &ah->cfg;
    snprintf(nm, sizeof(nm), "%s.pointer.q_proj.weight", prefix);
    if (!find_tensor(refs, n, nm)) {
        if (required) { fprintf(stderr, "action_heads: missing '%s'\n", nm); return -1; }
        sw->present = 0;
        return 0;
    }
    sw->ptr_q_w = bind_f16_2d(base, refs, n, nm, c->pointer_dim, c->d_model);
    snprintf(nm, sizeof(nm), "%s.pointer.k_proj.weight", prefix);
    sw->ptr_k_w = bind_f16_2d(base, refs, n, nm, c->pointer_dim, c->d_model);
    if (c->pointer_num_heads > 1) {
        snprintf(nm, sizeof(nm), "%s.pointer.head_logits_weight", prefix);
        sw->head_logits_w = bind_f32_1d(ah, base, refs, n, nm, c->pointer_num_heads);
        if (!sw->head_logits_w) return -1;
        sw->head_weights_sm = alloc_aux(ah, c->pointer_num_heads);
        if (!sw->head_weights_sm) return -1;
        float mx = sw->head_logits_w[0];
        for (uint32_t h = 1; h < c->pointer_num_heads; h++) {
            if (sw->head_logits_w[h] > mx) mx = sw->head_logits_w[h];
        }
        float se = 0.0f;
        for (uint32_t h = 0; h < c->pointer_num_heads; h++) {
            float e = expf(sw->head_logits_w[h] - mx);
            sw->head_weights_sm[h] = e;
            se += e;
        }
        float inv_se = 1.0f / se;
        for (uint32_t h = 0; h < c->pointer_num_heads; h++) {
            sw->head_weights_sm[h] *= inv_se;
        }
    }
    snprintf(nm, sizeof(nm), "%s.pointer.subpatch_mlp.0.weight", prefix);
    sw->sub0_w  = bind_f16_2d(base, refs, n, nm, c->subpatch_hidden, c->d_model * 2u);
    snprintf(nm, sizeof(nm), "%s.pointer.subpatch_mlp.0.bias", prefix);
    sw->sub0_b  = bind_f32_1d(ah, base, refs, n, nm, c->subpatch_hidden);
    snprintf(nm, sizeof(nm), "%s.pointer.subpatch_mlp.2.weight", prefix);
    sw->sub2_w  = bind_f16_2d(base, refs, n, nm, 2u, c->subpatch_hidden);
    snprintf(nm, sizeof(nm), "%s.pointer.subpatch_mlp.2.bias", prefix);
    sw->sub2_b  = bind_f32_1d(ah, base, refs, n, nm, 2u);
    snprintf(nm, sizeof(nm), "%s.pointer.present_head.0.weight", prefix);
    if (find_tensor(refs, n, nm) && c->present_hidden > 0) {
        sw->pres0_w = bind_f16_2d(base, refs, n, nm, c->present_hidden, c->d_model * 2u);
        snprintf(nm, sizeof(nm), "%s.pointer.present_head.0.bias", prefix);
        sw->pres0_b = bind_f32_1d(ah, base, refs, n, nm, c->present_hidden);
        snprintf(nm, sizeof(nm), "%s.pointer.present_head.2.weight", prefix);
        sw->pres2_w = bind_f16_2d(base, refs, n, nm, 1u, c->present_hidden);
        snprintf(nm, sizeof(nm), "%s.pointer.present_head.2.bias", prefix);
        sw->pres2_b = bind_f32_1d(ah, base, refs, n, nm, 1u);
        if (!sw->pres0_w || !sw->pres0_b || !sw->pres2_w || !sw->pres2_b) return -1;
        sw->has_present_head = 1;
    }
    snprintf(nm, sizeof(nm), "%s.mouse_delta.0.weight", prefix);
    sw->md0_w   = bind_f16_2d(base, refs, n, nm, c->subpatch_hidden, c->d_model);
    snprintf(nm, sizeof(nm), "%s.mouse_delta.0.bias", prefix);
    sw->md0_b   = bind_f32_1d(ah, base, refs, n, nm, c->subpatch_hidden);
    snprintf(nm, sizeof(nm), "%s.mouse_delta.2.weight", prefix);
    sw->md2_w   = bind_f16_2d(base, refs, n, nm, 2u, c->subpatch_hidden);
    snprintf(nm, sizeof(nm), "%s.mouse_delta.2.bias", prefix);
    sw->md2_b   = bind_f32_1d(ah, base, refs, n, nm, 2u);
    snprintf(nm, sizeof(nm), "%s.hid_bitmask.weight", prefix);
    sw->hid_w   = bind_f16_2d(base, refs, n, nm, c->num_hid_bits, c->d_model);
    snprintf(nm, sizeof(nm), "%s.hid_bitmask.bias", prefix);
    sw->hid_b   = bind_f32_1d(ah, base, refs, n, nm, c->num_hid_bits);
    snprintf(nm, sizeof(nm), "%s.type_slot.weight", prefix);
    sw->slot_w  = bind_f16_2d(base, refs, n, nm, c->num_type_slots, c->d_model);
    snprintf(nm, sizeof(nm), "%s.type_slot.bias", prefix);
    sw->slot_b  = bind_f32_1d(ah, base, refs, n, nm, c->num_type_slots);
    snprintf(nm, sizeof(nm), "%s.state_transition.weight", prefix);
    sw->trans_w = bind_f16_2d(base, refs, n, nm, c->num_transitions, c->d_model);
    snprintf(nm, sizeof(nm), "%s.state_transition.bias", prefix);
    sw->trans_b = bind_f32_1d(ah, base, refs, n, nm, c->num_transitions);

    if (!sw->ptr_q_w || !sw->ptr_k_w || !sw->sub0_w || !sw->sub0_b || !sw->sub2_w || !sw->sub2_b ||
        !sw->md0_w || !sw->md0_b || !sw->md2_w || !sw->md2_b || !sw->hid_w || !sw->hid_b ||
        !sw->slot_w || !sw->slot_b || !sw->trans_w || !sw->trans_b) {
        return -1;
    }
    sw->present = 1;
    return 0;
}

static void *ah_worker_loop(void *arg);

ActionHeads *action_heads_load(const char *safetensors_path,
                               const char *head_config_json_path)
{
    FILE *f = fopen(safetensors_path, "rb");
    if (!f) { perror(safetensors_path); return NULL; }
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz < 8) { fclose(f); return NULL; }

    uint64_t hdr_len = 0;
    if (fread(&hdr_len, 8, 1, f) != 1) { fclose(f); return NULL; }
    if (8u + hdr_len > (uint64_t)fsz || hdr_len > 16u * 1024u * 1024u) {
        fprintf(stderr, "action_heads: invalid safetensors header length %llu\n", (unsigned long long)hdr_len);
        fclose(f);
        return NULL;
    }
    char *hdr = malloc((size_t)hdr_len + 1);
    if (!hdr || fread(hdr, 1, (size_t)hdr_len, f) != (size_t)hdr_len) {
        free(hdr); fclose(f); return NULL;
    }
    hdr[hdr_len] = '\0';

    uint64_t data_size = (uint64_t)fsz - (8u + hdr_len);
    TensorRef refs[64];
    size_t n_refs = 0;
    if (parse_safetensors_header(hdr, (size_t)hdr_len, data_size, refs, 64, &n_refs) != 0) {
        free(hdr); fclose(f); return NULL;
    }
    free(hdr);

    ActionHeads *ah = calloc(1, sizeof(ActionHeads));
    if (!ah) { fclose(f); return NULL; }

    // Read contiguous tensor payload into 64-byte aligned buffer
    size_t alloc_sz = (size_t)((data_size + 63u) & ~63ULL);
    if (posix_memalign((void **)&ah->raw_data, 64, alloc_sz ? alloc_sz : 64) != 0) {
        fclose(f); free(ah); return NULL;
    }
    ah->raw_size = (size_t)data_size;
    if (data_size > 0 && fread(ah->raw_data, 1, (size_t)data_size, f) != (size_t)data_size) {
        fclose(f); action_heads_destroy(ah); return NULL;
    }
    fclose(f);

    if (head_config_json_path && head_config_json_path[0] != '\0') {
        if (parse_head_config_json(head_config_json_path, &ah->cfg) != 0) {
            fprintf(stderr, "action_heads: failed to parse head_config '%s'\n", head_config_json_path);
            action_heads_destroy(ah);
            return NULL;
        }
    }
    // Fill any omitted config fields from tensor shapes
    const TensorRef *t;
    if (ah->cfg.d_model == 0 && (t = find_tensor(refs, n_refs, "head_step1.pointer.q_proj.weight")))
        ah->cfg.d_model = t->shape[1];
    if (ah->cfg.pointer_dim == 0 && (t = find_tensor(refs, n_refs, "head_step1.pointer.q_proj.weight")))
        ah->cfg.pointer_dim = t->shape[0];
    if (ah->cfg.subpatch_hidden == 0 && (t = find_tensor(refs, n_refs, "head_step1.mouse_delta.0.weight")))
        ah->cfg.subpatch_hidden = t->shape[0];
    if (ah->cfg.motor_hist_dim == 0 && (t = find_tensor(refs, n_refs, "motor_hist_enc.net.0.weight")))
        ah->cfg.motor_hist_dim = t->shape[1];
    if (ah->cfg.num_hid_bits == 0 && (t = find_tensor(refs, n_refs, "head_step1.hid_bitmask.weight")))
        ah->cfg.num_hid_bits = t->shape[0];
    if (ah->cfg.num_type_slots == 0 && (t = find_tensor(refs, n_refs, "head_step1.type_slot.weight")))
        ah->cfg.num_type_slots = t->shape[0];
    if (ah->cfg.num_transitions == 0 && (t = find_tensor(refs, n_refs, "head_step1.state_transition.weight")))
        ah->cfg.num_transitions = t->shape[0];
    if (ah->cfg.num_patches_total == 0) ah->cfg.num_patches_total = 208;
    if (ah->cfg.pointer_num_heads == 0) {
        if ((t = find_tensor(refs, n_refs, "head_step1.pointer.head_logits_weight")) && t->ndim == 1)
            ah->cfg.pointer_num_heads = t->shape[0];
        else
            ah->cfg.pointer_num_heads = 1;
    }
    if (ah->cfg.present_hidden == 0 && (t = find_tensor(refs, n_refs, "head_step1.pointer.present_head.0.weight")) && t->ndim == 2)
        ah->cfg.present_hidden = t->shape[0];
    if (ah->cfg.chunk_k == 0) ah->cfg.chunk_k = find_tensor(refs, n_refs, "head_step2.pointer.q_proj.weight") ? 2u : 1u;

    const ActionHeadConfig *c = &ah->cfg;
    if (c->d_model == 0 || c->pointer_dim == 0 || c->subpatch_hidden == 0 ||
        c->pointer_num_heads == 0 || c->pointer_num_heads > 32 || (c->pointer_dim % c->pointer_num_heads) != 0 ||
        c->num_hid_bits > ACTION_MAX_HID_BITS || c->num_type_slots > ACTION_MAX_TYPE_SLOTS ||
        c->num_transitions > ACTION_MAX_TRANSITIONS) {
        fprintf(stderr, "action_heads: invalid config dims (d=%u ptr=%u nh=%u sub=%u)\n",
                c->d_model, c->pointer_dim, c->pointer_num_heads, c->subpatch_hidden);
        action_heads_destroy(ah);
        return NULL;
    }

    // Allocate aux F32 buffer for biases, LayerNorm params, head_logits_weight, present_head biases
    ah->aux_cap = (size_t)c->d_model * 6u + (size_t)c->subpatch_hidden * 6u +
                  (size_t)c->present_hidden * 4u + (size_t)c->pointer_num_heads * 8u + 256u;
    if (posix_memalign((void **)&ah->aux_arena, 64, ah->aux_cap * sizeof(float)) != 0) {
        action_heads_destroy(ah);
        return NULL;
    }

    // Bind motor_hist_enc (optional only if not present, normally always present)
    if (find_tensor(refs, n_refs, "motor_hist_enc.net.0.weight")) {
        ah->mh0_w = bind_f16_2d(ah->raw_data, refs, n_refs, "motor_hist_enc.net.0.weight", c->d_model, c->motor_hist_dim);
        ah->mh0_b = bind_f32_1d(ah, ah->raw_data, refs, n_refs, "motor_hist_enc.net.0.bias", c->d_model);
        ah->mh2_w = bind_f32_1d(ah, ah->raw_data, refs, n_refs, "motor_hist_enc.net.2.weight", c->d_model);
        ah->mh2_b = bind_f32_1d(ah, ah->raw_data, refs, n_refs, "motor_hist_enc.net.2.bias", c->d_model);
        ah->mh3_w = bind_f16_2d(ah->raw_data, refs, n_refs, "motor_hist_enc.net.3.weight", c->d_model, c->d_model);
        ah->mh3_b = bind_f32_1d(ah, ah->raw_data, refs, n_refs, "motor_hist_enc.net.3.bias", c->d_model);
        if (!ah->mh0_w || !ah->mh0_b || !ah->mh2_w || !ah->mh2_b || !ah->mh3_w || !ah->mh3_b) {
            action_heads_destroy(ah);
            return NULL;
        }
    }

    if (bind_step_weights(ah, ah->raw_data, refs, n_refs, "head_step1", &ah->step1, 1) != 0) {
        action_heads_destroy(ah);
        return NULL;
    }
    if (bind_step_weights(ah, ah->raw_data, refs, n_refs, "head_step2", &ah->step2, 0) != 0) {
        action_heads_destroy(ah);
        return NULL;
    }

    size_t pres_h_sz = (size_t)(c->present_hidden > 0 ? c->present_hidden : 1u);
    if (posix_memalign((void **)&ah->scr_q, 64, (size_t)c->pointer_dim * sizeof(float)) != 0 ||
        posix_memalign((void **)&ah->scr_q_scaled, 64, (size_t)c->pointer_dim * sizeof(float)) != 0 ||
        posix_memalign((void **)&ah->scr_k, 64, (size_t)ACTION_MAX_PATCHES_CAP * c->pointer_dim * sizeof(float)) != 0 ||
        posix_memalign((void **)&ah->scr_attended, 64, (size_t)c->d_model * sizeof(float)) != 0 ||
        posix_memalign((void **)&ah->scr_sub_in, 64, (size_t)c->d_model * 2u * sizeof(float)) != 0 ||
        posix_memalign((void **)&ah->scr_sub_h, 64, (size_t)c->subpatch_hidden * sizeof(float)) != 0 ||
        posix_memalign((void **)&ah->scr_pres_h, 64, pres_h_sz * sizeof(float)) != 0 ||
        posix_memalign((void **)&ah->scr_md_h, 64, (size_t)c->subpatch_hidden * sizeof(float)) != 0 ||
        posix_memalign((void **)&ah->scr_mh_h, 64, (size_t)c->d_model * sizeof(float)) != 0) {
        action_heads_destroy(ah);
        return NULL;
    }
    // Initialize lightweight persistent worker pool (default 4, override via ACTION_HEADS_THREADS)
    typedef struct WorkerArgLocal { ActionHeads *ah; uint32_t tid; } WorkerArgLocal;
    uint32_t nt = 4;
    const char *env_t = getenv("ACTION_HEADS_THREADS");
    if (env_t && env_t[0] != '\0') {
        int v = atoi(env_t);
        if (v < 1) v = 1;
        if (v > AH_MAX_THREADS) v = AH_MAX_THREADS;
        nt = (uint32_t)v;
    }
    ah->n_threads = nt;
    if (nt > 1) {
        pthread_mutex_init(&ah->sleep_mu, NULL);
        pthread_cond_init(&ah->sleep_cv, NULL);
        atomic_init(&ah->job_gen, 0);
        atomic_init(&ah->done_count, 0);
        atomic_init(&ah->stop_flag, 0);
        atomic_init(&ah->sleeping_count, 0);
        for (uint32_t t = 1; t < nt; t++) {
            WorkerArgLocal *wa = malloc(sizeof(WorkerArgLocal));
            wa->ah = ah;
            wa->tid = t;
            ah->worker_args[t] = wa;
            if (pthread_create(&ah->workers[t], NULL, ah_worker_loop, wa) != 0) {
                ah->n_threads = t;
                free(wa);
                ah->worker_args[t] = NULL;
                break;
            }
        }
    }
    return ah;
}

typedef struct WorkerArg {
    ActionHeads *ah;
    uint32_t tid;
} WorkerArg;
#define AH_WORKER_ARG_IN_STRUCT 1

static void *ah_worker_loop(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    ActionHeads *ah = wa->ah;
    uint32_t tid = wa->tid;
    uint32_t seen_gen = 0;
    while (1) {
        // Short spin for ~20us wake latency during active 60 Hz ticks, then sleep cleanly (0% idle CPU)
        uint32_t spins = 0;
        while (atomic_load_explicit(&ah->job_gen, memory_order_acquire) == seen_gen) {
            if (atomic_load_explicit(&ah->stop_flag, memory_order_acquire)) return NULL;
            if (++spins > 20000) {
                pthread_mutex_lock(&ah->sleep_mu);
                atomic_fetch_add_explicit(&ah->sleeping_count, 1, memory_order_relaxed);
                while (atomic_load_explicit(&ah->job_gen, memory_order_acquire) == seen_gen &&
                       !atomic_load_explicit(&ah->stop_flag, memory_order_acquire)) {
                    pthread_cond_wait(&ah->sleep_cv, &ah->sleep_mu);
                }
                atomic_fetch_sub_explicit(&ah->sleeping_count, 1, memory_order_relaxed);
                pthread_mutex_unlock(&ah->sleep_mu);
                spins = 0;
            } else {
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            }
        }
        if (atomic_load_explicit(&ah->stop_flag, memory_order_acquire)) return NULL;
        seen_gen = atomic_load_explicit(&ah->job_gen, memory_order_acquire);
        ah_job_fn fn = ah->job_fn;
        void *ctx = ah->job_ctx;
        if (fn) fn(ctx, tid, ah->n_threads);
        atomic_fetch_add_explicit(&ah->done_count, 1, memory_order_release);
    }
    return NULL;
}

static void ah_parallel_run(ActionHeads *ah, ah_job_fn fn, void *ctx) {
    if (ah->n_threads <= 1) {
        fn(ctx, 0, 1);
        return;
    }
    ah->job_fn = fn;
    ah->job_ctx = ctx;
    atomic_store_explicit(&ah->done_count, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&ah->job_gen, 1, memory_order_release);
    if (atomic_load_explicit(&ah->sleeping_count, memory_order_acquire) > 0) {
        pthread_mutex_lock(&ah->sleep_mu);
        pthread_cond_broadcast(&ah->sleep_cv);
        pthread_mutex_unlock(&ah->sleep_mu);
    }
    fn(ctx, 0, ah->n_threads);
    uint32_t target = ah->n_threads - 1;
    while (atomic_load_explicit(&ah->done_count, memory_order_acquire) < target) {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
    }
}

void action_heads_destroy(ActionHeads *ah) {
    if (!ah) return;
    if (ah->n_threads > 1) {
        pthread_mutex_lock(&ah->sleep_mu);
        atomic_store_explicit(&ah->stop_flag, 1, memory_order_release);
        pthread_cond_broadcast(&ah->sleep_cv);
        pthread_mutex_unlock(&ah->sleep_mu);
        for (uint32_t t = 1; t < ah->n_threads; t++) {
            if (ah->workers[t]) pthread_join(ah->workers[t], NULL);
            free(ah->worker_args[t]);
        }
        pthread_cond_destroy(&ah->sleep_cv);
        pthread_mutex_destroy(&ah->sleep_mu);
    }
    free(ah->raw_data);
    free(ah->aux_arena);
    free(ah->scr_q);
    free(ah->scr_q_scaled);
    free(ah->scr_k);
    free(ah->scr_attended);
    free(ah->scr_sub_in);
    free(ah->scr_sub_h);
    free(ah->scr_pres_h);
    free(ah->scr_md_h);
    free(ah->scr_mh_h);
    free(ah);
}

const ActionHeadConfig *action_heads_config(const ActionHeads *ah) {
    return ah ? &ah->cfg : NULL;
}

int action_heads_has_step2(const ActionHeads *ah) {
    return ah ? ah->step2.present : 0;
}

// ---------- Fast AVX-512 FP16-weight -> FP32-acc GEMV / GEMM kernels ----------

#if AH_USE_AVX512
static inline float hsum512(__m512 v) {
    return _mm512_reduce_add_ps(v);
}
#endif

// y[out_dim] = W_f16[out_dim, in_dim] * x[in_dim] + (bias ? bias[out_dim] : 0)
// Processes 4 output rows simultaneously when possible for maximum ILP on Zen 5!
static void linear_f16_vec(const uint16_t *w, const float *bias, const float *x,
                           uint32_t out_dim, uint32_t in_dim, float *y)
{
    uint32_t o = 0;
#if AH_USE_AVX512
    for (; o + 4 <= out_dim; o += 4) {
        const uint16_t *w0 = w + (size_t)(o + 0) * in_dim;
        const uint16_t *w1 = w + (size_t)(o + 1) * in_dim;
        const uint16_t *w2 = w + (size_t)(o + 2) * in_dim;
        const uint16_t *w3 = w + (size_t)(o + 3) * in_dim;
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();
        uint32_t k = 0;
        for (; k + 16 <= in_dim; k += 16) {
            __m512 xv = _mm512_loadu_ps(x + k);
            __m512 v0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(w0 + k)));
            __m512 v1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(w1 + k)));
            __m512 v2 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(w2 + k)));
            __m512 v3 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(w3 + k)));
            a0 = _mm512_fmadd_ps(v0, xv, a0);
            a1 = _mm512_fmadd_ps(v1, xv, a1);
            a2 = _mm512_fmadd_ps(v2, xv, a2);
            a3 = _mm512_fmadd_ps(v3, xv, a3);
        }
        float s0 = hsum512(a0), s1 = hsum512(a1), s2 = hsum512(a2), s3 = hsum512(a3);
        for (; k < in_dim; k++) {
            float xv = x[k];
            s0 += fp16_to_fp32_scalar(w0[k]) * xv;
            s1 += fp16_to_fp32_scalar(w1[k]) * xv;
            s2 += fp16_to_fp32_scalar(w2[k]) * xv;
            s3 += fp16_to_fp32_scalar(w3[k]) * xv;
        }
        if (bias) {
            s0 += bias[o + 0]; s1 += bias[o + 1]; s2 += bias[o + 2]; s3 += bias[o + 3];
        }
        y[o + 0] = s0; y[o + 1] = s1; y[o + 2] = s2; y[o + 3] = s3;
    }
#endif
    for (; o < out_dim; o++) {
        const uint16_t *wr = w + (size_t)o * in_dim;
        uint32_t k = 0;
        float s = 0.0f;
#if AH_USE_AVX512
        __m512 acc = _mm512_setzero_ps();
        for (; k + 16 <= in_dim; k += 16) {
            __m512 xv = _mm512_loadu_ps(x + k);
            __m512 wv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(wr + k)));
            acc = _mm512_fmadd_ps(wv, xv, acc);
        }
        s = hsum512(acc);
#endif
        for (; k < in_dim; k++) s += fp16_to_fp32_scalar(wr[k]) * x[k];
        if (bias) s += bias[o];
        y[o] = s;
    }
}

// K[M, out_dim] = X[M, in_dim] * W_f16[out_dim, in_dim]^T
// L2-blocked (M_BLK=32, N_BLK=64) + 4x4 (M x N) AVX-512 register tile:
// 16 ZMM accumulators, each W_f16 decoded ONCE per 4 M-rows, each X vector reused across 4 N-rows.
// For d=2048: W_BLK (64x2048x2 = 256 KiB) + X_BLK (32x2048x4 = 256 KiB) fit in Zen 5's 1 MiB L2!
static void linear_f16_vec_range(const uint16_t *w, const float *bias, const float *x,
                                 uint32_t o0, uint32_t o1, uint32_t in_dim, float *y);

static void linear_f16_mat_rhs_t(const uint16_t *w, const float *x,
                                 uint32_t m_rows, uint32_t out_dim, uint32_t in_dim,
                                 float *y)
{
#if AH_USE_AVX512
    const uint32_t m_blk = 32u;
    const uint32_t n_blk = 64u;
    for (uint32_t mb = 0; mb < m_rows; mb += m_blk) {
        uint32_t m_end = mb + m_blk;
        if (m_end > m_rows) m_end = m_rows;
        for (uint32_t nb = 0; nb < out_dim; nb += n_blk) {
            uint32_t n_end = nb + n_blk;
            if (n_end > out_dim) n_end = out_dim;
            uint32_t m = mb;
            for (; m + 4 <= m_end; m += 4) {
                const float *x0 = x + (size_t)(m + 0) * in_dim;
                const float *x1 = x + (size_t)(m + 1) * in_dim;
                const float *x2 = x + (size_t)(m + 2) * in_dim;
                const float *x3 = x + (size_t)(m + 3) * in_dim;
                uint32_t o = nb;
                for (; o + 4 <= n_end; o += 4) {
                    const uint16_t *w0 = w + (size_t)(o + 0) * in_dim;
                    const uint16_t *w1 = w + (size_t)(o + 1) * in_dim;
                    const uint16_t *w2 = w + (size_t)(o + 2) * in_dim;
                    const uint16_t *w3 = w + (size_t)(o + 3) * in_dim;
                    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
                    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
                    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps();
                    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps();
                    uint32_t k = 0;
                    for (; k + 16 <= in_dim; k += 16) {
                        __m512 xv0 = _mm512_loadu_ps(x0 + k);
                        __m512 xv1 = _mm512_loadu_ps(x1 + k);
                        __m512 xv2 = _mm512_loadu_ps(x2 + k);
                        __m512 xv3 = _mm512_loadu_ps(x3 + k);

                        __m512 wv0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(w0 + k)));
                        c00 = _mm512_fmadd_ps(xv0, wv0, c00);
                        c10 = _mm512_fmadd_ps(xv1, wv0, c10);
                        c20 = _mm512_fmadd_ps(xv2, wv0, c20);
                        c30 = _mm512_fmadd_ps(xv3, wv0, c30);

                        __m512 wv1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(w1 + k)));
                        c01 = _mm512_fmadd_ps(xv0, wv1, c01);
                        c11 = _mm512_fmadd_ps(xv1, wv1, c11);
                        c21 = _mm512_fmadd_ps(xv2, wv1, c21);
                        c31 = _mm512_fmadd_ps(xv3, wv1, c31);

                        __m512 wv2 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(w2 + k)));
                        c02 = _mm512_fmadd_ps(xv0, wv2, c02);
                        c12 = _mm512_fmadd_ps(xv1, wv2, c12);
                        c22 = _mm512_fmadd_ps(xv2, wv2, c22);
                        c32 = _mm512_fmadd_ps(xv3, wv2, c32);

                        __m512 wv3 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(w3 + k)));
                        c03 = _mm512_fmadd_ps(xv0, wv3, c03);
                        c13 = _mm512_fmadd_ps(xv1, wv3, c13);
                        c23 = _mm512_fmadd_ps(xv2, wv3, c23);
                        c33 = _mm512_fmadd_ps(xv3, wv3, c33);
                    }
                    float s00 = hsum512(c00), s01 = hsum512(c01), s02 = hsum512(c02), s03 = hsum512(c03);
                    float s10 = hsum512(c10), s11 = hsum512(c11), s12 = hsum512(c12), s13 = hsum512(c13);
                    float s20 = hsum512(c20), s21 = hsum512(c21), s22 = hsum512(c22), s23 = hsum512(c23);
                    float s30 = hsum512(c30), s31 = hsum512(c31), s32 = hsum512(c32), s33 = hsum512(c33);
                    for (; k < in_dim; k++) {
                        float wf0 = fp16_to_fp32_scalar(w0[k]), wf1 = fp16_to_fp32_scalar(w1[k]);
                        float wf2 = fp16_to_fp32_scalar(w2[k]), wf3 = fp16_to_fp32_scalar(w3[k]);
                        s00 += x0[k]*wf0; s01 += x0[k]*wf1; s02 += x0[k]*wf2; s03 += x0[k]*wf3;
                        s10 += x1[k]*wf0; s11 += x1[k]*wf1; s12 += x1[k]*wf2; s13 += x1[k]*wf3;
                        s20 += x2[k]*wf0; s21 += x2[k]*wf1; s22 += x2[k]*wf2; s23 += x2[k]*wf3;
                        s30 += x3[k]*wf0; s31 += x3[k]*wf1; s32 += x3[k]*wf2; s33 += x3[k]*wf3;
                    }
                    float *y0 = y + (size_t)(m + 0) * out_dim + o;
                    float *y1 = y + (size_t)(m + 1) * out_dim + o;
                    float *y2 = y + (size_t)(m + 2) * out_dim + o;
                    float *y3 = y + (size_t)(m + 3) * out_dim + o;
                    y0[0] = s00; y0[1] = s01; y0[2] = s02; y0[3] = s03;
                    y1[0] = s10; y1[1] = s11; y1[2] = s12; y1[3] = s13;
                    y2[0] = s20; y2[1] = s21; y2[2] = s22; y2[3] = s23;
                    y3[0] = s30; y3[1] = s31; y3[2] = s32; y3[3] = s33;
                }
                for (; o < n_end; o++) {
                    const uint16_t *wr = w + (size_t)o * in_dim;
                    __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps(), c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
                    uint32_t k = 0;
                    for (; k + 16 <= in_dim; k += 16) {
                        __m512 wv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(wr + k)));
                        c0 = _mm512_fmadd_ps(_mm512_loadu_ps(x0 + k), wv, c0);
                        c1 = _mm512_fmadd_ps(_mm512_loadu_ps(x1 + k), wv, c1);
                        c2 = _mm512_fmadd_ps(_mm512_loadu_ps(x2 + k), wv, c2);
                        c3 = _mm512_fmadd_ps(_mm512_loadu_ps(x3 + k), wv, c3);
                    }
                    float s0 = hsum512(c0), s1 = hsum512(c1), s2 = hsum512(c2), s3 = hsum512(c3);
                    for (; k < in_dim; k++) {
                        float wf = fp16_to_fp32_scalar(wr[k]);
                        s0 += x0[k]*wf; s1 += x1[k]*wf; s2 += x2[k]*wf; s3 += x3[k]*wf;
                    }
                    y[(size_t)(m + 0) * out_dim + o] = s0;
                    y[(size_t)(m + 1) * out_dim + o] = s1;
                    y[(size_t)(m + 2) * out_dim + o] = s2;
                    y[(size_t)(m + 3) * out_dim + o] = s3;
                }
            }
            for (; m < m_end; m++) {
                linear_f16_vec_range(w, NULL, x + (size_t)m * in_dim, nb, n_end, in_dim, y + (size_t)m * out_dim);
            }
        }
    }
#else
    for (uint32_t m = 0; m < m_rows; m++) {
        linear_f16_vec(w, NULL, x + (size_t)m * in_dim, out_dim, in_dim, y + (size_t)m * out_dim);
    }
#endif
}

// ---------- Public API ----------

void action_heads_build_motor_vec(float prev_x_norm,
                                  float prev_y_norm,
                                  float prev_dx_norm,
                                  float prev_dy_norm,
                                  float prev_px_changed_norm,
                                  uint16_t prev_hid_mask,
                                  float checklist_cursor_norm,
                                  int is_keyframe,
                                  float *out_vec)
{
    out_vec[0] = prev_x_norm;
    out_vec[1] = prev_y_norm;
    out_vec[2] = prev_dx_norm;
    out_vec[3] = prev_dy_norm;
    out_vec[4] = prev_px_changed_norm;
    for (int i = 0; i < ACTION_MAX_HID_BITS; i++) {
        out_vec[5 + i] = (prev_hid_mask & (1u << i)) ? 1.0f : 0.0f;
    }
    out_vec[21] = checklist_cursor_norm;
    out_vec[22] = is_keyframe ? 1.0f : 0.0f;
}

static void linear_f16_vec_range(const uint16_t *w, const float *bias, const float *x,
                                 uint32_t o0, uint32_t o1, uint32_t in_dim, float *y)
{
    if (o0 >= o1) return;
    linear_f16_vec(w + (size_t)o0 * in_dim, bias ? (bias + o0) : NULL, x, o1 - o0, in_dim, y + o0);
}

static inline void split_range_align4(uint32_t total, uint32_t tid, uint32_t nt, uint32_t *o0, uint32_t *o1) {
    uint32_t units = (total + 3u) / 4u;
    uint32_t per = (units + nt - 1u) / nt;
    uint32_t s = tid * per * 4u;
    uint32_t e = s + per * 4u;
    if (s > total) s = total;
    if (e > total) e = total;
    *o0 = s;
    *o1 = e;
}

typedef struct Mh3Job {
    const uint16_t *w;
    const float *b;
    const float *x;
    uint32_t d;
    float *y;
} Mh3Job;

static void mh3_job_fn(void *ctx, uint32_t tid, uint32_t nt) {
    Mh3Job *j = (Mh3Job *)ctx;
    uint32_t o0, o1;
    split_range_align4(j->d, tid, nt, &o0, &o1);
    linear_f16_vec_range(j->w, j->b, j->x, o0, o1, j->d, j->y);
}

typedef struct StepJob1 {
    const StepWeights *sw;
    const float *act_h;
    const float *patches;
    uint32_t n_patches, d, pd, sh;
    const uint32_t num_hid, num_slot, num_tr;
    float *scr_q, *scr_k, *scr_md_h;
    float *hid_logits, *slot_logits, *tr_logits;
} StepJob1;

static void step_job1_fn(void *ctx, uint32_t tid, uint32_t nt) {
    StepJob1 *j = (StepJob1 *)ctx;
    // Split q_proj (pd) and md0 (sh) and linear heads? Parallelize M-strips of k_proj across all threads!
    uint32_t m0, m1;
    split_range_align4(j->n_patches, tid, nt, &m0, &m1);
    if (m0 < m1) {
        linear_f16_mat_rhs_t(j->sw->ptr_k_w, j->patches + (size_t)m0 * j->d,
                             m1 - m0, j->pd, j->d, j->scr_k + (size_t)m0 * j->pd);
    }
    // Also parallelize q_proj and md0 across threads (all read-only act_h!)
    uint32_t qo0, qo1;
    split_range_align4(j->pd, tid, nt, &qo0, &qo1);
    linear_f16_vec_range(j->sw->ptr_q_w, NULL, j->act_h, qo0, qo1, j->d, j->scr_q);

    uint32_t mo0, mo1;
    split_range_align4(j->sh, tid, nt, &mo0, &mo1);
    linear_f16_vec_range(j->sw->md0_w, j->sw->md0_b, j->act_h, mo0, mo1, j->d, j->scr_md_h);

    if (tid == 0) {
        linear_f16_vec(j->sw->hid_w, j->sw->hid_b, j->act_h, j->num_hid, j->d, j->hid_logits);
        linear_f16_vec(j->sw->slot_w, j->sw->slot_b, j->act_h, j->num_slot, j->d, j->slot_logits);
        linear_f16_vec(j->sw->trans_w, j->sw->trans_b, j->act_h, j->num_tr, j->d, j->tr_logits);
    }
}

typedef struct StepJob2 {
    const StepWeights *sw;
    const float *sub_in;
    uint32_t d2, sh, ph;
    float *sub_h;
    float *pres_h;
} StepJob2;

static void step_job2_fn(void *ctx, uint32_t tid, uint32_t nt) {
    StepJob2 *j = (StepJob2 *)ctx;
    uint32_t o0, o1;
    split_range_align4(j->sh, tid, nt, &o0, &o1);
    linear_f16_vec_range(j->sw->sub0_w, j->sw->sub0_b, j->sub_in, o0, o1, j->d2, j->sub_h);
    if (j->sw->has_present_head && j->ph > 0) {
        uint32_t p0, p1;
        split_range_align4(j->ph, tid, nt, &p0, &p1);
        linear_f16_vec_range(j->sw->pres0_w, j->sw->pres0_b, j->sub_in, p0, p1, j->d2, j->pres_h);
    }
}

int action_heads_motor_encode(ActionHeads *ah,
                              const float *motor_hist,
                              float *out_d_model,
                              double *out_ms)
{
    if (!ah || !ah->mh0_w || !motor_hist || !out_d_model) return -1;
    const uint32_t d = ah->cfg.d_model;
    const uint32_t in_d = ah->cfg.motor_hist_dim;
    double t0 = now_ms();

    // 1. Linear(in_d, d) + SiLU
    linear_f16_vec(ah->mh0_w, ah->mh0_b, motor_hist, d, in_d, ah->scr_mh_h);
    double sum = 0.0;
    for (uint32_t i = 0; i < d; i++) {
        float v = silu_f(ah->scr_mh_h[i]);
        ah->scr_mh_h[i] = v;
        sum += (double)v;
    }
    // 2. LayerNorm(d, eps=1e-5) matching PyTorch nn.LayerNorm default
    double mean = sum / (double)d;
    double var = 0.0;
    for (uint32_t i = 0; i < d; i++) {
        double dv = (double)ah->scr_mh_h[i] - mean;
        var += dv * dv;
    }
    float inv_std = 1.0f / sqrtf((float)(var / (double)d) + 1e-5f);
    for (uint32_t i = 0; i < d; i++) {
        float norm = (ah->scr_mh_h[i] - (float)mean) * inv_std;
        ah->scr_mh_h[i] = norm * ah->mh2_w[i] + ah->mh2_b[i];
    }
    // 3. Linear(d, d) (parallelized across worker pool!)
    Mh3Job mj = { ah->mh3_w, ah->mh3_b, ah->scr_mh_h, d, out_d_model };
    ah_parallel_run(ah, mh3_job_fn, &mj);

    if (out_ms) *out_ms = now_ms() - t0;
    return 0;
}

static int forward_step_impl(ActionHeads *ah,
                             const StepWeights *sw,
                             const float *act_hidden,
                             const float *patch_tokens,
                             uint32_t n_patches,
                             const uint8_t *patch_mask,
                             uint32_t grid_w,
                             uint32_t grid_h,
                             ActionHeadOutput *out,
                             double *out_ms)
{
    if (!ah || !sw || !sw->present || !act_hidden || !patch_tokens || !out) return -1;
    if (n_patches == 0 || n_patches > ACTION_MAX_PATCHES_CAP) return -1;
    const ActionHeadConfig *c = &ah->cfg;
    const uint32_t d = c->d_model;
    const uint32_t pd = c->pointer_dim;
    const uint32_t sh = c->subpatch_hidden;

    double t0 = now_ms();
    out->n_patches = n_patches;

    // Parallel stage 1: k_proj + q_proj + mouse_delta.0 + hid/slot/transition!
    StepJob1 j1 = {
        sw, act_hidden, patch_tokens, n_patches, d, pd, sh,
        c->num_hid_bits, c->num_type_slots, c->num_transitions,
        ah->scr_q, ah->scr_k, ah->scr_md_h,
        out->hid_logits, out->type_slot_logits, out->transition_logits
    };
    ah_parallel_run(ah, step_job1_fn, &j1);

    // 3. logits = sum_h softmax(head_logits_weight)[h] * (q[h] . k[m,h]) / sqrt(head_dim) (+ mask -1e4)
    // Pre-scaling q[h] by (scale * w_h) yields exact mathematical parity with a single contiguous dot product!
    const uint32_t nh = c->pointer_num_heads ? c->pointer_num_heads : 1u;
    const uint32_t hd = pd / nh;
    const float scale = 1.0f / sqrtf((float)hd);
    if (nh == 1u) {
        for (uint32_t k = 0; k < pd; k++) ah->scr_q_scaled[k] = ah->scr_q[k] * scale;
    } else {
        for (uint32_t h = 0; h < nh; h++) {
            float ws = scale * sw->head_weights_sm[h];
            uint32_t base = h * hd;
            for (uint32_t k = 0; k < hd; k++) ah->scr_q_scaled[base + k] = ah->scr_q[base + k] * ws;
        }
    }
    float max_logit = -1e30f;
    for (uint32_t m = 0; m < n_patches; m++) {
        const float *km = ah->scr_k + (size_t)m * pd;
        float dot = 0.0f;
#if AH_USE_AVX512
        __m512 acc = _mm512_setzero_ps();
        uint32_t k = 0;
        for (; k + 16 <= pd; k += 16) {
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(ah->scr_q_scaled + k), _mm512_loadu_ps(km + k), acc);
        }
        dot = hsum512(acc);
        for (; k < pd; k++) dot += ah->scr_q_scaled[k] * km[k];
#else
        for (uint32_t k = 0; k < pd; k++) dot += ah->scr_q_scaled[k] * km[k];
#endif
        float lg = dot;
        if (patch_mask && !patch_mask[m]) lg = -1e4f;
        out->pointer_logits[m] = lg;
        if (lg > max_logit) max_logit = lg;
    }

    // 4. softmax(logits)
    float sum_exp = 0.0f;
    uint32_t best_idx = 0;
    float best_p = -1.0f;
    for (uint32_t m = 0; m < n_patches; m++) {
        float e = expf(out->pointer_logits[m] - max_logit);
        out->pointer_attn[m] = e;
        sum_exp += e;
    }
    float inv_sum = 1.0f / sum_exp;
    for (uint32_t m = 0; m < n_patches; m++) {
        float p = out->pointer_attn[m] * inv_sum;
        out->pointer_attn[m] = p;
        if (p > best_p) { best_p = p; best_idx = m; }
    }
    out->pointer_idx = best_idx;
    out->pointer_conf = best_p;

    // 5. attended = sum_m attn[m] * patch_tokens[m] [d]
    memset(ah->scr_attended, 0, (size_t)d * sizeof(float));
    for (uint32_t m = 0; m < n_patches; m++) {
        float a = out->pointer_attn[m];
        const float *pm = patch_tokens + (size_t)m * d;
#if AH_USE_AVX512
        __m512 av = _mm512_set1_ps(a);
        uint32_t k = 0;
        for (; k + 16 <= d; k += 16) {
            __m512 cur = _mm512_loadu_ps(ah->scr_attended + k);
            _mm512_storeu_ps(ah->scr_attended + k, _mm512_fmadd_ps(av, _mm512_loadu_ps(pm + k), cur));
        }
        for (; k < d; k++) ah->scr_attended[k] += a * pm[k];
#else
        for (uint32_t k = 0; k < d; k++) ah->scr_attended[k] += a * pm[k];
#endif
    }

    // 6. Parallel stage 2: sub_in = cat(act_hidden, attended) -> subpatch_mlp.0 (+ optional present_head.0 fused!)
    memcpy(ah->scr_sub_in, act_hidden, (size_t)d * sizeof(float));
    memcpy(ah->scr_sub_in + d, ah->scr_attended, (size_t)d * sizeof(float));
    StepJob2 j2 = { sw, ah->scr_sub_in, d * 2u, sh, c->present_hidden, ah->scr_sub_h, ah->scr_pres_h };
    ah_parallel_run(ah, step_job2_fn, &j2);
    for (uint32_t i = 0; i < sh; i++) ah->scr_sub_h[i] = silu_f(ah->scr_sub_h[i]);
    float sub_raw[2];
    linear_f16_vec(sw->sub2_w, sw->sub2_b, ah->scr_sub_h, 2u, sh, sub_raw);
    out->subpatch_xy[0] = sigmoid_f(sub_raw[0]);
    out->subpatch_xy[1] = sigmoid_f(sub_raw[1]);

    if (sw->has_present_head && c->present_hidden > 0) {
        for (uint32_t i = 0; i < c->present_hidden; i++) ah->scr_pres_h[i] = silu_f(ah->scr_pres_h[i]);
        float p_raw = 0.0f;
        linear_f16_vec(sw->pres2_w, sw->pres2_b, ah->scr_pres_h, 1u, c->present_hidden, &p_raw);
        out->has_present = 1;
        out->present_logit = p_raw;
        out->present_prob = sigmoid_f(p_raw);
    } else {
        out->has_present = 0;
        out->present_logit = 0.0f;
        out->present_prob = 0.0f;
    }

    // 7. Finish mouse_delta.2 (md_h already computed in stage 1!)
    for (uint32_t i = 0; i < sh; i++) ah->scr_md_h[i] = silu_f(ah->scr_md_h[i]);
    linear_f16_vec(sw->md2_w, sw->md2_b, ah->scr_md_h, 2u, sh, out->mouse_delta);

    // Decode outputs
    uint16_t hmask = 0;
    for (uint32_t i = 0; i < c->num_hid_bits; i++) {
        if (out->hid_logits[i] >= 0.0f) hmask |= (uint16_t)(1u << i);
    }
    out->hid_mask = hmask;

    int best_slot = 0;
    float best_sl = out->type_slot_logits[0];
    for (uint32_t i = 1; i < c->num_type_slots; i++) {
        if (out->type_slot_logits[i] > best_sl) { best_sl = out->type_slot_logits[i]; best_slot = (int)i; }
    }
    out->type_slot = best_slot;

    int best_tr = 0;
    float max_tr = out->transition_logits[0];
    for (uint32_t i = 1; i < c->num_transitions; i++) {
        if (out->transition_logits[i] > max_tr) { max_tr = out->transition_logits[i]; best_tr = (int)i; }
    }
    float tr_sum = 0.0f;
    for (uint32_t i = 0; i < c->num_transitions; i++) tr_sum += expf(out->transition_logits[i] - max_tr);
    out->state_transition = best_tr;
    out->transition_conf = 1.0f / tr_sum;

    if (grid_w > 0 && grid_h > 0) {
        uint32_t gx = best_idx % grid_w;
        uint32_t gy = best_idx / grid_w;
        if (gy >= grid_h) gy = grid_h - 1u;
        out->crop_x_norm = ((float)gx + out->subpatch_xy[0]) / (float)grid_w * 1000.0f;
        out->crop_y_norm = ((float)gy + out->subpatch_xy[1]) / (float)grid_h * 1000.0f;
    } else {
        out->crop_x_norm = 0.0f;
        out->crop_y_norm = 0.0f;
    }

    if (out_ms) *out_ms = now_ms() - t0;
    return 0;
}

int action_heads_forward_step1(ActionHeads *ah,
                               const float *act_hidden,
                               const float *patch_tokens,
                               uint32_t n_patches,
                               const uint8_t *patch_mask,
                               uint32_t grid_w,
                               uint32_t grid_h,
                               ActionHeadOutput *out,
                               double *out_ms)
{
    return forward_step_impl(ah, ah ? &ah->step1 : NULL, act_hidden, patch_tokens,
                             n_patches, patch_mask, grid_w, grid_h, out, out_ms);
}

int action_heads_forward_step2(ActionHeads *ah,
                               const float *act_hidden,
                               const float *patch_tokens,
                               uint32_t n_patches,
                               const uint8_t *patch_mask,
                               uint32_t grid_w,
                               uint32_t grid_h,
                               ActionHeadOutput *out,
                               double *out_ms)
{
    return forward_step_impl(ah, ah ? &ah->step2 : NULL, act_hidden, patch_tokens,
                             n_patches, patch_mask, grid_w, grid_h, out, out_ms);
}

void action_heads_map_to_screen(float crop_x_norm,
                                float crop_y_norm,
                                uint32_t crop_x0,
                                uint32_t crop_y0,
                                uint32_t crop_w,
                                uint32_t crop_h,
                                uint32_t screen_w,
                                uint32_t screen_h,
                                float *out_screen_x,
                                float *out_screen_y,
                                float *out_screen_x_norm,
                                float *out_screen_y_norm)
{
    float sx = (float)crop_x0 + (crop_x_norm * 0.001f) * (float)crop_w;
    float sy = (float)crop_y0 + (crop_y_norm * 0.001f) * (float)crop_h;
    if (sx < 0.0f) sx = 0.0f;
    if (sy < 0.0f) sy = 0.0f;
    if (screen_w > 0 && sx > (float)(screen_w - 1u)) sx = (float)(screen_w - 1u);
    if (screen_h > 0 && sy > (float)(screen_h - 1u)) sy = (float)(screen_h - 1u);
    if (out_screen_x) *out_screen_x = sx;
    if (out_screen_y) *out_screen_y = sy;
    if (out_screen_x_norm) *out_screen_x_norm = (screen_w > 0) ? (sx / (float)screen_w * 1000.0f) : 0.0f;
    if (out_screen_y_norm) *out_screen_y_norm = (screen_h > 0) ? (sy / (float)screen_h * 1000.0f) : 0.0f;
}

const char *action_heads_transition_name(int id) {
    if (id < 0 || id >= ACTION_MAX_TRANSITIONS) return "unknown";
    return kTransitionNames[id];
}

const char *action_heads_hid_bit_name(int bit) {
    if (bit < 0 || bit >= ACTION_MAX_HID_BITS) return "?";
    return kHidBitNames[bit];
}

int action_heads_format_hid_names(uint16_t mask, char *buf, size_t cap) {
    if (!buf || cap == 0) return 0;
    size_t pos = 0;
    buf[0] = '\0';
    int n = 0;
    for (int i = 0; i < ACTION_MAX_HID_BITS; i++) {
        if (mask & (1u << i)) {
            int w = snprintf(buf + pos, cap - pos, "%s%s", n ? "+" : "", kHidBitNames[i]);
            if (w < 0 || (size_t)w >= cap - pos) break;
            pos += (size_t)w;
            n++;
        }
    }
    if (n == 0) snprintf(buf, cap, "NONE");
    return n;
}

void action_heads_rmsnorm_rows(const float *in,
                               const float *gamma,
                               uint32_t rows,
                               uint32_t dim,
                               float eps,
                               float *out)
{
    for (uint32_t r = 0; r < rows; r++) {
        const float *xr = in + (size_t)r * dim;
        float *yr = out + (size_t)r * dim;
        double sq = 0.0;
#if AH_USE_AVX512
        __m512 acc = _mm512_setzero_ps();
        uint32_t k = 0;
        for (; k + 16 <= dim; k += 16) {
            __m512 v = _mm512_loadu_ps(xr + k);
            acc = _mm512_fmadd_ps(v, v, acc);
        }
        sq = (double)hsum512(acc);
        for (; k < dim; k++) sq += (double)xr[k] * (double)xr[k];
#else
        for (uint32_t k = 0; k < dim; k++) sq += (double)xr[k] * (double)xr[k];
#endif
        float inv = 1.0f / sqrtf((float)(sq / (double)dim) + eps);
#if AH_USE_AVX512
        __m512 invv = _mm512_set1_ps(inv);
        k = 0;
        if (gamma) {
            for (; k + 16 <= dim; k += 16) {
                __m512 v = _mm512_loadu_ps(xr + k);
                __m512 g = _mm512_loadu_ps(gamma + k);
                _mm512_storeu_ps(yr + k, _mm512_mul_ps(_mm512_mul_ps(v, invv), g));
            }
            for (; k < dim; k++) yr[k] = xr[k] * inv * gamma[k];
        } else {
            for (; k + 16 <= dim; k += 16) {
                __m512 v = _mm512_loadu_ps(xr + k);
                _mm512_storeu_ps(yr + k, _mm512_mul_ps(v, invv));
            }
            for (; k < dim; k++) yr[k] = xr[k] * inv;
        }
#else
        if (gamma) {
            for (uint32_t k = 0; k < dim; k++) yr[k] = xr[k] * inv * gamma[k];
        } else {
            for (uint32_t k = 0; k < dim; k++) yr[k] = xr[k] * inv;
        }
#endif
    }
}
