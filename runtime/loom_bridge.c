#define _GNU_SOURCE
#include "loom_bridge.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/tooling/device_util.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/device/pool.h"
#include "loom/runtime/host/host.h"
#include "loom/runtime/program/sources.h"
#include "loom/serve/service/text/model.h"
#include "loom/serve/service/text/model_instance.h"
#include "loomc/target/amdgpu/iree_hal.h"
#include "loomc/target/configured.h"
#include "loomc/target/cpu/iree_hal.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static void print_status(const char *ctx, iree_status_t status) {
    if (!iree_status_is_ok(status)) {
        fprintf(stderr, "loom_bridge error in %s: ", ctx);
        iree_status_fprint(stderr, status);
        fprintf(stderr, "\n");
        iree_status_ignore(status);
    }
}

struct LoomBridge {
    iree_allocator_t alloc;
    loom_runtime_host_t *host;
    loom_runtime_device_group_t *group;
    loom_runtime_device_t *dev;
    loom_runtime_pool_t *pool;
    loom_serve_text_model_t *model;
    loom_serve_text_row_t *row;
    size_t prefill_cap;
    size_t context_cap;
    int32_t *token_scratch;
    float *hidden_scratch;        // [prefill_cap, 2048] staging for contiguous readback
    float *output_norm_w;         // [2048] loaded from GGUF (F32)
    int has_output_norm;
    // Storage for strings referenced during allocation
    char path_prepare[512];
    char path_control[512];
    char path_model[512];
    char path_service[512];
};

static int load_gguf_output_norm(const char *gguf_path, float *out_2048) {
    FILE *f = fopen(gguf_path, "rb");
    if (!f) return -1;
    uint8_t magic[4];
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0 ||
        fread(&ver, 4, 1, f) != 1 || fread(&n_tensors, 8, 1, f) != 1 || fread(&n_kv, 8, 1, f) != 1) {
        fclose(f); return -1;
    }
    // Skip KV pairs
    for (uint64_t i = 0; i < n_kv; i++) {
        uint64_t kl = 0;
        if (fread(&kl, 8, 1, f) != 1) { fclose(f); return -1; }
        fseek(f, (long)kl, SEEK_CUR);
        uint32_t vt = 0;
        if (fread(&vt, 4, 1, f) != 1) { fclose(f); return -1; }
        // Recursive skip via tiny stack for arrays
        uint32_t stk_t[4] = { vt };
        uint64_t stk_n[4] = { 1 };
        int sp = 0;
        while (sp >= 0) {
            if (stk_n[sp] == 0) { sp--; continue; }
            stk_n[sp]--;
            uint32_t t = stk_t[sp];
            switch (t) {
                case 0: case 1: case 7: fseek(f, 1, SEEK_CUR); break;
                case 2: case 3: fseek(f, 2, SEEK_CUR); break;
                case 4: case 5: case 6: fseek(f, 4, SEEK_CUR); break;
                case 10: case 11: case 12: fseek(f, 8, SEEK_CUR); break;
                case 8: { uint64_t sl = 0; if (fread(&sl, 8, 1, f) != 1) { fclose(f); return -1; } fseek(f, (long)sl, SEEK_CUR); break; }
                case 9: {
                    uint32_t et = 0; uint64_t cnt = 0;
                    if (fread(&et, 4, 1, f) != 1 || fread(&cnt, 8, 1, f) != 1 || sp >= 3) { fclose(f); return -1; }
                    sp++; stk_t[sp] = et; stk_n[sp] = cnt;
                    break;
                }
                default: fclose(f); return -1;
            }
        }
    }
    int found = 0;
    uint64_t target_off = 0;
    uint32_t target_type = 99;
    for (uint64_t i = 0; i < n_tensors; i++) {
        uint64_t nl = 0;
        if (fread(&nl, 8, 1, f) != 1) { fclose(f); return -1; }
        char name[128] = {0};
        size_t keep = nl < 127 ? (size_t)nl : 127;
        if (fread(name, 1, keep, f) != keep) { fclose(f); return -1; }
        if (nl > keep) fseek(f, (long)(nl - keep), SEEK_CUR);
        uint32_t nd = 0;
        if (fread(&nd, 4, 1, f) != 1) { fclose(f); return -1; }
        uint64_t d0 = 0;
        for (uint32_t j = 0; j < nd; j++) {
            uint64_t dv = 0;
            if (fread(&dv, 8, 1, f) != 1) { fclose(f); return -1; }
            if (j == 0) d0 = dv;
        }
        uint32_t tt = 0; uint64_t off = 0;
        if (fread(&tt, 4, 1, f) != 1 || fread(&off, 8, 1, f) != 1) { fclose(f); return -1; }
        if (strcmp(name, "output_norm.weight") == 0 && nd == 1 && d0 == LOOM_BRIDGE_HIDDEN_DIM && tt == 0) {
            found = 1; target_off = off; target_type = tt;
        }
    }
    if (!found || target_type != 0) { fclose(f); return -1; }
    long cur = ftell(f);
    // GGUF default alignment is 32 bytes
    long data_start = (cur + 31L) & ~31L;
    fseek(f, data_start + (long)target_off, SEEK_SET);
    size_t got = fread(out_2048, sizeof(float), LOOM_BRIDGE_HIDDEN_DIM, f);
    fclose(f);
    return (got == LOOM_BRIDGE_HIDDEN_DIM) ? 0 : -1;
}

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

static void apply_rmsnorm_inplace(float *buf, size_t n_rows, const float *gamma) {
    const size_t d = LOOM_BRIDGE_HIDDEN_DIM;
    for (size_t r = 0; r < n_rows; r++) {
        float *row = buf + r * d;
        float inv;
#if defined(__AVX512F__)
        __m512 acc = _mm512_setzero_ps();
        size_t k = 0;
        for (; k + 16 <= d; k += 16) {
            __m512 v = _mm512_loadu_ps(row + k);
            acc = _mm512_fmadd_ps(v, v, acc);
        }
        float sq = _mm512_reduce_add_ps(acc);
        for (; k < d; k++) sq += row[k] * row[k];
        inv = 1.0f / sqrtf(sq / (float)d + 1e-5f);
        __m512 invv = _mm512_set1_ps(inv);
        k = 0;
        if (gamma) {
            for (; k + 16 <= d; k += 16) {
                __m512 v = _mm512_loadu_ps(row + k);
                __m512 g = _mm512_loadu_ps(gamma + k);
                _mm512_storeu_ps(row + k, _mm512_mul_ps(_mm512_mul_ps(v, invv), g));
            }
            for (; k < d; k++) row[k] = row[k] * inv * gamma[k];
        } else {
            for (; k + 16 <= d; k += 16) {
                __m512 v = _mm512_loadu_ps(row + k);
                _mm512_storeu_ps(row + k, _mm512_mul_ps(v, invv));
            }
            for (; k < d; k++) row[k] = row[k] * inv;
        }
#else
        double sq = 0.0;
        for (size_t k = 0; k < d; k++) sq += (double)row[k] * (double)row[k];
        inv = 1.0f / sqrtf((float)(sq / (double)d) + 1e-5f);
        if (gamma) {
            for (size_t k = 0; k < d; k++) row[k] = row[k] * inv * gamma[k];
        } else {
            for (size_t k = 0; k < d; k++) row[k] = row[k] * inv;
        }
#endif
    }
}

LoomBridge *loom_bridge_create(const char *overlay_dir,
                               const char *weights_gguf_path,
                               const char *tokenizer_json_path,
                               const char *device_uri,
                               size_t prefill_cap,
                               size_t context_cap)
{
    LoomBridge *b = calloc(1, sizeof(LoomBridge));
    if (!b) return NULL;
    b->alloc = iree_allocator_system();
    b->prefill_cap = prefill_cap;
    b->context_cap = context_cap;
    b->token_scratch = calloc(prefill_cap, sizeof(int32_t));
    b->hidden_scratch = malloc(prefill_cap * LOOM_BRIDGE_HIDDEN_DIM * sizeof(float));
    b->output_norm_w = malloc(LOOM_BRIDGE_HIDDEN_DIM * sizeof(float));
    if (b->output_norm_w && load_gguf_output_norm(weights_gguf_path, b->output_norm_w) == 0) {
        b->has_output_norm = 1;
        fprintf(stderr, "loom_bridge: loaded output_norm.weight (2048 f32, w[0]=%.4f)\n", b->output_norm_w[0]);
    } else {
        b->has_output_norm = 0;
        fprintf(stderr, "loom_bridge: warning: could not load output_norm.weight from %s\n", weights_gguf_path);
    }

    snprintf(b->path_prepare, sizeof(b->path_prepare), "%s/program/prepare.loom", overlay_dir);
    snprintf(b->path_control, sizeof(b->path_control), "%s/program/control.loom", overlay_dir);
    snprintf(b->path_model,   sizeof(b->path_model),   "%s/program/model.loom",   overlay_dir);
    snprintf(b->path_service, sizeof(b->path_service), "%s/program/service.loom", overlay_dir);

    const loomc_iree_hal_target_provider_t *providers[] = {
        loomc_cpu_iree_hal_target_provider(),
        loomc_amdgpu_iree_hal_target_provider(),
    };
    const loom_runtime_compiler_options_t comp_opts = {
        .target_environment_create = loomc_target_environment_create_configured,
        .target_providers = providers,
        .target_provider_count = IREE_ARRAYSIZE(providers),
    };

    iree_status_t st = loom_runtime_host_create(4, NULL, &comp_opts, b->alloc, &b->host);
    if (!iree_status_is_ok(st)) { print_status("host_create", st); loom_bridge_destroy(b); return NULL; }

    iree_hal_driver_t *driver = NULL;
    iree_string_view_t uri = iree_make_cstring_view(device_uri);
    iree_host_size_t colon = iree_string_view_find_char(uri, ':', 0);
    iree_string_view_t scheme = (colon != IREE_STRING_VIEW_NPOS) ? iree_string_view_substr(uri, 0, colon) : uri;
    st = iree_hal_driver_registry_acquire_driver(iree_hal_available_driver_registry(), scheme, &driver);
    if (!iree_status_is_ok(st)) { print_status("acquire_driver", st); loom_bridge_destroy(b); return NULL; }

    loom_runtime_device_options_t dopt = {
        .driver = driver,
        .uri = uri,
        .name = IREE_SV("device"),
        .completion_wait_flags = IREE_ASYNC_WAIT_FLAG_NONE,
        .event_sink = iree_hal_device_event_sink_stderr(),
        .retain_profile_metadata = false,
    };
    st = loom_runtime_device_group_allocate(b->host, 1, &dopt, b->alloc, &b->group);
    iree_hal_driver_release(driver);
    if (!iree_status_is_ok(st)) { print_status("device_group_allocate", st); loom_bridge_destroy(b); return NULL; }

    b->dev = loom_runtime_device_group_at(b->group, 0);

    loom_runtime_pool_binding_t binding = {
        .name = IREE_SV("pool"),
        .device_mask = 1u,
    };
    loom_runtime_pool_options_t popt = {0};
    popt.elastic = false;
    st = loom_runtime_device_group_create_pool(b->group, binding, &popt, &b->pool);
    if (!iree_status_is_ok(st)) { print_status("create_pool", st); loom_bridge_destroy(b); return NULL; }

    iree_string_view_t providers_sv[2] = {
        iree_make_cstring_view(b->path_model),
        iree_make_cstring_view(b->path_service),
    };
    loom_runtime_sources_t sources = {
        .base_directory = iree_make_cstring_view(overlay_dir),
        .prepare = iree_make_cstring_view(b->path_prepare),
        .control = iree_make_cstring_view(b->path_control),
        .count = 2,
        .values = providers_sv,
    };
    loom_serve_text_options_t topt = {0};
    topt.mode = LOOM_SERVE_TEXT_MODE_GENERATE;
    topt.sources = sources;
    topt.prefill_capacity = prefill_cap;
    topt.context_capacity = context_cap;
    topt.pool_capacity = context_cap;
    topt.span_capacity = 1;
    topt.draft_depth = 0;
    topt.kernel_sanitizer = (loomc_sanitizer_options_t){0};
    topt.kernel_sanitizer.type = LOOMC_STRUCTURE_TYPE_SANITIZER_OPTIONS;
    topt.kernel_sanitizer.structure_size = sizeof(loomc_sanitizer_options_t);
    topt.weights_path = iree_make_cstring_view(weights_gguf_path);
    topt.tokenizer_path = iree_make_cstring_view(tokenizer_json_path);
    topt.row_count = 1;
    topt.checkpoint_capacity = 0;

    fprintf(stderr, "loom_bridge: loading %s (device=%s, prefill=%zu, ctx=%zu)...\n",
            overlay_dir, device_uri, prefill_cap, context_cap);
    double t0 = now_ms();
    st = loom_serve_text_model_allocate(b->dev, b->pool, &topt, b->alloc, &b->model);
    if (!iree_status_is_ok(st)) { print_status("model_allocate", st); loom_bridge_destroy(b); return NULL; }
    st = loom_serve_text_model_activate(b->model);
    if (!iree_status_is_ok(st)) { print_status("model_activate", st); loom_bridge_destroy(b); return NULL; }
    b->row = loom_serve_text_model_row(b->model, 0);
    fprintf(stderr, "loom_bridge: ready in %.1f ms (residual=%lu bytes)\n",
            now_ms() - t0,
            (unsigned long)iree_hal_buffer_byte_length(b->model->state.residual));
    return b;
}

void loom_bridge_destroy(LoomBridge *b) {
    if (!b) return;
    if (b->model) {
        iree_status_t st = loom_serve_text_model_free(b->model);
        if (!iree_status_is_ok(st)) print_status("model_free", st);
    }
    if (b->group) {
        iree_status_t st = loom_runtime_device_group_free(b->group);
        if (!iree_status_is_ok(st)) print_status("group_free", st);
    }
    if (b->host) loom_runtime_host_release(b->host);
    free(b->token_scratch);
    free(b->hidden_scratch);
    free(b->output_norm_w);
    free(b);
}

int loom_bridge_reset(LoomBridge *b) {
    if (!b || !b->row) return -1;
    iree_status_t st = loom_serve_text_row_reset(b->row);
    if (!iree_status_is_ok(st)) { print_status("row_reset", st); return -1; }
    return 0;
}

const float *loom_bridge_output_norm_weights(const LoomBridge *b) {
    return (b && b->has_output_norm) ? b->output_norm_w : NULL;
}

int loom_bridge_read_hidden_range(LoomBridge *b,
                                  size_t start_row,
                                  size_t n_rows,
                                  float *out_buf,
                                  int apply_output_norm,
                                  double *out_read_ms)
{
    if (!b || !b->model || !b->model->state.residual || !out_buf || n_rows == 0) return -1;
    if (start_row + n_rows > b->prefill_cap) return -1;
    double t0 = now_ms();
    iree_device_size_t off = (iree_device_size_t)start_row * LOOM_BRIDGE_HIDDEN_DIM * sizeof(float);
    iree_device_size_t sz  = (iree_device_size_t)n_rows * LOOM_BRIDGE_HIDDEN_DIM * sizeof(float);
    iree_hal_buffer_t *sub = NULL;
    iree_status_t st = iree_hal_buffer_subspan(b->model->state.residual, off, sz, b->alloc, &sub);
    if (!iree_status_is_ok(st)) { print_status("subspan(residual_range)", st); return -1; }
    const iree_hal_transfer_region_t reg = { .row_length = sz, .row_count = 1, .slice_count = 1 };
    const iree_hal_transfer_operation_t op = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download = { .source_buffer = sub, .target = out_buf, .region = &reg },
    };
    uint64_t completion = 0;
    st = loom_runtime_execution_feedback(b->model->execution, 1, &op, &completion);
    if (iree_status_is_ok(st)) {
        loom_runtime_execution_frontier_t fr = loom_runtime_execution_frontier(b->model->execution);
        if (fr.semaphores[1]) {
            st = iree_hal_semaphore_wait(fr.semaphores[1], fr.values[1], iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE);
        }
    }
    iree_hal_buffer_release(sub);
    if (!iree_status_is_ok(st)) { print_status("download(residual_range)", st); return -1; }
    if (apply_output_norm) {
        apply_rmsnorm_inplace(out_buf, n_rows, b->has_output_norm ? b->output_norm_w : NULL);
    }
    if (out_read_ms) *out_read_ms = now_ms() - t0;
    return 0;
}

int loom_bridge_read_hidden_row(LoomBridge *b, size_t row_idx, float *out_2048) {
    return loom_bridge_read_hidden_range(b, row_idx, 1, out_2048, 0, NULL);
}

int loom_bridge_prefill_vision_ex(LoomBridge *b,
                                  const float *vis_emb, size_t n_vis,
                                  const float *motor_tok_2048,
                                  const int32_t *extra_tokens, size_t n_extra,
                                  int32_t *out_token,
                                  float *out_vis_hidden,
                                  float *out_last_hidden,
                                  int apply_output_norm,
                                  double *out_inject_ms,
                                  double *out_fwd_ms,
                                  double *out_read_ms)
{
    if (!b || !b->row || !vis_emb) return -1;
    size_t n_motor = motor_tok_2048 ? 1u : 0u;
    size_t n_tot = n_vis + n_motor + n_extra;
    if (n_tot == 0 || n_tot > b->prefill_cap) {
        fprintf(stderr, "loom_bridge: n_tot=%zu out of range (cap=%zu)\n", n_tot, b->prefill_cap);
        return -1;
    }

    double t0 = now_ms();
    // Upload raw float[n_vis, 2048] embeddings (and optional motor_tok[2048]) on model timeline.
    iree_device_size_t vis_bytes = (iree_device_size_t)n_vis * LOOM_BRIDGE_HIDDEN_DIM * sizeof(float);
    iree_device_size_t mot_bytes = (iree_device_size_t)LOOM_BRIDGE_HIDDEN_DIM * sizeof(float);
    iree_hal_buffer_t *mot_sub = NULL;
    iree_hal_transfer_region_t reg_v = { .row_length = vis_bytes, .row_count = 1, .slice_count = 1 };
    iree_hal_transfer_region_t reg_m = { .row_length = mot_bytes, .row_count = 1, .slice_count = 1 };
    iree_hal_transfer_operation_t ops[2];
    size_t n_ops = 0;
    ops[n_ops++] = (iree_hal_transfer_operation_t){
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
        .upload = { .source = vis_emb, .target_buffer = b->model->state.residual, .region = &reg_v },
    };
    iree_status_t st = iree_ok_status();
    if (motor_tok_2048) {
        st = iree_hal_buffer_subspan(b->model->state.residual, vis_bytes, mot_bytes, b->alloc, &mot_sub);
        if (!iree_status_is_ok(st)) { print_status("subspan(motor_tok)", st); return -1; }
        ops[n_ops++] = (iree_hal_transfer_operation_t){
            .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
            .upload = { .source = motor_tok_2048, .target_buffer = mot_sub, .region = &reg_m },
        };
    }
    uint64_t completion = 0;
    st = loom_runtime_execution_transfer(b->model->execution, n_ops, ops, &completion);
    if (mot_sub) iree_hal_buffer_release(mot_sub);
    if (!iree_status_is_ok(st)) { print_status("upload(residual_ex)", st); return -1; }
    double t1 = now_ms();

    for (size_t i = 0; i < n_vis; i++) b->token_scratch[i] = LOOM_BRIDGE_VIS_SENTINEL_ID;
    if (motor_tok_2048) b->token_scratch[n_vis] = LOOM_BRIDGE_VIS_SENTINEL_ID;
    for (size_t i = 0; i < n_extra; i++) b->token_scratch[n_vis + n_motor + i] = extra_tokens[i];

    st = loom_serve_text_row_prefill(b->row, n_tot, b->token_scratch);
    double t2 = now_ms();
    if (!iree_status_is_ok(st)) { print_status("row_prefill(vision_ex)", st); return -1; }

    if (out_token) *out_token = loom_serve_text_row_token(b->row);

    double read_ms = 0.0;
    if (out_vis_hidden && out_last_hidden) {
        if (n_tot == n_vis) {
            // Zero staging copy when vision rows span the full prefill sequence!
            if (loom_bridge_read_hidden_range(b, 0, n_vis, out_vis_hidden, apply_output_norm, &read_ms) != 0) return -1;
            memcpy(out_last_hidden, out_vis_hidden + (n_vis - 1) * LOOM_BRIDGE_HIDDEN_DIM, LOOM_BRIDGE_HIDDEN_DIM * sizeof(float));
        } else {
            if (loom_bridge_read_hidden_range(b, 0, n_tot, b->hidden_scratch, apply_output_norm, &read_ms) != 0) return -1;
            memcpy(out_vis_hidden, b->hidden_scratch, n_vis * LOOM_BRIDGE_HIDDEN_DIM * sizeof(float));
            memcpy(out_last_hidden, b->hidden_scratch + (n_tot - 1) * LOOM_BRIDGE_HIDDEN_DIM, LOOM_BRIDGE_HIDDEN_DIM * sizeof(float));
        }
    } else if (out_vis_hidden) {
        if (loom_bridge_read_hidden_range(b, 0, n_vis, out_vis_hidden, apply_output_norm, &read_ms) != 0) return -1;
    } else if (out_last_hidden) {
        if (loom_bridge_read_hidden_range(b, n_tot - 1, 1, out_last_hidden, apply_output_norm, &read_ms) != 0) return -1;
    }

    if (out_inject_ms) *out_inject_ms = t1 - t0;
    if (out_fwd_ms) *out_fwd_ms = t2 - t1;
    if (out_read_ms) *out_read_ms = read_ms;
    return 0;
}

int loom_bridge_prefill_vision(LoomBridge *b,
                               const float *vis_emb, size_t n_vis,
                               const int32_t *extra_tokens, size_t n_extra,
                               int32_t *out_token,
                               float *out_last_hidden,
                               double *out_inject_ms,
                               double *out_fwd_ms)
{
    if (!b || !b->row || !vis_emb) return -1;
    size_t n_tot = n_vis + n_extra;
    if (n_tot == 0 || n_tot > b->prefill_cap) {
        fprintf(stderr, "loom_bridge: n_tot=%zu out of range (cap=%zu)\n", n_tot, b->prefill_cap);
        return -1;
    }

    double t0 = now_ms();
    // Write raw float[n_vis, 2048] embeddings directly into model->state.residual on the model timeline!
    // Zero CPU wait: loom_runtime_execution_transfer orders this H2D upload before @generated.lfm3_epoch.
    iree_device_size_t vis_bytes = (iree_device_size_t)n_vis * LOOM_BRIDGE_HIDDEN_DIM * sizeof(float);
    const iree_hal_transfer_region_t reg = { .row_length = vis_bytes, .row_count = 1, .slice_count = 1 };
    const iree_hal_transfer_operation_t up = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
        .upload = { .source = vis_emb, .target_buffer = b->model->state.residual, .region = &reg },
    };
    uint64_t completion = 0;
    iree_status_t st = loom_runtime_execution_transfer(b->model->execution, 1, &up, &completion);
    if (!iree_status_is_ok(st)) { print_status("upload(residual)", st); return -1; }
    double t1 = now_ms();

    for (size_t i = 0; i < n_vis; i++) b->token_scratch[i] = LOOM_BRIDGE_VIS_SENTINEL_ID;
    for (size_t i = 0; i < n_extra; i++) b->token_scratch[n_vis + i] = extra_tokens[i];

    st = loom_serve_text_row_prefill(b->row, n_tot, b->token_scratch);
    double t2 = now_ms();
    if (!iree_status_is_ok(st)) { print_status("row_prefill(vision)", st); return -1; }

    if (out_token) *out_token = loom_serve_text_row_token(b->row);
    if (out_last_hidden) {
        if (loom_bridge_read_hidden_row(b, n_tot - 1, out_last_hidden) != 0) return -1;
    }
    if (out_inject_ms) *out_inject_ms = t1 - t0;
    if (out_fwd_ms) *out_fwd_ms = t2 - t1;
    return 0;
}

int loom_bridge_prefill_text(LoomBridge *b,
                             const int32_t *tokens, size_t n_tokens,
                             int32_t *out_token,
                             float *out_last_hidden,
                             double *out_fwd_ms)
{
    if (!b || !b->row || !tokens || n_tokens == 0 || n_tokens > b->prefill_cap) return -1;
    double t0 = now_ms();
    iree_status_t st = loom_serve_text_row_prefill(b->row, n_tokens, tokens);
    double t1 = now_ms();
    if (!iree_status_is_ok(st)) { print_status("row_prefill(text)", st); return -1; }
    if (out_token) *out_token = loom_serve_text_row_token(b->row);
    if (out_last_hidden) {
        if (loom_bridge_read_hidden_row(b, n_tokens - 1, out_last_hidden) != 0) return -1;
    }
    if (out_fwd_ms) *out_fwd_ms = t1 - t0;
    return 0;
}

int loom_bridge_decode_step(LoomBridge *b, int32_t *out_token, double *out_dec_ms) {
    if (!b || !b->row) return -1;
    double t0 = now_ms();
    iree_status_t st = loom_serve_text_row_decode(b->row);
    double t1 = now_ms();
    if (!iree_status_is_ok(st)) { print_status("row_decode", st); return -1; }
    if (out_token) *out_token = loom_serve_text_row_token(b->row);
    if (out_dec_ms) *out_dec_ms = t1 - t0;
    return 0;
}

size_t loom_bridge_position(const LoomBridge *b) {
    return (b && b->row) ? loom_serve_text_row_position(b->row) : 0;
}
