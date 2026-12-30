#define _GNU_SOURCE
#include "action_heads.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static double pct(const double *arr, size_t n, double p) {
    double *tmp = malloc(n * sizeof(double));
    memcpy(tmp, arr, n * sizeof(double));
    qsort(tmp, n, sizeof(double), cmp_dbl);
    double idx = p * (double)(n - 1);
    size_t lo = (size_t)floor(idx), hi = (size_t)ceil(idx);
    double v = tmp[lo] + (tmp[hi] - tmp[lo]) * (idx - (double)lo);
    free(tmp);
    return v;
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static int run_case(ActionHeads *ah, const char *path, int bench_iters) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return -1; }
    uint32_t hdr[5];
    if (fread(hdr, sizeof(uint32_t), 5, f) != 5) { fclose(f); return -1; }
    uint32_t d = hdr[0], m = hdr[1], gw = hdr[2], gh = hdr[3], use_mask = hdr[4];

    float *act_h = malloc((size_t)d * sizeof(float));
    float *patches = malloc((size_t)m * d * sizeof(float));
    float *motor = malloc(ACTION_MOTOR_HIST_DIM * sizeof(float));
    uint8_t *mask = malloc(m);
    float *ref_mh = malloc((size_t)d * sizeof(float));
    float *ref_plog = malloc((size_t)m * sizeof(float));
    float *ref_pattn = malloc((size_t)m * sizeof(float));
    float ref_sub[2], ref_md[2], ref_hid[16], ref_slot[9], ref_tr[6];

    if (fread(act_h, 4, d, f) != d ||
        fread(patches, 4, (size_t)m * d, f) != (size_t)m * d ||
        fread(motor, 4, ACTION_MOTOR_HIST_DIM, f) != ACTION_MOTOR_HIST_DIM ||
        fread(mask, 1, m, f) != m ||
        fread(ref_mh, 4, d, f) != d ||
        fread(ref_plog, 4, m, f) != m ||
        fread(ref_pattn, 4, m, f) != m ||
        fread(ref_sub, 4, 2, f) != 2 ||
        fread(ref_md, 4, 2, f) != 2 ||
        fread(ref_hid, 4, 16, f) != 16 ||
        fread(ref_slot, 4, 9, f) != 9 ||
        fread(ref_tr, 4, 6, f) != 6) {
        fclose(f);
        fprintf(stderr, "short read on %s\n", path);
        return -1;
    }
    fclose(f);

    float *got_mh = malloc((size_t)d * sizeof(float));
    ActionHeadOutput out;
    memset(&out, 0, sizeof(out));

    double mh_ms = 0.0, s1_ms = 0.0;
    if (action_heads_motor_encode(ah, motor, got_mh, &mh_ms) != 0) return -1;
    if (action_heads_forward_step1(ah, act_h, patches, m, use_mask ? mask : NULL, gw, gh, &out, &s1_ms) != 0) return -1;

    float d_mh   = max_abs_diff(got_mh, ref_mh, d);
    float d_plog = max_abs_diff(out.pointer_logits, ref_plog, m);
    float d_patt = max_abs_diff(out.pointer_attn, ref_pattn, m);
    float d_sub  = max_abs_diff(out.subpatch_xy, ref_sub, 2);
    float d_md   = max_abs_diff(out.mouse_delta, ref_md, 2);
    float d_hid  = max_abs_diff(out.hid_logits, ref_hid, 16);
    float d_slot = max_abs_diff(out.type_slot_logits, ref_slot, 9);
    float d_tr   = max_abs_diff(out.transition_logits, ref_tr, 6);

    float worst = d_mh;
    if (d_plog > worst) worst = d_plog;
    if (d_patt > worst) worst = d_patt;
    if (d_sub  > worst) worst = d_sub;
    if (d_md   > worst) worst = d_md;
    if (d_hid  > worst) worst = d_hid;
    if (d_slot > worst) worst = d_slot;
    if (d_tr   > worst) worst = d_tr;

    // Benchmark latency
    double *t_s1 = calloc((size_t)bench_iters, sizeof(double));
    double *t_mh = calloc((size_t)bench_iters, sizeof(double));
    for (int i = 0; i < 30; i++) {
        action_heads_motor_encode(ah, motor, got_mh, NULL);
        action_heads_forward_step1(ah, act_h, patches, m, use_mask ? mask : NULL, gw, gh, &out, NULL);
    }
    for (int i = 0; i < bench_iters; i++) {
        double dt0 = 0.0, dt1 = 0.0;
        action_heads_motor_encode(ah, motor, got_mh, &dt0);
        action_heads_forward_step1(ah, act_h, patches, m, use_mask ? mask : NULL, gw, gh, &out, &dt1);
        t_mh[i] = dt0;
        t_s1[i] = dt1;
    }

    int pass = (worst < 1e-3f);
    printf("[%s] M=%u (%ux%u mask=%u): max_abs=%.3e [%s]\n",
           path, m, gw, gh, use_mask, worst, pass ? "PASS" : "FAIL");
    printf("  diffs: mh=%.2e plog=%.2e pattn=%.2e sub=%.2e md=%.2e hid=%.2e slot=%.2e tr=%.2e\n",
           d_mh, d_plog, d_patt, d_sub, d_md, d_hid, d_slot, d_tr);
    printf("  decoded: ptr_idx=%u (%.2f,%.2f)/1000 conf=%.3f hid=0x%04x slot=%d tr=%s(%.3f)\n",
           out.pointer_idx, out.crop_x_norm, out.crop_y_norm, out.pointer_conf,
           out.hid_mask, out.type_slot, action_heads_transition_name(out.state_transition), out.transition_conf);
    printf("  latency (n=%d): head_step1 p50=%.4f ms p95=%.4f ms | motor_enc p50=%.4f ms p95=%.4f ms\n",
           bench_iters, pct(t_s1, bench_iters, 0.50), pct(t_s1, bench_iters, 0.95),
           pct(t_mh, bench_iters, 0.50), pct(t_mh, bench_iters, 0.95));

    free(t_s1); free(t_mh);
    free(act_h); free(patches); free(motor); free(mask);
    free(ref_mh); free(ref_plog); free(ref_pattn); free(got_mh);
    return pass ? 0 : 1;
}

static int test_coord_roundtrip(void) {
    const uint32_t sw = 2560, sh = 1600;
    const struct { uint32_t x0, y0, cw, ch; } crops[] = {
        { 0, 0, 2560, 1600 },     // overview
        { 1152, 736, 256, 128 },  // M=32 center
        { 0, 0, 256, 128 },       // M=32 top-left
        { 2304, 1472, 256, 128 }, // M=32 bottom-right
        { 800, 500, 256, 256 },   // M=64 arbitrary
    };
    float max_err = 0.0f;
    for (size_t c = 0; c < sizeof(crops) / sizeof(crops[0]); c++) {
        uint32_t x0 = crops[c].x0, y0 = crops[c].y0, cw = crops[c].cw, ch = crops[c].ch;
        for (int iy = 0; iy <= 4; iy++) {
            for (int ix = 0; ix <= 4; ix++) {
                float lx = (ix / 4.0f) * (cw - 1);
                float ly = (iy / 4.0f) * (ch - 1);
                float orig_sx = x0 + lx;
                float orig_sy = y0 + ly;
                float xn = (lx / (float)cw) * 1000.0f;
                float yn = (ly / (float)ch) * 1000.0f;
                float got_sx = 0, got_sy = 0, got_snx = 0, got_sny = 0;
                action_heads_map_to_screen(xn, yn, x0, y0, cw, ch, sw, sh, &got_sx, &got_sy, &got_snx, &got_sny);
                float ex = fabsf(got_sx - orig_sx);
                float ey = fabsf(got_sy - orig_sy);
                if (ex > max_err) max_err = ex;
                if (ey > max_err) max_err = ey;
            }
        }
    }
    int pass = (max_err < 1e-3f);
    printf("[coord_roundtrip] max_px_err=%.6f [%s]\n", max_err, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

int main(void) {
    const char *dir = "./runtime/mock_heads";
    char st_path[512], cfg_path[512];
    snprintf(st_path, sizeof(st_path), "%s/action_heads.fp16.safetensors", dir);
    snprintf(cfg_path, sizeof(cfg_path), "%s/head_config.json", dir);

    double t0 = now_ms();
    ActionHeads *ah = action_heads_load(st_path, cfg_path);
    if (!ah) { fprintf(stderr, "action_heads_load failed\n"); return 1; }
    const ActionHeadConfig *c = action_heads_config(ah);
    printf("loaded %s in %.2f ms (d=%u ptr=%u sub=%u mh=%u hid=%u slot=%u tr=%u chunk_k=%u)\n",
           st_path, now_ms() - t0, c->d_model, c->pointer_dim, c->subpatch_hidden,
           c->motor_hist_dim, c->num_hid_bits, c->num_type_slots, c->num_transitions, c->chunk_k);

    int rc = 0;
    char p[512];
    snprintf(p, sizeof(p), "%s/ref_case_m32.bin", dir);        rc |= run_case(ah, p, 300);
    snprintf(p, sizeof(p), "%s/ref_case_m32_masked.bin", dir); rc |= run_case(ah, p, 100);
    snprintf(p, sizeof(p), "%s/ref_case_m64.bin", dir);        rc |= run_case(ah, p, 200);
    snprintf(p, sizeof(p), "%s/ref_case_m208.bin", dir);       rc |= run_case(ah, p, 100);
    rc |= test_coord_roundtrip();

    action_heads_destroy(ah);
    return rc;
}
