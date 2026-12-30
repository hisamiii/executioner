#include "loom_bridge.h"
#include "vision_vk.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void load_rgb_chw_norm(const char *path, uint32_t w, uint32_t h, float *dst) {
    size_t px = (size_t)w * h;
    unsigned char *raw = malloc(px * 3);
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    if (fread(raw, 1, px * 3, f) != px * 3) { fprintf(stderr, "short read %s\n", path); exit(1); }
    fclose(f);
    for (size_t i = 0; i < px; i++) {
        dst[0 * px + i] = ((float)raw[i * 3 + 0] / 255.0f - 0.5f) / 0.5f;
        dst[1 * px + i] = ((float)raw[i * 3 + 1] / 255.0f - 0.5f) / 0.5f;
        dst[2 * px + i] = ((float)raw[i * 3 + 2] / 255.0f - 0.5f) / 0.5f;
    }
    free(raw);
}

static double cos_sim(const float *a, const float *b, size_t n) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; i++) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    return dot / (sqrt(na) * sqrt(nb) + 1e-30);
}

static double l2_diff(const float *a, const float *b, size_t n) {
    double s = 0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)a[i] - b[i];
        s += d * d;
    }
    return sqrt(s);
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(void) {
    const char *mmproj = "./models/mmproj-LFM3-VL-2B-Q8_0.gguf";
    const char *shdir  = "./runtime/shaders";
    const char *ovdir  = "./runtime/lfm3_vision_overlay";
    const char *gguf   = "./models/LFM3-VL-2B-Q4_K_M.gguf";
    const char *tok    = "./models/LFM3-VL-2B-loom/tokenizer.json";
    const char *uri    = "amdgpu://?completion_spin_ns=4294967295";

    VisionVK *v = vision_vk_create_standalone(mmproj, shdir, 256);
    LoomBridge *b = loom_bridge_create(ovdir, gguf, tok, uri, 512, 40960);
    if (!b) { fprintf(stderr, "failed to create LoomBridge\n"); return 1; }

    // 1. Encode two DISTINCT real crops (128x256 M=32 each) via VisionVK Q8_0:
    //    crop A = img_128x256_M32.rgb
    //    crop B = top-left 128x256 slice from img_256x256_M64.rgb (distinct UI content!)
    //    crop C = solid dark constant frame (sanity baseline)
    float *rgb_a = malloc(128 * 256 * 3 * sizeof(float));
    float *rgb_b = malloc(128 * 256 * 3 * sizeof(float));
    float *rgb_c = malloc(128 * 256 * 3 * sizeof(float));
    load_rgb_chw_norm("./runtime/img_128x256_M32.rgb", 128, 256, rgb_a);
    {
        float *tmp = malloc(256 * 256 * 3 * sizeof(float));
        load_rgb_chw_norm("./runtime/img_256x256_M64.rgb", 256, 256, tmp);
        for (int ch = 0; ch < 3; ch++)
            for (int y = 0; y < 256; y++)
                memcpy(rgb_b + ch * 128 * 256 + y * 128, tmp + ch * 256 * 256 + y * 256 + 128, 128 * sizeof(float));
        free(tmp);
    }
    for (size_t i = 0; i < 128 * 256 * 3; i++) rgb_c[i] = -0.8f;

    float *emb_a = malloc(32 * 2048 * sizeof(float));
    float *emb_b = malloc(32 * 2048 * sizeof(float));
    float *emb_c = malloc(32 * 2048 * sizeof(float));
    vision_vk_upload_rgb(v, rgb_a, 128, 256);
    vision_vk_encode(v, VK_NULL_HANDLE, 0, 128, 256, 1.0f, 0.0f, NULL);
    memcpy(emb_a, vision_vk_output_ptr(v), 32 * 2048 * sizeof(float));

    vision_vk_upload_rgb(v, rgb_b, 128, 256);
    vision_vk_encode(v, VK_NULL_HANDLE, 0, 128, 256, 1.0f, 0.0f, NULL);
    memcpy(emb_b, vision_vk_output_ptr(v), 32 * 2048 * sizeof(float));

    vision_vk_upload_rgb(v, rgb_c, 128, 256);
    vision_vk_encode(v, VK_NULL_HANDLE, 0, 128, 256, 1.0f, 0.0f, NULL);
    memcpy(emb_c, vision_vk_output_ptr(v), 32 * 2048 * sizeof(float));

    printf("Input VisionVK embedding parity:\n");
    printf("  cos(emb_a, emb_b) = %.6f  l2=%.4f\n", cos_sim(emb_a, emb_b, 32*2048), l2_diff(emb_a, emb_b, 32*2048));
    printf("  cos(emb_a, emb_c) = %.6f  l2=%.4f\n", cos_sim(emb_a, emb_c, 32*2048), l2_diff(emb_a, emb_c, 32*2048));

    // 2. Run through in-process LFM3-VL-2B-loom with raw float vision injection!
    float *h_a = malloc(2048 * sizeof(float));
    float *h_a2 = malloc(2048 * sizeof(float));
    float *h_b = malloc(2048 * sizeof(float));
    float *h_c = malloc(2048 * sizeof(float));
    float *h_txt = malloc(2048 * sizeof(float));
    int32_t tok_a, tok_a2, tok_b, tok_c, tok_txt;
    double inj, fwd;

    loom_bridge_reset(b);
    loom_bridge_prefill_vision(b, emb_a, 32, NULL, 0, &tok_a, h_a, &inj, &fwd);
    printf("Crop A -> tok=%d  inj=%.3f ms  fwd=%.3f ms  h[0..3]=[%.4f, %.4f, %.4f, %.4f]\n",
           tok_a, inj, fwd, h_a[0], h_a[1], h_a[2], h_a[3]);

    // Determinism check (repeat Crop A)
    loom_bridge_reset(b);
    loom_bridge_prefill_vision(b, emb_a, 32, NULL, 0, &tok_a2, h_a2, &inj, &fwd);
    printf("Crop A (repeat) -> tok=%d  inj=%.3f ms  fwd=%.3f ms\n", tok_a2, inj, fwd);

    loom_bridge_reset(b);
    loom_bridge_prefill_vision(b, emb_b, 32, NULL, 0, &tok_b, h_b, &inj, &fwd);
    printf("Crop B -> tok=%d  inj=%.3f ms  fwd=%.3f ms  h[0..3]=[%.4f, %.4f, %.4f, %.4f]\n",
           tok_b, inj, fwd, h_b[0], h_b[1], h_b[2], h_b[3]);

    loom_bridge_reset(b);
    loom_bridge_prefill_vision(b, emb_c, 32, NULL, 0, &tok_c, h_c, &inj, &fwd);
    printf("Crop C -> tok=%d  inj=%.3f ms  fwd=%.3f ms  h[0..3]=[%.4f, %.4f, %.4f, %.4f]\n",
           tok_c, inj, fwd, h_c[0], h_c[1], h_c[2], h_c[3]);

    // Compare against pure text sentinel tokens WITHOUT injection (prove overlay didn't just use a fixed vector!)
    int32_t dummy_toks[32];
    for (int i = 0; i < 32; i++) dummy_toks[i] = 1; // regular text token 1
    loom_bridge_reset(b);
    loom_bridge_prefill_text(b, dummy_toks, 32, &tok_txt, h_txt, &fwd);
    printf("Text(1x32) -> tok=%d  fwd=%.3f ms  h[0..3]=[%.4f, %.4f, %.4f, %.4f]\n",
           tok_txt, fwd, h_txt[0], h_txt[1], h_txt[2], h_txt[3]);

    printf("\n=== REAL INJECTION SENSITIVITY PROOF ===\n");
    printf("  Determinism (A vs A'):  cos=%.6f  l2=%.6f  same_tok=%d\n",
           cos_sim(h_a, h_a2, 2048), l2_diff(h_a, h_a2, 2048), tok_a == tok_a2);
    printf("  Distinct (A vs B):      cos=%.6f  l2=%.4f  tok=(%d vs %d)\n",
           cos_sim(h_a, h_b, 2048), l2_diff(h_a, h_b, 2048), tok_a, tok_b);
    printf("  Distinct (A vs C):      cos=%.6f  l2=%.4f  tok=(%d vs %d)\n",
           cos_sim(h_a, h_c, 2048), l2_diff(h_a, h_c, 2048), tok_a, tok_c);
    printf("  Distinct (A vs text):   cos=%.6f  l2=%.4f  tok=(%d vs %d)\n",
           cos_sim(h_a, h_txt, 2048), l2_diff(h_a, h_txt, 2048), tok_a, tok_txt);

    // 3. Latency benchmark (10 warmups + 50 runs) for in-process vision pp32+tg1 and 1-step decode!
    const int NW = 10, NR = 50;
    double injs[50], fwds[50], tots[50], decs[50];
    for (int i = 0; i < NW; i++) {
        loom_bridge_reset(b);
        loom_bridge_prefill_vision(b, emb_a, 32, NULL, 0, &tok_a, NULL, &inj, &fwd);
    }
    for (int i = 0; i < NR; i++) {
        loom_bridge_reset(b);
        loom_bridge_prefill_vision(b, emb_a, 32, NULL, 0, &tok_a, NULL, &inj, &fwd);
        injs[i] = inj;
        fwds[i] = fwd;
        tots[i] = inj + fwd;
        double dms = 0; int32_t dt = 0;
        loom_bridge_decode_step(b, &dt, &dms);
        decs[i] = dms;
    }
    qsort(injs, NR, sizeof(double), cmp_d);
    qsort(fwds, NR, sizeof(double), cmp_d);
    qsort(tots, NR, sizeof(double), cmp_d);
    qsort(decs, NR, sizeof(double), cmp_d);
    printf("\n=== IN-PROCESS LFM3-VL-2B-LOOM LATENCY (n=%d) ===\n", NR);
    printf("  h2d inject M=32:  p50=%.3f ms  p95=%.3f ms\n", injs[NR/2], injs[(int)(NR*0.95)]);
    printf("  pp32+tg1 fwd:     p50=%.3f ms  p95=%.3f ms\n", fwds[NR/2], fwds[(int)(NR*0.95)]);
    printf("  inject + pp32:    p50=%.3f ms  p95=%.3f ms  p99=%.3f ms\n",
           tots[NR/2], tots[(int)(NR*0.95)], tots[(int)(NR*0.99)]);
    printf("  1-step decode:    p50=%.3f ms  p95=%.3f ms\n", decs[NR/2], decs[(int)(NR*0.95)]);

    int ok = (l2_diff(h_a, h_a2, 2048) < 1e-3) && (l2_diff(h_a, h_b, 2048) > 1e-2) && (l2_diff(h_a, h_c, 2048) > 1e-2);
    printf("\nVERDICT: %s\n", ok ? "PASS (real, deterministic, non-degenerate raw vision injection!)" : "FAIL");

    loom_bridge_destroy(b);
    vision_vk_destroy(v);
    free(rgb_a); free(rgb_b); free(rgb_c);
    free(emb_a); free(emb_b); free(emb_c);
    free(h_a); free(h_a2); free(h_b); free(h_c); free(h_txt);
    return ok ? 0 : 1;
}
