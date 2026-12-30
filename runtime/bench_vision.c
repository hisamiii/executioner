#include "vision_vk.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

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

static float *load_f32(const char *path, size_t n) {
    float *buf = malloc(n * sizeof(float));
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    if (fread(buf, sizeof(float), n, f) != n) { fprintf(stderr, "short read %s\n", path); exit(1); }
    fclose(f);
    return buf;
}

static void check_parity(const char *label, const float *got, const float *ref, size_t n) {
    double dot = 0, ng = 0, nr = 0;
    double max_abs = 0, sum_abs = 0;
    size_t max_i = 0;
    for (size_t i = 0; i < n; i++) {
        double g = got[i], r = ref[i];
        dot += g * r;
        ng += g * g;
        nr += r * r;
        double d = fabs(g - r);
        sum_abs += d;
        if (d > max_abs) { max_abs = d; max_i = i; }
    }
    double cos_sim = dot / (sqrt(ng) * sqrt(nr) + 1e-30);
    double mean_abs = sum_abs / n;
    printf("  PARITY [%s] n=%zu: cos_sim=%.6f  max_abs=%.6f (idx=%zu got=%.5f ref=%.5f)  mean_abs=%.6f\n",
        label, n, cos_sim, max_abs, max_i, got[max_i], ref[max_i], mean_abs);
    printf("    first4 got=[%.5f, %.5f, %.5f, %.5f]  ref=[%.5f, %.5f, %.5f, %.5f]\n",
        got[0], got[1], got[2], got[3], ref[0], ref[1], ref[2], ref[3]);
}

int main(void) {
    const char *gguf = "<scratch>/helix-desktop/models/mmproj-LFM3-VL-2B-F16.gguf";
    const char *shdir = "<scratch>/helix-desktop/runtime/shaders";
    VisionVK *v = vision_vk_create_standalone(gguf, shdir, 256);
    printf("VisionVK loaded: weights=%.2f MiB, scratch=%.2f MiB, total=%.2f MiB\n",
        vision_vk_weight_bytes(v) / (1024.0*1024),
        vision_vk_scratch_bytes(v) / (1024.0*1024),
        (vision_vk_weight_bytes(v) + vision_vk_scratch_bytes(v)) / (1024.0*1024));

    struct { uint32_t w, h, M; const char *name; } cases[] = {
        { 512, 416, 208, "512x416_M208" },
        { 256, 256,  64, "256x256_M64" },
        { 128, 256,  32, "128x256_M32" },
    };
    const int n_warmup = 20, n_runs = 60;
    double walls[60], gpus[60];

    for (int ci = 0; ci < 3; ci++) {
        uint32_t w = cases[ci].w, h = cases[ci].h, M = cases[ci].M;
        char imgp[256], refp[256];
        snprintf(imgp, sizeof(imgp), "<scratch>/helix-desktop/runtime/img_%s.rgb", cases[ci].name);
        snprintf(refp, sizeof(refp), "<scratch>/helix-desktop/runtime/ref_%s.bin", cases[ci].name);
        float *chw = malloc((size_t)w * h * 3 * sizeof(float));
        load_rgb_chw_norm(imgp, w, h, chw);
        vision_vk_upload_rgb(v, chw, w, h);
        free(chw);

        for (int i = 0; i < n_warmup; i++) {
            vision_vk_encode(v, VK_NULL_HANDLE, 0, w, h, 1.0f, 0.0f, NULL);
        }
        for (int i = 0; i < n_runs; i++) {
            VisionTiming t;
            vision_vk_encode(v, VK_NULL_HANDLE, 0, w, h, 1.0f, 0.0f, &t);
            walls[i] = t.wall_ms;
            gpus[i] = t.gpu_ms;
        }
        qsort(walls, n_runs, sizeof(double), cmp_dbl);
        qsort(gpus, n_runs, sizeof(double), cmp_dbl);
        printf("BENCH [%s] (M=%u, n_pos=%u, n=%d): wall p50=%.3f ms / p95=%.3f ms | gpu p50=%.3f ms / p95=%.3f ms\n",
            cases[ci].name, M, M*4, n_runs,
            walls[n_runs/2], walls[(int)(n_runs*0.95)],
            gpus[n_runs/2], gpus[(int)(n_runs*0.95)]);

        float *ref = load_f32(refp, (size_t)M * 2048);
        check_parity(cases[ci].name, vision_vk_output_ptr(v), ref, (size_t)M * 2048);
        free(ref);
    }

    vision_vk_destroy(v);
    return 0;
}
