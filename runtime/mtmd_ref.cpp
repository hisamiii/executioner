#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include "llama.h"
#include "mtmd.h"

static void save_bin(const char *path, const float *data, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    fwrite(data, sizeof(float), n, f);
    fclose(f);
}

static void save_u8(const char *path, const unsigned char *data, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    fwrite(data, 1, n, f);
    fclose(f);
}

static double run_one(mtmd_context *ctx, llama_model *lmodel, int w, int h, const std::vector<unsigned char> &rgb, const char *out_emb, int n_warmup, int n_runs) {
    mtmd_bitmap *bm = mtmd_bitmap_init(w, h, rgb.data());
    if (!bm) { fprintf(stderr, "bitmap init failed\n"); exit(1); }

    mtmd_input_chunks *chunks = mtmd_input_chunks_init();
    const char *marker = mtmd_default_marker();
    mtmd_input_text txt = { marker, strlen(marker), false, true };
    const mtmd_bitmap *bms[1] = { bm };
    int rc = mtmd_tokenize(ctx, chunks, &txt, bms, 1);
    if (rc != 0) { fprintf(stderr, "mtmd_tokenize failed rc=%d\n", rc); exit(1); }

    const mtmd_input_chunk *img_chunk = nullptr;
    size_t n_chunks = mtmd_input_chunks_size(chunks);
    for (size_t i = 0; i < n_chunks; i++) {
        const mtmd_input_chunk *c = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            img_chunk = c;
            break;
        }
    }
    if (!img_chunk) { fprintf(stderr, "no image chunk!\n"); exit(1); }
    size_t n_tok = mtmd_input_chunk_get_n_tokens(img_chunk);
    const mtmd_image_tokens *it = mtmd_input_chunk_get_tokens_image(img_chunk);
    int nx = mtmd_image_tokens_get_nx(it);
    int ny = mtmd_image_tokens_get_ny(it);
    int n_embd = llama_model_n_embd(lmodel);
    if (n_embd <= 0) n_embd = 2048;
    printf("size %dx%d -> mtmd tokens=%zu (nx=%d ny=%d) n_embd=%d\n", w, h, n_tok, nx, ny, n_embd);

    for (int i = 0; i < n_warmup; i++) {
        if (mtmd_encode_chunk(ctx, img_chunk) != 0) { fprintf(stderr, "encode warmup failed\n"); exit(1); }
    }
    std::vector<double> times;
    for (int i = 0; i < n_runs; i++) {
        auto t0 = std::chrono::steady_clock::now();
        if (mtmd_encode_chunk(ctx, img_chunk) != 0) { fprintf(stderr, "encode failed\n"); exit(1); }
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    double p50 = times[times.size()/2];
    double p95 = times[std::min(times.size()-1, (size_t)(times.size()*0.95))];
    printf("  llama.cpp Vulkan mtmd_encode_chunk: p50=%.3f ms  p95=%.3f ms (n=%d)\n", p50, p95, n_runs);

    float *emb = mtmd_get_output_embd(ctx);
    save_bin(out_emb, emb, n_tok * n_embd);
    double sum = 0, sq = 0;
    for (size_t i = 0; i < n_tok * n_embd; i++) { sum += emb[i]; sq += emb[i]*emb[i]; }
    printf("  saved %s (%zu floats) mean=%.6f rms=%.6f first4=[%.5f, %.5f, %.5f, %.5f]\n",
        out_emb, n_tok * n_embd, sum/(n_tok*n_embd), sqrt(sq/(n_tok*n_embd)), emb[0], emb[1], emb[2], emb[3]);

    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bm);
    return p50;
}

static std::vector<unsigned char> make_test_img(int w, int h) {
    // Rich UI-like synthetic crop with text-like bars, borders, gradients, sharp color transitions
    std::vector<unsigned char> rgb((size_t)w * h * 3);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int r = (x * 255) / std::max(1, w-1);
            int g = (y * 255) / std::max(1, h-1);
            int b = ((x ^ y) * 3) & 255;
            // window border
            if (x < 4 || x >= w-4 || y < 4 || y >= h-4) { r = 240; g = 240; b = 250; }
            // button box
            if (x >= w/4 && x < w/2 && y >= h/3 && y < h/2) { r = 40; g = 130; b = 235; }
            // text-like stripes
            if (y % 16 >= 4 && y % 16 < 10 && x >= 16 && x < w-16 && ((x/7 + y/16) % 3 != 0)) {
                r = 255 - r/2; g = 255 - g/2; b = 30;
            }
            size_t idx = ((size_t)y * w + x) * 3;
            rgb[idx+0] = (unsigned char)r;
            rgb[idx+1] = (unsigned char)g;
            rgb[idx+2] = (unsigned char)b;
        }
    }
    return rgb;
}

int main(int argc, char **argv) {
    const char *mmproj = "<scratch>/helix-desktop/models/mmproj-LFM3-VL-2B-F16.gguf";
    const char *tmodel = "<scratch>/helix-desktop/models/LFM3-VL-2B-Q4_K_M.gguf";
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    llama_model *lmodel = llama_model_load_from_file(tmodel, mp);
    if (!lmodel) { fprintf(stderr, "failed to load text model vocab\n"); return 1; }

    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = true;
    cp.print_timings = false;
    cp.n_threads = 4;
    cp.image_min_tokens = 16; // allow testing 128x256 (32 tokens) too!
    mtmd_context *ctx = mtmd_init_from_file(mmproj, lmodel, cp);
    if (!ctx) { fprintf(stderr, "failed to init mtmd\n"); return 1; }

    struct Case { int w, h; const char *name; int runs; };
    Case cases[] = {
        {256, 256, "256x256_M64", 10},
        {512, 416, "512x416_M208", 10},
        {128, 256, "128x256_M32", 10},
    };
    for (auto &c : cases) {
        auto img = make_test_img(c.w, c.h);
        std::string ip = std::string("<scratch>/helix-desktop/runtime/img_") + c.name + ".rgb";
        std::string ep = std::string("<scratch>/helix-desktop/runtime/ref_") + c.name + ".bin";
        save_u8(ip.c_str(), img.data(), img.size());
        run_one(ctx, lmodel, c.w, c.h, img, ep.c_str(), 2, c.runs);
    }

    mtmd_free(ctx);
    llama_model_free(lmodel);
    llama_backend_free();
    return 0;
}
