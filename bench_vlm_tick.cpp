#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <sys/resource.h>
#include <vector>

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static long read_proc_kb(const char * key) {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind(key, 0) == 0) {
            long val = 0;
            std::sscanf(line.c_str() + std::strlen(key), "%ld", &val);
            return val;
        }
    }
    return -1;
}

static uint64_t read_sysfs_u64(const char * path) {
    std::ifstream f(path);
    uint64_t v = 0;
    if (f >> v) return v;
    return 0;
}

struct Stats {
    double mean, p50, p95, min, max;
};

static Stats calc_stats(std::vector<double> v) {
    if (v.empty()) return {0, 0, 0, 0, 0};
    std::sort(v.begin(), v.end());
    double sum = std::accumulate(v.begin(), v.end(), 0.0);
    size_t n = v.size();
    return {
        sum / n,
        v[n / 2],
        v[(size_t)((n - 1) * 0.95)],
        v.front(),
        v.back()
    };
}

static std::vector<unsigned char> make_synth_rgb(uint32_t w, uint32_t h, uint32_t seed) {
    std::vector<unsigned char> buf((size_t)w * h * 3);
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            size_t i = ((size_t)y * w + x) * 3;
            buf[i + 0] = (unsigned char)((x * 3 + seed) & 255);
            buf[i + 1] = (unsigned char)((y * 5 + seed * 2) & 255);
            buf[i + 2] = (unsigned char)(((x ^ y) + seed * 3) & 255);
        }
    }
    return buf;
}

static void null_log_cb(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

struct CropCfg {
    const char * name;
    uint32_t g_w, g_h;
    uint32_t f_w, f_h; // 0 = single image
};

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <model.gguf> <mmproj.gguf> [iters=25] [prefix_toks=600] [n_threads=8] [fa=1] [cpu_vision=0]\n", argv[0]);
        return 1;
    }
    const char * model_path  = argv[1];
    const char * mmproj_path = argv[2];
    int iters       = argc > 3 ? std::atoi(argv[3]) : 25;
    int prefix_toks = argc > 4 ? std::atoi(argv[4]) : 600;
    int n_threads   = argc > 5 ? std::atoi(argv[5]) : 8;
    int fa_mode     = argc > 6 ? std::atoi(argv[6]) : 1; // 1=enabled, 0=disabled, -1=auto
    bool cpu_vision = argc > 7 ? (std::atoi(argv[7]) != 0) : false;

    llama_log_set(null_log_cb, nullptr);
    mtmd_log_set(null_log_cb, nullptr);

    uint64_t gtt_before  = read_sysfs_u64("/sys/class/drm/card1/device/mem_info_gtt_used");
    uint64_t vram_before = read_sysfs_u64("/sys/class/drm/card1/device/mem_info_vram_used");

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;

    double t_load0 = now_ms();
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        std::fprintf(stderr, "Failed to load model: %s\n", model_path);
        return 2;
    }
    double t_load1 = now_ms();

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 2048;
    cparams.n_batch = 1024;
    cparams.n_ubatch = 1024;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.flash_attn_type = fa_mode == 1 ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                            : fa_mode == 0 ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                            : LLAMA_FLASH_ATTN_TYPE_AUTO;

    llama_context * lctx = llama_init_from_model(model, cparams);
    if (!lctx) {
        std::fprintf(stderr, "Failed to create llama_context\n");
        llama_model_free(model);
        return 3;
    }

    mtmd_context_params vp = mtmd_context_params_default();
    vp.use_gpu = !cpu_vision;
    vp.n_threads = n_threads;
    vp.warmup = false;
    vp.print_timings = false;
    vp.flash_attn_type = cparams.flash_attn_type;

    double t_vload0 = now_ms();
    mtmd_context * mctx = mtmd_init_from_file(mmproj_path, model, vp);
    if (!mctx) {
        std::fprintf(stderr, "Failed to load mmproj: %s\n", mmproj_path);
        llama_free(lctx);
        llama_model_free(model);
        return 4;
    }
    double t_vload1 = now_ms();

    bool use_mrope = mtmd_decode_use_mrope(mctx);
    bool use_non_causal = mtmd_decode_use_non_causal(mctx, nullptr);

    std::printf("=== MODEL: %s | MMPROJ: %s ===\n", model_path, mmproj_path);
    std::printf("load_llm=%.1f ms  load_mmproj=%.1f ms  mrope=%d  non_causal=%d  fa=%d  gpu_vision=%d  n_threads=%d\n",
                t_load1 - t_load0, t_vload1 - t_vload0, (int)use_mrope, (int)use_non_causal, fa_mode, (int)!cpu_vision, n_threads);

    // Build a realistic pinned desktop prefix (~prefix_toks tokens)
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::string prefix_text =
        "System: You are Helix-S1, a 60Hz visuomotor desktop agent.\n"
        "Goal: Open settings, switch display scale to 150%, confirm dialog.\n"
        "Checklist:\n[x] 1. Launch app launcher\n[>] 2. Click Settings icon\n[ ] 3. Select Displays\n[ ] 4. Set Scale 150%\n[ ] 5. Click Apply\n"
        "Recent actions (action, px_changed%):\n";
    for (int i = 0; i < 60; i++) {
        prefix_text += "t-" + std::to_string(60 - i) + ": move(640,380) key=none px=1.4%\n";
    }
    std::vector<llama_token> ptoks(prefix_text.size() + 16);
    int n_ptoks = llama_tokenize(vocab, prefix_text.c_str(), (int)prefix_text.size(), ptoks.data(), (int)ptoks.size(), true, false);
    if (n_ptoks < 0) n_ptoks = 0;
    if (n_ptoks > prefix_toks) n_ptoks = prefix_toks;
    ptoks.resize(n_ptoks);

    // Prefill the pinned prefix ONCE
    llama_batch pbatch = llama_batch_init(std::max(1, n_ptoks), 0, 1);
    llama_pos prefix_pos = 0;
    {
        // Actually decode manually with positions
        for (int i = 0; i < n_ptoks; i++) {
            pbatch.token[i] = ptoks[i];
            pbatch.pos[i] = i;
            pbatch.n_seq_id[i] = 1;
            pbatch.seq_id[i][0] = 0;
            pbatch.logits[i] = (i == n_ptoks - 1);
        }
        pbatch.n_tokens = n_ptoks;
        double tp0 = now_ms();
        int rc = llama_decode(lctx, pbatch);
        double tp1 = now_ms();
        if (rc != 0) {
            std::fprintf(stderr, "prefix decode failed: %d\n", rc);
            return 5;
        }
        prefix_pos = n_ptoks;
        std::printf("prefix_tokens=%d  initial_prefix_prefill=%.2f ms\n", n_ptoks, tp1 - tp0);
    }
    llama_batch_free(pbatch);

    // Test whether llama_memory_seq_rm works for partial truncation (recurrent/SSM models may fail)
    llama_memory_t mem = llama_get_memory(lctx);
    bool can_seq_rm = llama_memory_can_shift(mem);
    std::vector<uint8_t> state_snap;
    {
        // Always test removing a dummy suffix after decoding 1 probe token
        llama_token probe_tok = ptoks.empty() ? 1 : ptoks.back();
        llama_batch pb = llama_batch_init(1, 0, 1);
        pb.token[0] = probe_tok; pb.pos[0] = prefix_pos; pb.n_seq_id[0] = 1; pb.seq_id[0][0] = 0; pb.logits[0] = 1; pb.n_tokens = 1;
        llama_decode(lctx, pb);
        bool rm_ok = llama_memory_seq_rm(mem, 0, prefix_pos, -1);
        llama_batch_free(pb);
        can_seq_rm = rm_ok;
        if (!can_seq_rm) {
            // Re-init context & re-prefill cleanly, then snapshot state
            llama_free(lctx);
            lctx = llama_init_from_model(model, cparams);
            mem = llama_get_memory(lctx);
            llama_batch pb2 = llama_batch_init(n_ptoks, 0, 1);
            for (int i = 0; i < n_ptoks; i++) {
                pb2.token[i] = ptoks[i]; pb2.pos[i] = i; pb2.n_seq_id[i] = 1; pb2.seq_id[i][0] = 0; pb2.logits[i] = (i == n_ptoks - 1);
            }
            pb2.n_tokens = n_ptoks;
            llama_decode(lctx, pb2);
            llama_batch_free(pb2);
        }
        // Snapshot even if seq_rm worked, just to report size
        size_t ssz = llama_state_seq_get_size(lctx, 0);
        state_snap.resize(ssz);
        size_t got = llama_state_seq_get_data(lctx, state_snap.data(), state_snap.size(), 0);
        state_snap.resize(got);
        std::printf("kv_reuse_mode=%s  state_snap_bytes=%.2f MB\n",
                    can_seq_rm ? "seq_rm" : "state_restore", got / (1024.0 * 1024.0));
    }

    auto reset_to_prefix = [&]() -> double {
        double t0 = now_ms();
        if (can_seq_rm) {
            llama_memory_seq_rm(mem, 0, prefix_pos, -1);
        } else {
            llama_memory_clear(mem, true);
            llama_state_seq_set_data(lctx, state_snap.data(), state_snap.size(), 0);
        }
        return now_ms() - t0;
    };

    // Quick pure text decode microbench (1-tok, 4-tok, 8-tok on cached prefix, NO vision)
    {
        llama_token tok = ptoks.empty() ? 1 : ptoks.back();
        llama_batch tb = llama_batch_init(1, 0, 1);
        auto run_tg = [&](int k) {
            std::vector<double> ts;
            for (int r = 0; r < iters + 5; r++) {
                reset_to_prefix();
                double t0 = now_ms();
                for (int j = 0; j < k; j++) {
                    tb.token[0] = tok; tb.pos[0] = prefix_pos + j;
                    tb.n_seq_id[0] = 1; tb.seq_id[0][0] = 0; tb.logits[0] = 1; tb.n_tokens = 1;
                    if (llama_decode(lctx, tb) != 0) break;
                }
                double t1 = now_ms();
                if (r >= 5) ts.push_back(t1 - t0);
            }
            return calc_stats(ts);
        };
        Stats s1 = run_tg(1), s4 = run_tg(4), s8 = run_tg(8);
        std::printf("TEXT-ONLY (cached %d tok): 1tok p50=%.2f p95=%.2f ms | 4tok p50=%.2f p95=%.2f ms | 8tok p50=%.2f p95=%.2f ms\n",
                    prefix_pos, s1.p50, s1.p95, s4.p50, s4.p95, s8.p50, s8.p95);
        llama_batch_free(tb);
    }

    // Foveated crop configs to sweep
    std::vector<CropCfg> cfgs = {
        { "256g+192f", 256, 256, 192, 192 },
        { "384g+224f", 384, 384, 224, 224 },
        { "384g_only", 384, 384,   0,   0 },
        { "512g_only", 512, 512,   0,   0 },
    };

    const char * marker = mtmd_get_marker(mctx);
    llama_batch db1 = llama_batch_init(1, 0, 1);

    for (const auto & cfg : cfgs) {
        auto img_g = make_synth_rgb(cfg.g_w, cfg.g_h, 13);
        mtmd_bitmap * bmp_g = mtmd_bitmap_init(cfg.g_w, cfg.g_h, img_g.data());
        std::vector<unsigned char> img_f;
        mtmd_bitmap * bmp_f = nullptr;
        std::string prompt;
        std::vector<const mtmd_bitmap *> bmps;
        if (cfg.f_w > 0) {
            img_f = make_synth_rgb(cfg.f_w, cfg.f_h, 42);
            bmp_f = mtmd_bitmap_init(cfg.f_w, cfg.f_h, img_f.data());
            prompt = std::string(marker) + marker;
            bmps = { bmp_g, bmp_f };
        } else {
            prompt = std::string(marker);
            bmps = { bmp_g };
        }

        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        mtmd_input_text inp = { prompt.c_str(), prompt.size(), false, true };
        int32_t trc = mtmd_tokenize(mctx, chunks, &inp, bmps.data(), bmps.size());
        if (trc != 0) {
            std::printf("CFG %-10s tokenize failed (%d)\n", cfg.name, trc);
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bmp_g);
            if (bmp_f) mtmd_bitmap_free(bmp_f);
            continue;
        }

        size_t n_chunks = mtmd_input_chunks_size(chunks);
        size_t total_vis_toks = 0;
        size_t total_all_toks = 0;
        std::vector<const mtmd_input_chunk *> img_chunks;
        for (size_t i = 0; i < n_chunks; i++) {
            const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
            size_t nt = mtmd_input_chunk_get_n_tokens(ch);
            total_all_toks += nt;
            if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                total_vis_toks += nt;
                img_chunks.push_back(ch);
            }
        }

        int n_embd = llama_model_n_embd_inp(model);
        std::vector<std::vector<float>> embd_cache(img_chunks.size());

        // Warmup 3 iterations
        for (int w = 0; w < 3; w++) {
            reset_to_prefix();
            for (size_t c = 0; c < img_chunks.size(); c++) {
                mtmd_encode_chunk(mctx, img_chunks[c]);
                float * out = mtmd_get_output_embd(mctx);
                size_t nt = mtmd_input_chunk_get_n_tokens(img_chunks[c]);
                embd_cache[c].assign(out, out + nt * n_embd);
            }
            llama_pos np = prefix_pos;
            for (size_t i = 0; i < n_chunks; i++) {
                const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
                if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                    size_t ci = 0;
                    for (size_t k = 0; k < img_chunks.size(); k++) if (img_chunks[k] == ch) ci = k;
                    llama_pos new_np = np;
                    mtmd_helper_decode_image_chunk(mctx, lctx, ch, embd_cache[ci].data(), np, 0, cparams.n_batch, &new_np, nullptr, nullptr);
                    np = new_np;
                } else {
                    llama_pos new_np = np;
                    mtmd_helper_eval_chunk_single(mctx, lctx, ch, np, 0, cparams.n_batch, false, &new_np);
                    np = new_np;
                }
            }
            db1.token[0] = ptoks.empty() ? 1 : ptoks.back();
            db1.pos[0] = np; db1.n_seq_id[0] = 1; db1.seq_id[0][0] = 0; db1.logits[0] = 1; db1.n_tokens = 1;
            llama_decode(lctx, db1);
        }

        // Timed runs
        std::vector<double> t_reset, t_venc, t_vpref, t_d1, t_d4, t_d8, t_e2e1, t_e2e4, t_e2e8;
        bool failed = false;
        for (int r = 0; r < iters; r++) {
            double tr = reset_to_prefix();
            t_reset.push_back(tr);

            // 1. Vision encode (all image chunks)
            double te0 = now_ms();
            for (size_t c = 0; c < img_chunks.size(); c++) {
                if (mtmd_encode_chunk(mctx, img_chunks[c]) != 0) { failed = true; break; }
                float * out = mtmd_get_output_embd(mctx);
                size_t nt = mtmd_input_chunk_get_n_tokens(img_chunks[c]);
                embd_cache[c].assign(out, out + nt * n_embd);
            }
            double te1 = now_ms();
            if (failed) break;

            // 2. Backbone vision prefill (chunks: image embeddings + marker tokens)
            double tp0 = now_ms();
            llama_pos np = prefix_pos;
            for (size_t i = 0; i < n_chunks; i++) {
                const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
                if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                    size_t ci = 0;
                    for (size_t k = 0; k < img_chunks.size(); k++) if (img_chunks[k] == ch) ci = k;
                    llama_pos new_np = np;
                    if (mtmd_helper_decode_image_chunk(mctx, lctx, ch, embd_cache[ci].data(), np, 0, cparams.n_batch, &new_np, nullptr, nullptr) != 0) { failed = true; break; }
                    np = new_np;
                } else {
                    llama_pos new_np = np;
                    if (mtmd_helper_eval_chunk_single(mctx, lctx, ch, np, 0, cparams.n_batch, false, &new_np) != 0) { failed = true; break; }
                    np = new_np;
                }
            }
            double tp1 = now_ms();
            if (failed) break;

            // 3. Decode 8 tokens sequentially, timestamping at 1, 4, 8
            double td0 = now_ms();
            double td1 = td0, td4 = td0, td8 = td0;
            llama_token tok = ptoks.empty() ? 1 : ptoks.back();
            for (int j = 0; j < 8; j++) {
                db1.token[0] = tok;
                db1.pos[0] = np + j;
                db1.n_seq_id[0] = 1;
                db1.seq_id[0][0] = 0;
                db1.logits[0] = 1;
                db1.n_tokens = 1;
                if (llama_decode(lctx, db1) != 0) { failed = true; break; }
                double tnow = now_ms();
                if (j == 0) td1 = tnow;
                if (j == 3) td4 = tnow;
                if (j == 7) td8 = tnow;
            }
            if (failed) break;

            double ve = te1 - te0;
            double vp_ms = tp1 - tp0;
            double d1 = td1 - td0;
            double d4 = td4 - td0;
            double d8 = td8 - td0;
            t_venc.push_back(ve);
            t_vpref.push_back(vp_ms);
            t_d1.push_back(d1);
            t_d4.push_back(d4);
            t_d8.push_back(d8);
            t_e2e1.push_back(ve + vp_ms + d1);
            t_e2e4.push_back(ve + vp_ms + d4);
            t_e2e8.push_back(ve + vp_ms + d8);
        }

        if (failed) {
            std::printf("CFG %-10s FAILED during eval\n", cfg.name);
        } else {
            Stats sv = calc_stats(t_venc), sp = calc_stats(t_vpref);
            Stats sd1 = calc_stats(t_d1), sd4 = calc_stats(t_d4), sd8 = calc_stats(t_d8);
            Stats se0 = calc_stats([&](){ std::vector<double> x; for (size_t i=0;i<t_venc.size();i++) x.push_back(t_venc[i]+t_vpref[i]); return x; }());
            Stats se1 = calc_stats(t_e2e1), se4 = calc_stats(t_e2e4), se8 = calc_stats(t_e2e8);
            Stats sr = calc_stats(t_reset);
            std::printf("\nCFG %-10s | vis_tok=%zu total_tok=%zu (chunks=%zu)\n", cfg.name, total_vis_toks, total_all_toks, n_chunks);
            std::printf("  reset_kv     : p50=%6.2f ms  p95=%6.2f ms\n", sr.p50, sr.p95);
            std::printf("  vision_enc   : p50=%6.2f ms  p95=%6.2f ms  (mean=%.2f)\n", sv.p50, sv.p95, sv.mean);
            std::printf("  vis_prefill  : p50=%6.2f ms  p95=%6.2f ms  (mean=%.2f)\n", sp.p50, sp.p95, sp.mean);
            std::printf("  decode_1tok  : p50=%6.2f ms  p95=%6.2f ms  (mean=%.2f)\n", sd1.p50, sd1.p95, sd1.mean);
            std::printf("  decode_4tok  : p50=%6.2f ms  p95=%6.2f ms  (mean=%.2f)\n", sd4.p50, sd4.p95, sd4.mean);
            std::printf("  decode_8tok  : p50=%6.2f ms  p95=%6.2f ms  (mean=%.2f)\n", sd8.p50, sd8.p95, sd8.mean);
            std::printf("  E2E 0-extra  : p50=%6.2f ms  p95=%6.2f ms  (%.1f Hz)\n", se0.p50, se0.p95, 1000.0 / se0.p50);
            std::printf("  E2E 1-tok    : p50=%6.2f ms  p95=%6.2f ms  (%.1f Hz)\n", se1.p50, se1.p95, 1000.0 / se1.p50);
            std::printf("  E2E 4-tok    : p50=%6.2f ms  p95=%6.2f ms  (%.1f Hz)\n", se4.p50, se4.p95, 1000.0 / se4.p50);
            std::printf("  E2E 8-tok    : p50=%6.2f ms  p95=%6.2f ms  (%.1f Hz)\n", se8.p50, se8.p95, 1000.0 / se8.p50);
        }

        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bmp_g);
        if (bmp_f) mtmd_bitmap_free(bmp_f);
    }

    llama_batch_free(db1);

    long rss_kb = read_proc_kb("VmRSS:");
    long hwm_kb = read_proc_kb("VmHWM:");
    uint64_t gtt_after  = read_sysfs_u64("/sys/class/drm/card1/device/mem_info_gtt_used");
    uint64_t vram_after = read_sysfs_u64("/sys/class/drm/card1/device/mem_info_vram_used");
    double gtt_delta_mb = (double)((int64_t)gtt_after - (int64_t)gtt_before) / (1024.0 * 1024.0);
    double vram_delta_mb = (double)((int64_t)vram_after - (int64_t)vram_before) / (1024.0 * 1024.0);
    std::printf("\nMEM: VmRSS=%.1f MB  VmHWM=%.1f MB  GTT_used=%.1f MB (delta %+.1f MB)  VRAM_used=%.1f MB (delta %+.1f MB)\n",
                rss_kb / 1024.0, hwm_kb / 1024.0, gtt_after / (1024.0 * 1024.0), gtt_delta_mb,
                vram_after / (1024.0 * 1024.0), vram_delta_mb);

    mtmd_free(mctx);
    llama_free(lctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
