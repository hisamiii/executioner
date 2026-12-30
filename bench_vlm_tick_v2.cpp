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
    return { sum / n, v[n / 2], v[(size_t)((n - 1) * 0.95)], v.front(), v.back() };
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
    uint32_t f_w, f_h;
};

static volatile float g_sink = 0.0f;

static inline void sync_and_touch(llama_context * lctx) {
    llama_synchronize(lctx);
    float * logits = llama_get_logits_ith(lctx, -1);
    if (logits) g_sink += logits[0];
}

// Compute a single fused embedding-only prefill pass containing ALL vision tokens
// (plus optional 1 trailing <ACT> placeholder embedding) in ONE llama_decode call!
// This eliminates the 3-4 redundant marker-chunk llama_decode launches in stock mtmd.
static int decode_fused_embd(
    llama_context * lctx,
    const std::vector<std::vector<float>> & img_embds,
    const std::vector<const mtmd_input_chunk *> & img_chunks,
    int n_embd,
    llama_pos start_pos,
    bool use_mrope,
    bool append_act_slot,
    llama_pos & out_end_pos
) {
    size_t total_vis = 0;
    for (const auto * ch : img_chunks) total_vis += mtmd_input_chunk_get_n_tokens(ch);
    int32_t n_tot = (int32_t)total_vis + (append_act_slot ? 1 : 0);

    // Note: for M-RoPE (Qwen3.5), llama_batch::pos holds 4*n_tot entries (t, x, y, z planes)
    int n_pos_dim = use_mrope ? 4 : 1;
    std::vector<float> flat_embd((size_t)n_tot * n_embd, 0.0f);
    std::vector<llama_pos> pos_buf((size_t)n_pos_dim * n_tot, 0);
    std::vector<int32_t> n_seq_id(n_tot, 1);
    std::vector<llama_seq_id> seq_id_vals(n_tot, 0);
    std::vector<llama_seq_id *> seq_id_ptrs(n_tot);
    std::vector<int8_t> logits_flag(n_tot, 0);

    size_t cursor = 0;
    llama_pos cur_pos = start_pos;
    for (size_t c = 0; c < img_chunks.size(); c++) {
        size_t nt = mtmd_input_chunk_get_n_tokens(img_chunks[c]);
        std::memcpy(flat_embd.data() + cursor * n_embd, img_embds[c].data(), nt * n_embd * sizeof(float));
        if (use_mrope) {
            const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(img_chunks[c]);
            for (size_t i = 0; i < nt; i++) {
                mtmd_decoder_pos dp = mtmd_image_tokens_get_decoder_pos(it, cur_pos, i);
                size_t idx = cursor + i;
                pos_buf[0 * n_tot + idx] = dp.t;
                pos_buf[1 * n_tot + idx] = dp.y;
                pos_buf[2 * n_tot + idx] = dp.x;
                pos_buf[3 * n_tot + idx] = dp.z;
            }
            cur_pos += mtmd_input_chunk_get_n_pos(img_chunks[c]);
        } else {
            for (size_t i = 0; i < nt; i++) {
                pos_buf[cursor + i] = cur_pos + (llama_pos)i;
            }
            cur_pos += (llama_pos)nt;
        }
        cursor += nt;
    }
    if (append_act_slot) {
        if (use_mrope) {
            pos_buf[0 * n_tot + cursor] = cur_pos;
            pos_buf[1 * n_tot + cursor] = cur_pos;
            pos_buf[2 * n_tot + cursor] = cur_pos;
            pos_buf[3 * n_tot + cursor] = 0;
        } else {
            pos_buf[cursor] = cur_pos;
        }
        cur_pos += 1;
        cursor += 1;
    }
    for (int32_t i = 0; i < n_tot; i++) seq_id_ptrs[i] = &seq_id_vals[i];
    logits_flag[n_tot - 1] = 1;

    llama_batch batch = {};
    batch.n_tokens = n_tot;
    batch.token    = nullptr;
    batch.embd     = flat_embd.data();
    batch.pos      = pos_buf.data();
    batch.n_seq_id = n_seq_id.data();
    batch.seq_id   = seq_id_ptrs.data();
    batch.logits   = logits_flag.data();

    int rc = llama_decode(lctx, batch);
    out_end_pos = cur_pos;
    return rc;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <model.gguf> <mmproj.gguf> [iters=25] [prefix_toks=600] [fa=1] [batch_vision=1] [n_threads=8]\n", argv[0]);
        return 1;
    }
    const char * model_path  = argv[1];
    const char * mmproj_path = argv[2];
    int iters        = argc > 3 ? std::atoi(argv[3]) : 25;
    int prefix_toks  = argc > 4 ? std::atoi(argv[4]) : 600;
    int fa_mode      = argc > 5 ? std::atoi(argv[5]) : 1;
    bool batch_vis   = argc > 6 ? (std::atoi(argv[6]) != 0) : true;
    int n_threads    = argc > 7 ? std::atoi(argv[7]) : 8;

    llama_log_set(null_log_cb, nullptr);
    mtmd_log_set(null_log_cb, nullptr);

    uint64_t gtt_before  = read_sysfs_u64("/sys/class/drm/card1/device/mem_info_gtt_used");
    uint64_t vram_before = read_sysfs_u64("/sys/class/drm/card1/device/mem_info_vram_used");

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;

    double t_load0 = now_ms();
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) { std::fprintf(stderr, "model load failed\n"); return 2; }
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
    if (!lctx) { std::fprintf(stderr, "ctx init failed\n"); return 3; }

    mtmd_context_params vp = mtmd_context_params_default();
    vp.use_gpu = true;
    vp.n_threads = n_threads;
    vp.warmup = false;
    vp.print_timings = false;
    vp.flash_attn_type = cparams.flash_attn_type;

    double t_vload0 = now_ms();
    mtmd_context * mctx = mtmd_init_from_file(mmproj_path, model, vp);
    if (!mctx) { std::fprintf(stderr, "mmproj load failed\n"); return 4; }
    double t_vload1 = now_ms();

    bool use_mrope = mtmd_decode_use_mrope(mctx);
    int n_embd = llama_model_n_embd_inp(model);

    std::printf("=== V2 FUSED BENCH | %s | %s (fa=%d batch_vis=%d mrope=%d) ===\n",
                model_path, mmproj_path, fa_mode, (int)batch_vis, (int)use_mrope);
    std::printf("load_llm=%.1f ms  load_mmproj=%.1f ms\n", t_load1 - t_load0, t_vload1 - t_vload0);

    // Tokenize realistic pinned desktop prefix
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::string prefix_text =
        "System: You are Helix-S1, a 60Hz visuomotor desktop agent.\n"
        "Goal: Open settings, switch display scale to 150%, confirm dialog.\n"
        "Checklist:\n[x] 1. Launch app launcher\n[>] 2. Click Settings icon\n[ ] 3. Select Displays\n[ ] 4. Set Scale 150%\n[ ] 5. Click Apply\n"
        "Recent actions:\n";
    for (int i = 0; i < 65; i++) {
        prefix_text += "t-" + std::to_string(65 - i) + ": move(640,380) key=none px=1.4%\n";
    }
    std::vector<llama_token> ptoks(prefix_text.size() + 16);
    int n_ptoks = llama_tokenize(vocab, prefix_text.c_str(), (int)prefix_text.size(), ptoks.data(), (int)ptoks.size(), true, false);
    if (n_ptoks > prefix_toks) n_ptoks = prefix_toks;
    ptoks.resize(n_ptoks);

    // Warmup + timed synchronized prefix prefill
    llama_batch pbatch = llama_batch_init(n_ptoks, 0, 1);
    for (int i = 0; i < n_ptoks; i++) {
        pbatch.token[i] = ptoks[i]; pbatch.pos[i] = i;
        pbatch.n_seq_id[i] = 1; pbatch.seq_id[i][0] = 0;
        pbatch.logits[i] = (i == n_ptoks - 1);
    }
    pbatch.n_tokens = n_ptoks;
    // Run once for shader warmup, then clear and time synced prefill
    llama_decode(lctx, pbatch);
    sync_and_touch(lctx);
    llama_memory_t mem = llama_get_memory(lctx);
    llama_memory_clear(mem, true);
    double tp0 = now_ms();
    llama_decode(lctx, pbatch);
    sync_and_touch(lctx);
    double tp1 = now_ms();
    llama_batch_free(pbatch);
    llama_pos prefix_pos = n_ptoks;
    std::printf("prefix_tokens=%d  synced_prefix_prefill=%.2f ms (%.0f tok/s)\n",
                n_ptoks, tp1 - tp0, n_ptoks * 1000.0 / (tp1 - tp0));

    // Snapshot state
    std::vector<uint8_t> state_snap(llama_state_seq_get_size(lctx, 0));
    size_t got = llama_state_seq_get_data(lctx, state_snap.data(), state_snap.size(), 0);
    state_snap.resize(got);
    std::printf("state_snap_bytes=%.2f MB\n", got / (1024.0 * 1024.0));

    auto reset_to_prefix = [&]() -> double {
        double t0 = now_ms();
        llama_memory_clear(mem, true);
        llama_state_seq_set_data(lctx, state_snap.data(), state_snap.size(), 0);
        return now_ms() - t0;
    };

    // Synchronized pure text decode (1, 4, 8 tokens)
    {
        llama_token tok = ptoks.back();
        llama_batch tb = llama_batch_init(1, 0, 1);
        auto run_tg = [&](int k) {
            std::vector<double> ts;
            for (int r = 0; r < iters + 5; r++) {
                reset_to_prefix();
                double t0 = now_ms();
                for (int j = 0; j < k; j++) {
                    tb.token[0] = tok; tb.pos[0] = prefix_pos + j;
                    tb.n_seq_id[0] = 1; tb.seq_id[0][0] = 0; tb.logits[0] = (j == k - 1); tb.n_tokens = 1;
                    llama_decode(lctx, tb);
                }
                sync_and_touch(lctx);
                double t1 = now_ms();
                if (r >= 5) ts.push_back(t1 - t0);
            }
            return calc_stats(ts);
        };
        Stats s1 = run_tg(1), s4 = run_tg(4), s8 = run_tg(8);
        std::printf("SYNCED TEXT-ONLY (cached %d): 1tok=%.2f/%.2f ms | 4tok=%.2f/%.2f ms | 8tok=%.2f/%.2f ms (p50/p95)\n",
                    prefix_pos, s1.p50, s1.p95, s4.p50, s4.p95, s8.p50, s8.p95);
        llama_batch_free(tb);
    }

    // Crop configs from ultra-lean to 512g
    std::vector<CropCfg> cfgs = {
        { "192g_only", 192, 192,   0,   0 },
        { "224g_only", 224, 224,   0,   0 },
        { "256g_only", 256, 256,   0,   0 },
        { "256g+192f", 256, 256, 192, 192 },
        { "320g+192f", 320, 320, 192, 192 },
        { "384g_only", 384, 384,   0,   0 },
        { "384g+224f", 384, 384, 224, 224 },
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
        if (mtmd_tokenize(mctx, chunks, &inp, bmps.data(), bmps.size()) != 0) {
            std::printf("CFG %-10s tokenize failed\n", cfg.name);
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bmp_g);
            if (bmp_f) mtmd_bitmap_free(bmp_f);
            continue;
        }

        std::vector<const mtmd_input_chunk *> img_chunks;
        size_t total_vis_toks = 0;
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
            const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                total_vis_toks += mtmd_input_chunk_get_n_tokens(ch);
                img_chunks.push_back(ch);
            }
        }
        std::vector<std::vector<float>> embd_cache(img_chunks.size());

        auto encode_all = [&]() -> bool {
            if (batch_vis && img_chunks.size() > 1) {
                mtmd_batch * mb = mtmd_batch_init(mctx);
                bool can_batch = true;
                for (auto * ch : img_chunks) {
                    if (mtmd_batch_add_chunk(mb, ch) != 0) { can_batch = false; break; }
                }
                if (can_batch && mtmd_batch_encode(mb) == 0) {
                    for (size_t c = 0; c < img_chunks.size(); c++) {
                        float * out = mtmd_batch_get_output_embd(mb, img_chunks[c]);
                        size_t nt = mtmd_input_chunk_get_n_tokens(img_chunks[c]);
                        embd_cache[c].assign(out, out + nt * n_embd);
                    }
                    mtmd_batch_free(mb);
                    return true;
                }
                mtmd_batch_free(mb);
            }
            for (size_t c = 0; c < img_chunks.size(); c++) {
                if (mtmd_encode_chunk(mctx, img_chunks[c]) != 0) return false;
                float * out = mtmd_get_output_embd(mctx);
                size_t nt = mtmd_input_chunk_get_n_tokens(img_chunks[c]);
                embd_cache[c].assign(out, out + nt * n_embd);
            }
            return true;
        };

        // Warmup 4
        bool ok = true;
        for (int w = 0; w < 4; w++) {
            reset_to_prefix();
            if (!encode_all()) { ok = false; break; }
            llama_pos np = prefix_pos;
            if (decode_fused_embd(lctx, embd_cache, img_chunks, n_embd, prefix_pos, use_mrope, true, np) != 0) { ok = false; break; }
            sync_and_touch(lctx);
        }
        if (!ok) {
            std::printf("CFG %-10s FAILED during warmup\n", cfg.name);
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bmp_g);
            if (bmp_f) mtmd_bitmap_free(bmp_f);
            continue;
        }

        // Timed runs (100% synchronized!)
        std::vector<double> t_venc, t_fpref, t_d1, t_d4, t_d8, t_e2e_fused, t_e2e1, t_e2e4, t_e2e8;
        for (int r = 0; r < iters; r++) {
            reset_to_prefix();

            double te0 = now_ms();
            encode_all();
            double te1 = now_ms();

            // Fused single-batch prefill of all vision tokens + 1 <ACT> query slot!
            double tp0 = now_ms();
            llama_pos np = prefix_pos;
            decode_fused_embd(lctx, embd_cache, img_chunks, n_embd, prefix_pos, use_mrope, true, np);
            sync_and_touch(lctx);
            double tp1 = now_ms();

            // Optional extra sequential decode tokens (1, 4, 8)
            double td0 = now_ms();
            double td1 = td0, td4 = td0, td8 = td0;
            llama_token tok = ptoks.back();
            for (int j = 0; j < 8; j++) {
                db1.token[0] = tok; db1.pos[0] = np + j;
                db1.n_seq_id[0] = 1; db1.seq_id[0][0] = 0;
                db1.logits[0] = 1; db1.n_tokens = 1;
                llama_decode(lctx, db1);
                if (j == 0) { sync_and_touch(lctx); td1 = now_ms(); }
                if (j == 3) { sync_and_touch(lctx); td4 = now_ms(); }
                if (j == 7) { sync_and_touch(lctx); td8 = now_ms(); }
            }

            double ve = te1 - te0;
            double fp = tp1 - tp0;
            double d1 = td1 - td0;
            double d4 = td4 - td0;
            double d8 = td8 - td0;
            t_venc.push_back(ve);
            t_fpref.push_back(fp);
            t_d1.push_back(d1);
            t_d4.push_back(d4);
            t_d8.push_back(d8);
            t_e2e_fused.push_back(ve + fp);
            t_e2e1.push_back(ve + fp + d1);
            t_e2e4.push_back(ve + fp + d4);
            t_e2e8.push_back(ve + fp + d8);
        }

        Stats sv = calc_stats(t_venc), sp = calc_stats(t_fpref);
        Stats sd1 = calc_stats(t_d1), sd4 = calc_stats(t_d4), sd8 = calc_stats(t_d8);
        Stats sf = calc_stats(t_e2e_fused), s1 = calc_stats(t_e2e1), s4 = calc_stats(t_e2e4), s8 = calc_stats(t_e2e8);
        std::printf("%-10s vis=%3zu | venc=%5.2f/%5.2f | fpref(+ACT)=%5.2f/%5.2f | d1=%4.2f d4=%5.2f d8=%5.2f | E2E_fused=%5.2f/%5.2f (%4.1f Hz) | +1tok=%5.2f (%4.1f Hz) | +4tok=%5.2f (%4.1f Hz) | +8tok=%5.2f (%4.1f Hz)\n",
                    cfg.name, total_vis_toks,
                    sv.p50, sv.p95, sp.p50, sp.p95,
                    sd1.p50, sd4.p50, sd8.p50,
                    sf.p50, sf.p95, 1000.0 / sf.p50,
                    s1.p50, 1000.0 / s1.p50,
                    s4.p50, 1000.0 / s4.p50,
                    s8.p50, 1000.0 / s8.p50);

        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bmp_g);
        if (bmp_f) mtmd_bitmap_free(bmp_f);
    }

    llama_batch_free(db1);
    long rss_kb = read_proc_kb("VmRSS:");
    long hwm_kb = read_proc_kb("VmHWM:");
    uint64_t gtt_after  = read_sysfs_u64("/sys/class/drm/card1/device/mem_info_gtt_used");
    uint64_t vram_after = read_sysfs_u64("/sys/class/drm/card1/device/mem_info_vram_used");
    std::printf("MEM: VmRSS=%.1f MB VmHWM=%.1f MB GTT_delta=%+.1f MB VRAM_delta=%+.1f MB\n",
                rss_kb / 1024.0, hwm_kb / 1024.0,
                (double)((int64_t)gtt_after - (int64_t)gtt_before) / (1024.0 * 1024.0),
                (double)((int64_t)vram_after - (int64_t)vram_before) / (1024.0 * 1024.0));

    mtmd_free(mctx);
    llama_free(lctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
