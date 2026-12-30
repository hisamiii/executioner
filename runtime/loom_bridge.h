#ifndef LOOM_BRIDGE_H
#define LOOM_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Native LFM3-VL-2B <|image|> token ID (unused in ordinary text; sentinel in
// runtime/lfm3_vision_overlay/program/model.loom so embedding lookup skips
// overwriting model->state.residual[row]).
#define LOOM_BRIDGE_VIS_SENTINEL_ID 125030
#define LOOM_BRIDGE_HIDDEN_DIM 2048

typedef struct LoomBridge LoomBridge;

// Load LFM3-VL-2B-loom overlay in-process on the specified HAL device URI
// (e.g. "amdgpu://?completion_spin_ns=4294967295") with fixed pool backing.
LoomBridge *loom_bridge_create(const char *overlay_dir,
                               const char *weights_gguf_path,
                               const char *tokenizer_json_path,
                               const char *device_uri,
                               size_t prefill_cap,
                               size_t context_cap);

void loom_bridge_destroy(LoomBridge *b);

// Reset row 0 position and state to 0 (fast, zero allocation).
int loom_bridge_reset(LoomBridge *b);

// Inject raw float[n_vis, 2048] embeddings directly into model->state.residual,
// optionally append trailing text tokens (n_vis + n_extra <= prefill_cap),
// and execute prefill + 1st token prediction in-process.
// If out_last_hidden != NULL, reads back 2048 floats for row (n_vis+n_extra-1).
int loom_bridge_prefill_vision(LoomBridge *b,
                               const float *vis_emb, size_t n_vis,
                               const int32_t *extra_tokens, size_t n_extra,
                               int32_t *out_token,
                               float *out_last_hidden,
                               double *out_inject_ms,
                               double *out_fwd_ms);

// Text-only prefill + 1st token prediction (no vision injection).
int loom_bridge_prefill_text(LoomBridge *b,
                             const int32_t *tokens, size_t n_tokens,
                             int32_t *out_token,
                             float *out_last_hidden,
                             double *out_fwd_ms);

// 1-step autoregressive decode consuming the previously predicted token.
int loom_bridge_decode_step(LoomBridge *b, int32_t *out_token, double *out_dec_ms);

// Inject raw float[n_vis, 2048] embeddings directly into model->state.residual,
// optionally append a single motor_tok[2048] row (sentinel 125030) and/or trailing text tokens,
// run prefill + 1st token prediction, and read back post-LLM hidden states:
//   - if out_vis_hidden != NULL, copies [n_vis, 2048] post-LLM visual patch states
//   - if out_last_hidden != NULL, copies [2048] last-token hidden state
//   - if apply_output_norm != 0, applies LFM3 output_norm.weight RMSNorm (eps=1e-5) to readback states.
// Note: out_read_ms measures hidden-state readback (+ optional RMSNorm) separately from fwd_ms.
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
                                  double *out_read_ms);

// Copies contiguous hidden state rows [start_row .. start_row+n_rows-1] from model->state.residual.
int loom_bridge_read_hidden_range(LoomBridge *b,
                                  size_t start_row,
                                  size_t n_rows,
                                  float *out_buf,
                                  int apply_output_norm,
                                  double *out_read_ms);

// Copies current hidden state row from model->state.residual (2048 floats).
int loom_bridge_read_hidden_row(LoomBridge *b, size_t row_idx, float *out_2048);

// Returns pointer to loaded output_norm.weight[2048] (or NULL if unavailable).
const float *loom_bridge_output_norm_weights(const LoomBridge *b);

// Returns current row 0 consumed position.
size_t loom_bridge_position(const LoomBridge *b);

#ifdef __cplusplus
}
#endif

#endif
