#ifndef EXECUTIONER_ACTION_HEADS_H
#define EXECUTIONER_ACTION_HEADS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ACTION_MAX_HID_BITS 16
#define ACTION_MAX_TYPE_SLOTS 9
#define ACTION_MAX_TRANSITIONS 6
#define ACTION_MOTOR_HIST_DIM 23
#define ACTION_MAX_PATCHES_CAP 1024

// Exact match to training/schema.py STATE_TRANSITIONS
enum ActionTransitionId {
    ACTION_TRANS_STAY = 0,
    ACTION_TRANS_ADVANCE_CHECKLIST = 1,
    ACTION_TRANS_RETRY = 2,
    ACTION_TRANS_BACKTRACK = 3,
    ACTION_TRANS_DONE = 4,
    ACTION_TRANS_ESCALATE = 5,
};

typedef struct ActionHeadConfig {
    uint32_t d_model;
    uint32_t pointer_dim;
    uint32_t pointer_num_heads; // 1 = single-head (v3/v5), >1 (e.g. 4) = multi-head (v6)
    uint32_t subpatch_hidden;
    uint32_t present_hidden;    // 0 = disabled, >0 = unified present_head([act_hidden, attended])
    uint32_t patch_ptr_dim;     // 0 = disabled (metadata)
    uint32_t motor_hist_dim;
    uint32_t num_hid_bits;
    uint32_t num_type_slots;
    uint32_t num_transitions;
    uint32_t num_patches_total;
    uint32_t chunk_k;
} ActionHeadConfig;

typedef struct ActionHeadOutput {
    uint32_t n_patches;
    float pointer_logits[ACTION_MAX_PATCHES_CAP];
    float pointer_attn[ACTION_MAX_PATCHES_CAP];
    float subpatch_xy[2];       // in [0, 1] within argmax merged patch
    float mouse_delta[2];       // raw (dx, dy)
    float hid_logits[ACTION_MAX_HID_BITS];
    float type_slot_logits[ACTION_MAX_TYPE_SLOTS];
    float transition_logits[ACTION_MAX_TRANSITIONS];

    // Decoded outputs
    uint32_t pointer_idx;
    float pointer_conf;         // softmax prob of argmax patch
    float crop_x_norm;          // [0, 1000] relative to current crop/frame
    float crop_y_norm;          // [0, 1000] relative to current crop/frame
    uint16_t hid_mask;          // bit i set if hid_logits[i] >= 0.0f
    int type_slot;              // 0=NONE, 1..8=$S0..$S7
    int state_transition;       // enum ActionTransitionId
    float transition_conf;      // softmax prob of argmax transition
    int has_present;            // 1 if pointer.present_head is loaded
    float present_logit;        // raw logit from pointer.present_head
    float present_prob;         // sigmoid(present_logit)
} ActionHeadOutput;

typedef struct ActionHeads ActionHeads;

// Load action_heads.fp16.safetensors + head_config.json.
// If head_config_json_path is NULL, infers dimensions directly from safetensors shapes.
ActionHeads *action_heads_load(const char *safetensors_path,
                               const char *head_config_json_path);

void action_heads_destroy(ActionHeads *ah);

const ActionHeadConfig *action_heads_config(const ActionHeads *ah);

int action_heads_has_step2(const ActionHeads *ah);

// Build 23-d proprioceptive motor history vector matching training/train_executioner.py layout.
void action_heads_build_motor_vec(float prev_x_norm,
                                  float prev_y_norm,
                                  float prev_dx_norm,
                                  float prev_dy_norm,
                                  float prev_px_changed_norm,
                                  uint16_t prev_hid_mask,
                                  float checklist_cursor_norm,
                                  int is_keyframe,
                                  float *out_vec);

// Forward pass for motor_hist_enc: [motor_hist_dim] -> [d_model]
int action_heads_motor_encode(ActionHeads *ah,
                              const float *motor_hist,
                              float *out_d_model,
                              double *out_ms);

// Forward pass for head_step1 (pointer_attn, subpatch_xy, mouse_delta, hid_bitmask, type_slot, state_transition).
// patch_mask: optional array of length n_patches (1=valid, 0=masked to -1e4). May be NULL (all valid).
// grid_w, grid_h: merged patch grid dimensions for decoding crop_x_norm, crop_y_norm in [0, 1000].
int action_heads_forward_step1(ActionHeads *ah,
                               const float *act_hidden,
                               const float *patch_tokens,
                               uint32_t n_patches,
                               const uint8_t *patch_mask,
                               uint32_t grid_w,
                               uint32_t grid_h,
                               ActionHeadOutput *out,
                               double *out_ms);

int action_heads_forward_step2(ActionHeads *ah,
                               const float *act_hidden,
                               const float *patch_tokens,
                               uint32_t n_patches,
                               const uint8_t *patch_mask,
                               uint32_t grid_w,
                               uint32_t grid_h,
                               ActionHeadOutput *out,
                               double *out_ms);

// Map crop-local [0, 1000] pointer coords back to full screen pixel coords & full-screen [0, 1000].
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
                                float *out_screen_y_norm);

const char *action_heads_transition_name(int id);
const char *action_heads_hid_bit_name(int bit);
int action_heads_format_hid_names(uint16_t mask, char *buf, size_t cap);

// Optional RMSNorm helper (matches LFM3 output_norm.weight, eps=1e-5)
void action_heads_rmsnorm_rows(const float *in,
                               const float *gamma,
                               uint32_t rows,
                               uint32_t dim,
                               float eps,
                               float *out);

#ifdef __cplusplus
}
#endif

#endif
