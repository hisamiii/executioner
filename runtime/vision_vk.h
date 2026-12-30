#ifndef VISION_VK_H
#define VISION_VK_H

#include <stdint.h>
#include <stddef.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VisionVK VisionVK;

typedef struct VisionTiming {
    double wall_ms;   // host submit -> fence wait complete
    double gpu_ms;    // VkQueryPool device timestamp delta
} VisionTiming;

// Attach to an existing Vulkan context (zero-copy sharing with crop_diff_patch.spv)
VisionVK *vision_vk_create_attached(
    VkInstance inst,
    VkPhysicalDevice phys,
    VkDevice dev,
    VkQueue queue,
    uint32_t queue_family,
    const char *gguf_path,
    const char *shader_dir,
    uint32_t max_tokens_merged // e.g. 256 (max raw patches = max_tokens_merged * 4)
);

// Standalone helper (creates its own Vulkan instance/device/queue)
VisionVK *vision_vk_create_standalone(
    const char *gguf_path,
    const char *shader_dir,
    uint32_t max_tokens_merged
);

void vision_vk_destroy(VisionVK *v);

// Upload planar CHW float32 RGB image (img_w * img_h * 3 floats) into internal input buffer.
void vision_vk_upload_rgb(VisionVK *v, const float *chw_rgb, uint32_t img_w, uint32_t img_h);

// Record & submit vision encode reading from an external planar CHW float32 buffer (e.g. crop_diff_patch fovea_rgb).
// If ext_rgb == VK_NULL_HANDLE, reads from internal uploaded buffer.
// Output embeddings are written to host-visible mapped buffer returned by vision_vk_output_ptr().
int vision_vk_encode(
    VisionVK *v,
    VkBuffer ext_rgb,
    VkDeviceSize ext_rgb_size,
    uint32_t img_w,
    uint32_t img_h,
    float pix_scale,
    float pix_bias,
    VisionTiming *timing_out
);

const float *vision_vk_output_ptr(const VisionVK *v);
VkBuffer vision_vk_output_buf(const VisionVK *v);
size_t vision_vk_weight_bytes(const VisionVK *v);
size_t vision_vk_scratch_bytes(const VisionVK *v);

// Helper to append the vision encode commands into an external command buffer (for fused single-submit pipeline).
// Caller must ensure ext_rgb is already filled and barrier'd for SHADER_READ before calling.
int vision_vk_record(
    VisionVK *v,
    VkCommandBuffer cmd,
    VkBuffer ext_rgb,
    VkDeviceSize ext_rgb_size,
    uint32_t img_w,
    uint32_t img_h,
    float pix_scale,
    float pix_bias,
    VkQueryPool qpool,
    uint32_t q_start,
    uint32_t q_end
);

#ifdef __cplusplus
}
#endif

#endif
