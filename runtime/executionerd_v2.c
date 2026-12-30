#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <gbm.h>
#include <inttypes.h>
#include <linux/input.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#include <wayland-client.h>

#include "../proto/ext-image-capture-source-v1-client-protocol.h"
#include "../proto/ext-image-copy-capture-v1-client-protocol.h"
#include "../proto/linux-dmabuf-v1-client-protocol.h"
#include "action_heads.h"
#include "loom_bridge.h"
#include "vision_vk.h"

#define DRM_FORMAT_XRGB8888 0x34325258u
#define DRM_FORMAT_ARGB8888 0x34325241u
#define DRM_FORMAT_MOD_LINEAR 0ULL
#define GLOB_SZ 384u
#define FOV_SZ  256u
#define MAX_VIS_M 208u
#define OV_W 512u
#define OV_H 416u
#define OV_GW 16u
#define OV_GH 13u
#define OV_M 208u

struct stats_gpu {
    uint32_t changed_px_global;
    uint32_t changed_px_fovea;
    uint32_t patch64_changed;
    uint32_t patch144_changed;
    uint32_t patch64_fov_changed;
    uint32_t patch64_mask[2];
    uint32_t patch144_mask[5];
    uint32_t patch_fov_mask[2];
    uint32_t tile_px_hits_64[64];
    uint32_t tile_px_hits_144[144];
    uint32_t tile_px_hits_fov[64];
};

struct dmabuf_slot {
    struct gbm_bo *bo;
    int dmabuf_fd;
    uint32_t stride;
    uint64_t modifier;
    struct wl_buffer *wl_buf;
    VkBuffer vk_buf;
    VkDeviceMemory vk_mem;
    VkDeviceSize size;
};

struct wl_state {
    struct wl_display *display;
    struct wl_registry *registry;
    struct wl_output *output;
    struct zwp_linux_dmabuf_v1 *dmabuf;
    struct ext_output_image_capture_source_manager_v1 *src_mgr;
    struct ext_image_copy_capture_manager_v1 *cap_mgr;

    bool session_done;
    uint32_t width, height;
    bool has_xrgb, has_argb;

    bool frame_done, frame_failed;
    uint32_t dmg_rects;
    uint64_t dmg_area;
};

enum FoveaStage {
    STAGE_OVERVIEW = 0,
    STAGE_FOVEA_M32 = 1,
    STAGE_FOVEA_M64 = 2,
};

typedef struct CropRect {
    enum FoveaStage stage;
    uint32_t crop_x0, crop_y0;
    uint32_t crop_w, crop_h;
    uint32_t dst_w, dst_h;
    uint32_t grid_w, grid_h;
    uint32_t m_tokens;
} CropRect;

static const char *kStringSlots[8] = {
    "Save As",
    "executioner_test.txt",
    "https://example.invalid/jury",
    "hello world",
    "Confirm",
    "retry step",
    "search query",
    "done",
};

static const char *stage_name(enum FoveaStage s) {
    switch (s) {
        case STAGE_OVERVIEW:  return "OVERVIEW_M208";
        case STAGE_FOVEA_M32: return "FOVEA_M32";
        case STAGE_FOVEA_M64: return "FOVEA_M64";
        default: return "UNKNOWN";
    }
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static double pct(const double *arr, size_t n, double p) {
    if (!n) return 0.0;
    double *tmp = malloc(n * sizeof(double));
    memcpy(tmp, arr, n * sizeof(double));
    qsort(tmp, n, sizeof(double), cmp_dbl);
    double idx = p * (double)(n - 1);
    size_t lo = (size_t)floor(idx), hi = (size_t)ceil(idx);
    double v = tmp[lo] + (tmp[hi] - tmp[lo]) * (idx - (double)lo);
    free(tmp);
    return v;
}

static CropRect make_overview_crop(uint32_t sw, uint32_t sh) {
    CropRect r = {
        .stage = STAGE_OVERVIEW,
        .crop_x0 = 0, .crop_y0 = 0, .crop_w = sw, .crop_h = sh,
        .dst_w = OV_W, .dst_h = OV_H,
        .grid_w = OV_GW, .grid_h = OV_GH, .m_tokens = OV_M,
    };
    return r;
}

static CropRect make_fovea_crop(enum FoveaStage stage, float center_x, float center_y, uint32_t sw, uint32_t sh) {
    uint32_t cw = 256u;
    uint32_t ch = (stage == STAGE_FOVEA_M64) ? 256u : 128u;
    uint32_t gw = 8u;
    uint32_t gh = (stage == STAGE_FOVEA_M64) ? 8u : 4u;
    uint32_t m  = (stage == STAGE_FOVEA_M64) ? 64u : 32u;
    int32_t x0 = (int32_t)llroundf(center_x - (float)cw * 0.5f);
    int32_t y0 = (int32_t)llroundf(center_y - (float)ch * 0.5f);
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (sw >= cw && (uint32_t)x0 > sw - cw) x0 = (int32_t)(sw - cw);
    if (sh >= ch && (uint32_t)y0 > sh - ch) y0 = (int32_t)(sh - ch);
    CropRect r = {
        .stage = stage,
        .crop_x0 = (uint32_t)x0, .crop_y0 = (uint32_t)y0,
        .crop_w = cw, .crop_h = ch,
        .dst_w = cw, .dst_h = ch,
        .grid_w = gw, .grid_h = gh, .m_tokens = m,
    };
    return r;
}

static int format_escalation_json(
    char *buf, size_t cap,
    uint64_t tick_id,
    const CropRect *crop,
    float screen_x, float screen_y,
    float screen_xn, float screen_yn,
    const ActionHeadOutput *out,
    const char *hid_names,
    const char *slot_text,
    uint32_t dirty_global,
    uint32_t dirty_fovea,
    const char *reason)
{
    return snprintf(buf, cap,
        "{\"event\":\"jury_escalation\",\"tick\":%" PRIu64 ",\"reason\":\"%s\","
        "\"stage\":\"%s\",\"crop\":{\"x0\":%u,\"y0\":%u,\"w\":%u,\"h\":%u},"
        "\"pointer\":{\"screen_x\":%.2f,\"screen_y\":%.2f,\"norm1000\":[%.2f,%.2f],"
        "\"crop_norm1000\":[%.2f,%.2f],\"patch_idx\":%u,\"conf\":%.4f},"
        "\"mouse_delta\":[%.4f,%.4f],"
        "\"hid\":{\"mask\":%u,\"names\":\"%s\"},"
        "\"type_slot\":{\"id\":%d,\"token\":\"%s\",\"expanded\":\"%s\"},"
        "\"transition\":{\"id\":%d,\"name\":\"%s\",\"conf\":%.4f},"
        "\"dirty_px\":{\"global\":%u,\"fovea\":%u}}\n",
        tick_id, reason, stage_name(crop->stage),
        crop->crop_x0, crop->crop_y0, crop->crop_w, crop->crop_h,
        screen_x, screen_y, screen_xn, screen_yn,
        out->crop_x_norm, out->crop_y_norm, out->pointer_idx, out->pointer_conf,
        out->mouse_delta[0], out->mouse_delta[1],
        out->hid_mask, hid_names,
        out->type_slot,
        (out->type_slot > 0 && out->type_slot <= 8) ? (char[4]){'$','S',(char)('0' + out->type_slot - 1),'\0'} : "NONE",
        slot_text,
        out->state_transition, action_heads_transition_name(out->state_transition), out->transition_conf,
        dirty_global, dirty_fovea);
}

static void reg_global(void *data, struct wl_registry *reg, uint32_t name, const char *iface, uint32_t ver) {
    struct wl_state *st = data;
    if (strcmp(iface, wl_output_interface.name) == 0 && !st->output)
        st->output = wl_registry_bind(reg, name, &wl_output_interface, ver < 4 ? ver : 4);
    else if (strcmp(iface, zwp_linux_dmabuf_v1_interface.name) == 0)
        st->dmabuf = wl_registry_bind(reg, name, &zwp_linux_dmabuf_v1_interface, ver < 4 ? ver : 4);
    else if (strcmp(iface, ext_output_image_capture_source_manager_v1_interface.name) == 0)
        st->src_mgr = wl_registry_bind(reg, name, &ext_output_image_capture_source_manager_v1_interface, 1);
    else if (strcmp(iface, ext_image_copy_capture_manager_v1_interface.name) == 0)
        st->cap_mgr = wl_registry_bind(reg, name, &ext_image_copy_capture_manager_v1_interface, 1);
}
static void reg_remove(void *d, struct wl_registry *r, uint32_t n) { (void)d;(void)r;(void)n; }
static const struct wl_registry_listener reg_listener = { .global = reg_global, .global_remove = reg_remove };

static void sess_buf_size(void *d, struct ext_image_copy_capture_session_v1 *s, uint32_t w, uint32_t h) {
    (void)s; struct wl_state *st = d; st->width = w; st->height = h;
}
static void sess_shm_fmt(void *d, struct ext_image_copy_capture_session_v1 *s, uint32_t fmt) { (void)d;(void)s;(void)fmt; }
static void sess_dmabuf_dev(void *d, struct ext_image_copy_capture_session_v1 *s, struct wl_array *dev) { (void)d;(void)s;(void)dev; }
static void sess_dmabuf_fmts(void *d, struct ext_image_copy_capture_session_v1 *s, uint32_t fmt, struct wl_array *mods) {
    (void)s; struct wl_state *st = d;
    uint64_t *m = mods->data;
    size_t nm = mods->size / sizeof(uint64_t);
    bool has_lin = (nm == 0);
    for (size_t i = 0; i < nm; i++) if (m[i] == DRM_FORMAT_MOD_LINEAR) has_lin = true;
    if (!has_lin) return;
    if (fmt == DRM_FORMAT_XRGB8888) st->has_xrgb = true;
    if (fmt == DRM_FORMAT_ARGB8888) st->has_argb = true;
}
static void sess_done(void *d, struct ext_image_copy_capture_session_v1 *s) { (void)s; ((struct wl_state *)d)->session_done = true; }
static void sess_stopped(void *d, struct ext_image_copy_capture_session_v1 *s) { (void)d;(void)s; }
static const struct ext_image_copy_capture_session_v1_listener sess_listener = {
    .buffer_size = sess_buf_size, .shm_format = sess_shm_fmt,
    .dmabuf_device = sess_dmabuf_dev, .dmabuf_format = sess_dmabuf_fmts,
    .done = sess_done, .stopped = sess_stopped,
};

static void frame_transform(void *d, struct ext_image_copy_capture_frame_v1 *f, uint32_t t) { (void)d;(void)f;(void)t; }
static void frame_damage(void *d, struct ext_image_copy_capture_frame_v1 *f, int32_t x, int32_t y, int32_t w, int32_t h) {
    (void)f;(void)x;(void)y; struct wl_state *st = d; st->dmg_rects++; st->dmg_area += (uint64_t)w * (uint64_t)h;
}
static void frame_pres(void *d, struct ext_image_copy_capture_frame_v1 *f, uint32_t hi, uint32_t lo, uint32_t ns) { (void)d;(void)f;(void)hi;(void)lo;(void)ns; }
static void frame_ready(void *d, struct ext_image_copy_capture_frame_v1 *f) { (void)f; ((struct wl_state *)d)->frame_done = true; }
static void frame_failed(void *d, struct ext_image_copy_capture_frame_v1 *f, uint32_t reason) {
    (void)f; (void)reason; struct wl_state *st = d; st->frame_failed = true; st->frame_done = true;
}
static const struct ext_image_copy_capture_frame_v1_listener frame_listener = {
    .transform = frame_transform, .damage = frame_damage,
    .presentation_time = frame_pres, .ready = frame_ready, .failed = frame_failed,
};

static uint32_t find_mem(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++)
        if ((bits & (1u << i)) && ((mp->memoryTypes[i].propertyFlags & req) == req)) return i;
    return UINT32_MAX;
}

static VkBuffer make_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp, VkDeviceSize sz,
    VkBufferUsageFlags usage, VkMemoryPropertyFlags props, VkDeviceMemory *out_mem, void **out_map)
{
    VkBuffer buf;
    VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = sz, .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    if (vkCreateBuffer(dev, &bci, NULL, &buf) != VK_SUCCESS) exit(10);
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, buf, &mr);
    uint32_t mt = find_mem(mp, mr.memoryTypeBits, props);
    if (mt == UINT32_MAX) exit(11);
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = mt };
    if (vkAllocateMemory(dev, &mai, NULL, out_mem) != VK_SUCCESS) exit(12);
    vkBindBufferMemory(dev, buf, *out_mem, 0);
    if (out_map) vkMapMemory(dev, *out_mem, 0, sz, 0, out_map);
    return buf;
}

static VkShaderModule load_spv(VkDevice dev, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(13); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc((size_t)sz);
    if (fread(code, 1, (size_t)sz, f) != (size_t)sz) exit(14);
    fclose(f);
    VkShaderModule m;
    if (vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){ .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = (size_t)sz, .pCode = code }, NULL, &m) != VK_SUCCESS) exit(15);
    free(code);
    return m;
}

static long read_proc_kb(pid_t pid, const char *key) {
    char path[64], line[256];
    snprintf(path, sizeof(path), "/proc/%d/status", (int)pid);
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    long val = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, strlen(key)) == 0) { val = atol(line + strlen(key)); break; }
    }
    fclose(f);
    return val;
}

static uint64_t read_u64_file(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    uint64_t v = 0;
    if (fscanf(f, "%" PRIu64, &v) != 1) v = 0;
    fclose(f);
    return v;
}

static void record_diff_and_slice(
    VkCommandBuffer cb, uint32_t qfi,
    uint32_t img_w, uint32_t img_h,
    struct dmabuf_slot *slot,
    VkPipeline pipe_diff, VkPipelineLayout pl_diff, VkDescriptorSet dset_diff,
    VkPipeline pipe_slice, VkPipelineLayout pl_slice, VkDescriptorSet dset_slice,
    VkBuffer stats_buf,
    const CropRect *crop,
    VkQueryPool qp)
{
    uint32_t pc_diff[8] = {
        img_w, img_h, slot->stride / 4,
        GLOB_SZ, FOV_SZ,
        crop->crop_x0 + 256u <= img_w ? crop->crop_x0 : (img_w > FOV_SZ ? img_w - FOV_SZ : 0),
        crop->crop_y0 + 256u <= img_h ? crop->crop_y0 : (img_h > FOV_SZ ? img_h - FOV_SZ : 0),
        8u
    };
    uint32_t pc_slice[9] = {
        img_w, img_h, slot->stride / 4,
        crop->dst_w, crop->dst_h,
        crop->crop_x0, crop->crop_y0, crop->crop_w, crop->crop_h
    };
    vkResetCommandBuffer(cb, 0);
    vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){ .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO });
    vkCmdResetQueryPool(cb, qp, 0, 4);
    vkCmdFillBuffer(cb, stats_buf, 0, sizeof(struct stats_gpu), 0);
    VkMemoryBarrier mb0 = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb0, 0, NULL, 0, NULL);
    VkBufferMemoryBarrier bb_acq = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = 0, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL, .dstQueueFamilyIndex = qfi,
        .buffer = slot->vk_buf, .offset = 0, .size = VK_WHOLE_SIZE,
    };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 1, &bb_acq, 0, NULL);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);

    // 1. Global + fovea diff stats
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_diff);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_diff, 0, 1, &dset_diff, 0, NULL);
    vkCmdPushConstants(cb, pl_diff, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_diff), pc_diff);
    vkCmdDispatch(cb, (GLOB_SZ + 15) / 16, (GLOB_SZ + 15) / 16, 1);

    // 2. Exact dynamic overview (512x416) or foveated 1:1 crop (256x128 / 256x256) planar CHW RGB slice
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_slice);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_slice, 0, 1, &dset_slice, 0, NULL);
    vkCmdPushConstants(cb, pl_slice, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_slice), pc_slice);
    vkCmdDispatch(cb, (crop->dst_w + 15) / 16, (crop->dst_h + 15) / 16, 1);

    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    VkMemoryBarrier mbv = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mbv, 0, NULL, 0, NULL);
    vkEndCommandBuffer(cb);
}

static void record_vision_only(
    VkCommandBuffer cb, VisionVK *vis,
    VkBuffer slice_buf,
    const CropRect *crop,
    VkQueryPool qp)
{
    VkDeviceSize sz = (VkDeviceSize)crop->dst_w * crop->dst_h * 3 * sizeof(float);
    vkResetCommandBuffer(cb, 0);
    vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){ .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO });
    vision_vk_record(vis, cb, slice_buf, sz, crop->dst_w, crop->dst_h, 2.0f, -1.0f, qp, 2, 3);
    VkMemoryBarrier mb_out = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb_out, 0, NULL, 0, NULL);
    vkEndCommandBuffer(cb);
}

static struct ext_image_copy_capture_frame_v1 *arm_persistent_frame(
    struct wl_state *st, struct ext_image_copy_capture_session_v1 *sess, struct wl_buffer *wl_buf)
{
    st->frame_done = false;
    st->frame_failed = false;
    st->dmg_rects = 0;
    st->dmg_area = 0;
    struct ext_image_copy_capture_frame_v1 *frame = ext_image_copy_capture_session_v1_create_frame(sess);
    ext_image_copy_capture_frame_v1_add_listener(frame, &frame_listener, st);
    ext_image_copy_capture_frame_v1_attach_buffer(frame, wl_buf);
    ext_image_copy_capture_frame_v1_capture(frame);
    wl_display_flush(st->display);
    return frame;
}

static int poll_persistent_frame(struct wl_state *st, int timeout_ms) {
    while (wl_display_prepare_read(st->display) != 0) wl_display_dispatch_pending(st->display);
    if (st->frame_done) { wl_display_cancel_read(st->display); return st->frame_failed ? -1 : 1; }
    wl_display_flush(st->display);
    struct pollfd pfd = { .fd = wl_display_get_fd(st->display), .events = POLLIN };
    if (poll(&pfd, 1, timeout_ms) > 0) {
        wl_display_read_events(st->display);
        wl_display_dispatch_pending(st->display);
    } else {
        wl_display_cancel_read(st->display);
    }
    if (st->frame_done) return st->frame_failed ? -1 : 1;
    return 0;
}

static int capture_blocking(struct wl_state *st, struct ext_image_copy_capture_session_v1 *sess, struct wl_buffer *wl_buf, int max_ms) {
    struct ext_image_copy_capture_frame_v1 *f = arm_persistent_frame(st, sess, wl_buf);
    uint64_t deadline = now_ns() + (uint64_t)max_ms * 1000000ULL;
    int rc = 0;
    while (!st->frame_done && now_ns() < deadline) {
        rc = poll_persistent_frame(st, 50);
        if (rc != 0) break;
    }
    ext_image_copy_capture_frame_v1_destroy(f);
    return rc;
}

static double write_dry_run_hid(int rd_fd, int wr_fd, const ActionHeadOutput *out, int it,
                                const char **out_slot_text, char *hid_names, size_t hid_cap)
{
    uint64_t t0 = now_ns();
    action_heads_format_hid_names(out->hid_mask, hid_names, hid_cap);
    const char *slot_txt = "";
    if (out->type_slot >= 1 && out->type_slot <= 8) slot_txt = kStringSlots[out->type_slot - 1];
    *out_slot_text = slot_txt;

    struct input_event evs[5];
    size_t nev = 0;
    evs[nev++] = (struct input_event){ .type = EV_REL, .code = REL_X, .value = (int32_t)llroundf(out->mouse_delta[0]) };
    evs[nev++] = (struct input_event){ .type = EV_REL, .code = REL_Y, .value = (int32_t)llroundf(out->mouse_delta[1]) };
    evs[nev++] = (struct input_event){ .type = EV_KEY, .code = BTN_LEFT, .value = (out->hid_mask & (1u << 13)) ? 1 : 0 };
    evs[nev++] = (struct input_event){ .type = EV_KEY, .code = BTN_RIGHT, .value = (out->hid_mask & (1u << 14)) ? 1 : 0 };
    evs[nev++] = (struct input_event){ .type = EV_SYN, .code = SYN_REPORT, .value = 0 };
    ssize_t wr = write(wr_fd, evs, nev * sizeof(struct input_event));
    (void)wr;
    if ((it & 31) == 0) {
        char drain[4096];
        while (read(rd_fd, drain, sizeof(drain)) > 0) {}
    }
    return (now_ns() - t0) * 1e-6;
}

typedef struct OverlapCtx {
    VkDevice dev;
    VkQueue queue;
    VkCommandBuffer cbs[2];
    VkFence fence;
    LoomBridge *lb;
    ActionHeads *ah;
    const float *emb_prev;
    float *vis_hidden;
    float *last_hidden;
    float *motor_vec;
    float *motor_tok;
    CropRect crop;
    int uip_rd, uip_wr;
    int iter;
    ActionHeadOutput out;
    volatile double vis_wall_ms;
    volatile double bb_wall_ms;
    volatile double read_ms;
    volatile double mh_ms;
    volatile double head_ms;
    volatile double hid_ms;
} OverlapCtx;

static void *ov_vis_thread(void *arg) {
    OverlapCtx *c = arg;
    uint64_t t0 = now_ns();
    vkResetFences(c->dev, 1, &c->fence);
    vkQueueSubmit(c->queue, 1, &(VkSubmitInfo){ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 2, .pCommandBuffers = c->cbs }, c->fence);
    // Hide motor_hist_enc completely in the GPU VisionVK wait shadow!
    double mh = 0.0;
    action_heads_motor_encode(c->ah, c->motor_vec, c->motor_tok, &mh);
    c->mh_ms = mh;
    vkWaitForFences(c->dev, 1, &c->fence, VK_TRUE, UINT64_MAX);
    c->vis_wall_ms = (now_ns() - t0) * 1e-6;
    return NULL;
}

static void *ov_bb_thread(void *arg) {
    OverlapCtx *c = arg;
    double inj = 0, fwd = 0, rd = 0, hd = 0;
    int32_t tok = 0;
    uint64_t t0 = now_ns();
    loom_bridge_reset(c->lb);
    loom_bridge_prefill_vision_ex(c->lb, c->emb_prev, c->crop.m_tokens,
                                  NULL, NULL, 0, &tok,
                                  c->vis_hidden, c->last_hidden, 1,
                                  &inj, &fwd, &rd);
    action_heads_forward_step1(c->ah, c->last_hidden, c->vis_hidden,
                               c->crop.m_tokens, NULL, c->crop.grid_w, c->crop.grid_h,
                               &c->out, &hd);
    const char *slot_txt = "";
    char hnames[128];
    double hid = write_dry_run_hid(c->uip_rd, c->uip_wr, &c->out, c->iter, &slot_txt, hnames, sizeof(hnames));
    c->read_ms = rd;
    c->head_ms = hd;
    c->hid_ms = hid;
    c->bb_wall_ms = (now_ns() - t0) * 1e-6;
    return NULL;
}

static int run_foveated_demo_test(
    struct wl_state *st, struct dmabuf_slot slots[2],
    VkDevice dev, VkQueue queue, uint32_t qfi,
    VkPipeline pipe_diff, VkPipelineLayout pl_diff, VkDescriptorSet dsets_diff[2],
    VkPipeline pipe_slice, VkPipelineLayout pl_slice, VkDescriptorSet dsets_slice[2],
    VkBuffer stats_buf, struct stats_gpu *stats_ptr, VkBuffer slice_buf,
    VkCommandBuffer cb_diff, VkCommandBuffer cb_vis, VkFence fence, VkQueryPool qp,
    VisionVK *vis, LoomBridge *lb, ActionHeads *ah,
    int uip_rd, int uip_wr, const char *esc_log_path)
{
    printf("\n=== [2-STAGE FOVEATED CONTROLLER + JURY ESCALATION E2E] ===\n");
    FILE *esc_f = esc_log_path ? fopen(esc_log_path, "w") : NULL;
    float *vis_h = malloc(MAX_VIS_M * LOOM_BRIDGE_HIDDEN_DIM * sizeof(float));
    float *last_h = malloc(LOOM_BRIDGE_HIDDEN_DIM * sizeof(float));
    float *motor_tok = malloc(LOOM_BRIDGE_HIDDEN_DIM * sizeof(float));
    float motor_vec[ACTION_MOTOR_HIST_DIM];
    ActionHeadOutput out;
    memset(&out, 0, sizeof(out));

    // Sequence of stages: Overview M=208 -> Fovea M=32 -> Fovea M=64 -> forced Jury escalation check
    CropRect crop = make_overview_crop(st->width, st->height);
    float focus_x = (float)st->width * 0.5f, focus_y = (float)st->height * 0.5f;
    float prev_xn = 500.0f, prev_yn = 500.0f;
    uint16_t prev_hid = 0;
    int esc_count = 0;
    float max_rt_err = 0.0f;

    for (int step = 0; step < 5; step++) {
        if (step == 1 || step == 2) crop = make_fovea_crop(STAGE_FOVEA_M32, focus_x, focus_y, st->width, st->height);
        else if (step == 3) crop = make_fovea_crop(STAGE_FOVEA_M64, focus_x, focus_y, st->width, st->height);
        else if (step == 4) crop = make_fovea_crop(STAGE_FOVEA_M32, 2400.0f, 1500.0f, st->width, st->height); // edge clamp test

        record_diff_and_slice(cb_diff, qfi, st->width, st->height, &slots[0],
            pipe_diff, pl_diff, dsets_diff[0], pipe_slice, pl_slice, dsets_slice[0],
            stats_buf, &crop, qp);
        record_vision_only(cb_vis, vis, slice_buf, &crop, qp);

        VkCommandBuffer cbs[2] = { cb_diff, cb_vis };
        vkResetFences(dev, 1, &fence);
        vkQueueSubmit(queue, 1, &(VkSubmitInfo){ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 2, .pCommandBuffers = cbs }, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);

        action_heads_build_motor_vec(prev_xn / 1000.0f, prev_yn / 1000.0f,
                                     out.mouse_delta[0] / (float)st->width,
                                     out.mouse_delta[1] / (float)st->height,
                                     (float)stats_ptr->changed_px_global / (float)(GLOB_SZ * GLOB_SZ),
                                     prev_hid, (float)step / 5.0f,
                                     crop.stage == STAGE_OVERVIEW ? 1 : 0, motor_vec);
        double mh_ms = 0, inj = 0, fwd = 0, rd = 0, hd = 0;
        action_heads_motor_encode(ah, motor_vec, motor_tok, &mh_ms);

        int32_t tok = 0;
        const float *emb = vision_vk_output_ptr(vis);
        loom_bridge_reset(lb);
        if (loom_bridge_prefill_vision_ex(lb, emb, crop.m_tokens, NULL, NULL, 0,
                                          &tok, vis_h, last_h, 1, &inj, &fwd, &rd) != 0) {
            fprintf(stderr, "demo prefill failed at step %d\n", step);
            return 1;
        }
        action_heads_forward_step1(ah, last_h, vis_h, crop.m_tokens, NULL, crop.grid_w, crop.grid_h, &out, &hd);

        float sx = 0, sy = 0, sxn = 0, syn = 0;
        action_heads_map_to_screen(out.crop_x_norm, out.crop_y_norm,
                                   crop.crop_x0, crop.crop_y0, crop.crop_w, crop.crop_h,
                                   st->width, st->height, &sx, &sy, &sxn, &syn);
        // Verify exact inverse roundtrip
        float inv_cxn = (sx - (float)crop.crop_x0) / (float)crop.crop_w * 1000.0f;
        float inv_cyn = (sy - (float)crop.crop_y0) / (float)crop.crop_h * 1000.0f;
        float err = fmaxf(fabsf(inv_cxn - out.crop_x_norm), fabsf(inv_cyn - out.crop_y_norm));
        if (err > max_rt_err) max_rt_err = err;

        const char *slot_txt = "";
        char hnames[128];
        write_dry_run_hid(uip_rd, uip_wr, &out, step, &slot_txt, hnames, sizeof(hnames));

        printf("  step %d [%-13s crop=(%4u,%4u %3ux%3u) M=%3u]: ptr=(%6.1f,%6.1f) norm=(%5.1f,%5.1f) "
               "hid=%s slot=%d(%s) tr=%s | fwd=%.2f rd=%.3f hd=%.3f mh=%.3f ms\n",
               step, stage_name(crop.stage), crop.crop_x0, crop.crop_y0, crop.crop_w, crop.crop_h,
               crop.m_tokens, sx, sy, sxn, syn, hnames, out.type_slot, slot_txt,
               action_heads_transition_name(out.state_transition), fwd, rd, hd, mh_ms);

        // Emit Jury escalation JSON when model predicts ESCALATE (or on step 4 synthetic escalation check)
        bool force_esc = (step == 4);
        if (out.state_transition == ACTION_TRANS_ESCALATE || force_esc) {
            if (force_esc && out.state_transition != ACTION_TRANS_ESCALATE) {
                out.state_transition = ACTION_TRANS_ESCALATE;
                out.type_slot = 1; // $S0 expansion check
                slot_txt = kStringSlots[0];
            }
            char jbuf[1024];
            format_escalation_json(jbuf, sizeof(jbuf), (uint64_t)step, &crop, sx, sy, sxn, syn,
                                   &out, hnames, slot_txt,
                                   stats_ptr->changed_px_global, stats_ptr->changed_px_fovea,
                                   force_esc ? "synthetic_selftest_escalate" : "model_escalate");
            printf("  ESCALATION_JSON: %s", jbuf);
            if (esc_f) fputs(jbuf, esc_f);
            esc_count++;
        }

        focus_x = sx; focus_y = sy;
        prev_xn = sxn; prev_yn = syn;
        prev_hid = out.hid_mask;
    }

    if (esc_f) fclose(esc_f);
    free(vis_h); free(last_h); free(motor_tok);
    printf("  coord_roundtrip_norm1000 max_err=%.6f [%s] | escalations_emitted=%d\n",
           max_rt_err, max_rt_err < 1e-2f ? "PASS" : "FAIL", esc_count);
    return (max_rt_err < 1e-2f && esc_count >= 1) ? 0 : 1;
}

static void run_serial_v2(
    const char *label,
    struct wl_state *st,
    struct ext_image_copy_capture_session_v1 *sess,
    struct dmabuf_slot slots[2],
    VkDevice dev, VkQueue queue, uint32_t qfi, float ts_period_ns,
    VkPipeline pipe_diff, VkPipelineLayout pl_diff, VkDescriptorSet dsets_diff[2],
    VkPipeline pipe_slice, VkPipelineLayout pl_slice, VkDescriptorSet dsets_slice[2],
    VkBuffer stats_buf, VkBuffer slice_buf,
    VkCommandBuffer cb_diff[2], VkCommandBuffer cb_vis, VkFence fence, VkQueryPool qp,
    VisionVK *vis, const CropRect *crop,
    LoomBridge *lb, ActionHeads *ah,
    int uip_rd, int uip_wr,
    int n_warmup, int n_runs)
{
    for (int i = 0; i < 2; i++) {
        record_diff_and_slice(cb_diff[i], qfi, st->width, st->height, &slots[i],
            pipe_diff, pl_diff, dsets_diff[i], pipe_slice, pl_slice, dsets_slice[i],
            stats_buf, crop, qp);
    }
    record_vision_only(cb_vis, vis, slice_buf, crop, qp);

    double *cap_ms = calloc((size_t)n_runs, sizeof(double));
    double *diff_gpu = calloc((size_t)n_runs, sizeof(double));
    double *vis_gpu = calloc((size_t)n_runs, sizeof(double));
    double *vis_wall = calloc((size_t)n_runs, sizeof(double));
    double *mh_ms = calloc((size_t)n_runs, sizeof(double));
    double *inj_ms = calloc((size_t)n_runs, sizeof(double));
    double *fwd_ms = calloc((size_t)n_runs, sizeof(double));
    double *rd_ms = calloc((size_t)n_runs, sizeof(double));
    double *hd_ms = calloc((size_t)n_runs, sizeof(double));
    double *ui_ms = calloc((size_t)n_runs, sizeof(double));
    double *e2e_ms = calloc((size_t)n_runs, sizeof(double));

    float *vis_h = malloc(MAX_VIS_M * LOOM_BRIDGE_HIDDEN_DIM * sizeof(float));
    float *last_h = malloc(LOOM_BRIDGE_HIDDEN_DIM * sizeof(float));
    float *motor_tok = malloc(LOOM_BRIDGE_HIDDEN_DIM * sizeof(float));
    float motor_vec[ACTION_MOTOR_HIST_DIM];
    ActionHeadOutput out;
    memset(&out, 0, sizeof(out));

    int cur_slot = 0;
    struct ext_image_copy_capture_frame_v1 *pending = arm_persistent_frame(st, sess, slots[1 - cur_slot].wl_buf);
    int fresh = 0, reused = 0;
    uint64_t peak_vram = 0, peak_gtt = 0;

    for (int it = 0; it < n_warmup + n_runs; it++) {
        bool meas = (it >= n_warmup);
        uint64_t t0 = now_ns();
        int rc = poll_persistent_frame(st, 0);
        if (rc == 1) {
            ext_image_copy_capture_frame_v1_destroy(pending);
            cur_slot = 1 - cur_slot;
            pending = arm_persistent_frame(st, sess, slots[1 - cur_slot].wl_buf);
            if (meas) fresh++;
        } else {
            if (rc == -1) {
                ext_image_copy_capture_frame_v1_destroy(pending);
                pending = arm_persistent_frame(st, sess, slots[1 - cur_slot].wl_buf);
            }
            if (meas) reused++;
        }
        uint64_t t_cap = now_ns();

        VkCommandBuffer scbs[2] = { cb_diff[cur_slot], cb_vis };
        uint64_t tg0 = now_ns();
        vkResetFences(dev, 1, &fence);
        vkQueueSubmit(queue, 1, &(VkSubmitInfo){ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 2, .pCommandBuffers = scbs }, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        uint64_t tg1 = now_ns();
        uint64_t ts[4] = {0};
        vkGetQueryPoolResults(dev, qp, 0, 4, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);

        action_heads_build_motor_vec(0.5f, 0.5f, 0.0f, 0.0f, 0.0f, out.hid_mask, 0.0f, 0, motor_vec);
        double d_mh = 0, d_inj = 0, d_fwd = 0, d_rd = 0, d_hd = 0;
        action_heads_motor_encode(ah, motor_vec, motor_tok, &d_mh);

        int32_t tok = 0;
        const float *emb = vision_vk_output_ptr(vis);
        loom_bridge_reset(lb);
        if (loom_bridge_prefill_vision_ex(lb, emb, crop->m_tokens, NULL, NULL, 0,
                                          &tok, vis_h, last_h, 1, &d_inj, &d_fwd, &d_rd) != 0) {
            fprintf(stderr, "loom_bridge_prefill_vision_ex failed at it=%d\n", it);
            exit(22);
        }
        action_heads_forward_step1(ah, last_h, vis_h, crop->m_tokens, NULL, crop->grid_w, crop->grid_h, &out, &d_hd);

        const char *slot_txt = "";
        char hnames[128];
        double d_ui = write_dry_run_hid(uip_rd, uip_wr, &out, it, &slot_txt, hnames, sizeof(hnames));
        uint64_t t_end = now_ns();

        if (meas) {
            int idx = it - n_warmup;
            cap_ms[idx]   = (t_cap - t0) * 1e-6;
            diff_gpu[idx] = (double)(ts[1] - ts[0]) * ts_period_ns * 1e-6;
            vis_gpu[idx]  = (double)(ts[3] - ts[2]) * ts_period_ns * 1e-6;
            vis_wall[idx] = (tg1 - tg0) * 1e-6;
            mh_ms[idx]    = d_mh;
            inj_ms[idx]   = d_inj;
            fwd_ms[idx]   = d_fwd;
            rd_ms[idx]    = d_rd;
            hd_ms[idx]    = d_hd;
            ui_ms[idx]    = d_ui;
            e2e_ms[idx]   = (t_end - t0) * 1e-6;
            if ((idx & 15) == 0) {
                uint64_t vr = read_u64_file("/sys/class/drm/card1/device/mem_info_vram_used");
                uint64_t gt = read_u64_file("/sys/class/drm/card1/device/mem_info_gtt_used");
                if (vr > peak_vram) peak_vram = vr;
                if (gt > peak_gtt) peak_gtt = gt;
            }
        }
    }
    ext_image_copy_capture_frame_v1_destroy(pending);

    double e50 = pct(e2e_ms, (size_t)n_runs, 0.50);
    double e95 = pct(e2e_ms, (size_t)n_runs, 0.95);
    double e99 = pct(e2e_ms, (size_t)n_runs, 0.99);
    printf("\n=== [%s] (n=%d, fresh=%d, reused=%d) ===\n", label, n_runs, fresh, reused);
    printf("  niri persistent poll:   p50=%.4f ms  p95=%.4f ms\n", pct(cap_ms, n_runs, 0.5), pct(cap_ms, n_runs, 0.95));
    printf("  diff+slice GPU:         p50=%.4f ms  p95=%.4f ms\n", pct(diff_gpu, n_runs, 0.5), pct(diff_gpu, n_runs, 0.95));
    printf("  VisionVK Q8_0 GPU:      p50=%.3f ms  p95=%.3f ms  p99=%.3f ms\n",
           pct(vis_gpu, n_runs, 0.5), pct(vis_gpu, n_runs, 0.95), pct(vis_gpu, n_runs, 0.99));
    printf("  fused diff+slice+vis:   p50=%.3f ms  p95=%.3f ms  p99=%.3f ms\n",
           pct(vis_wall, n_runs, 0.5), pct(vis_wall, n_runs, 0.95), pct(vis_wall, n_runs, 0.99));
    printf("  motor_hist_enc (CPU):   p50=%.4f ms  p95=%.4f ms\n", pct(mh_ms, n_runs, 0.5), pct(mh_ms, n_runs, 0.95));
    printf("  LoomBridge h2d inject:  p50=%.3f ms  p95=%.3f ms\n", pct(inj_ms, n_runs, 0.5), pct(inj_ms, n_runs, 0.95));
    printf("  LoomBridge pp%u+tg1:    p50=%.3f ms  p95=%.3f ms  p99=%.3f ms\n",
           crop->m_tokens, pct(fwd_ms, n_runs, 0.5), pct(fwd_ms, n_runs, 0.95), pct(fwd_ms, n_runs, 0.99));
    printf("  hidden read+RMSNorm:    p50=%.4f ms  p95=%.4f ms\n", pct(rd_ms, n_runs, 0.5), pct(rd_ms, n_runs, 0.95));
    printf("  action_heads step1:     p50=%.4f ms  p95=%.4f ms  [%s]\n",
           pct(hd_ms, n_runs, 0.5), pct(hd_ms, n_runs, 0.95),
           pct(hd_ms, n_runs, 0.5) <= 0.25 ? "PASS <= 0.25ms" : "FAIL > 0.25ms");
    printf("  dry-run HID pipe:       p50=%.4f ms  p95=%.4f ms\n", pct(ui_ms, n_runs, 0.5), pct(ui_ms, n_runs, 0.95));
    printf("  TOTAL SERIAL E2E:       p50=%.3f ms (%.1f Hz)  p95=%.3f ms (%.1f Hz)  p99=%.3f ms (%.1f Hz)\n",
           e50, 1000.0/e50, e95, 1000.0/e95, e99, 1000.0/e99);
    long rss_kb = read_proc_kb(getpid(), "VmHWM:");
    printf("  MEMORY:                 peak RSS=%.1f MiB  VRAM=%.1f MiB  GTT=%.1f MiB  Total=%.2f GiB\n",
           rss_kb / 1024.0, peak_vram / (1024.0*1024), peak_gtt / (1024.0*1024),
           (rss_kb * 1024.0 + peak_vram + peak_gtt) / (1024.0*1024*1024));

    free(vis_h); free(last_h); free(motor_tok);
    free(cap_ms); free(diff_gpu); free(vis_gpu); free(vis_wall);
    free(mh_ms); free(inj_ms); free(fwd_ms); free(rd_ms); free(hd_ms); free(ui_ms); free(e2e_ms);
}

static void run_overlap_v2(
    VkDevice dev, VkQueue queue, VkCommandBuffer cb_diff, VkCommandBuffer cb_vis, VkFence fence,
    VisionVK *vis, const CropRect *crop, LoomBridge *lb, ActionHeads *ah,
    int uip_rd, int uip_wr, int n_warmup, int n_runs)
{
    size_t emb_floats = (size_t)crop->m_tokens * LOOM_BRIDGE_HIDDEN_DIM;
    float *emb_shadow = malloc(emb_floats * sizeof(float));
    memcpy(emb_shadow, vision_vk_output_ptr(vis), emb_floats * sizeof(float));

    OverlapCtx ctx = {
        .dev = dev, .queue = queue, .cbs = { cb_diff, cb_vis }, .fence = fence,
        .lb = lb, .ah = ah, .emb_prev = emb_shadow,
        .vis_hidden = malloc(emb_floats * sizeof(float)),
        .last_hidden = malloc(LOOM_BRIDGE_HIDDEN_DIM * sizeof(float)),
        .motor_vec = calloc(ACTION_MOTOR_HIST_DIM, sizeof(float)),
        .motor_tok = malloc(LOOM_BRIDGE_HIDDEN_DIM * sizeof(float)),
        .crop = *crop, .uip_rd = uip_rd, .uip_wr = uip_wr,
    };
    double *vis_w = calloc((size_t)n_runs, sizeof(double));
    double *bb_w  = calloc((size_t)n_runs, sizeof(double));
    double *rd_w  = calloc((size_t)n_runs, sizeof(double));
    double *mh_w  = calloc((size_t)n_runs, sizeof(double));
    double *hd_w  = calloc((size_t)n_runs, sizeof(double));
    double *mx_w  = calloc((size_t)n_runs, sizeof(double));
    uint64_t peak_vram = 0, peak_gtt = 0;

    for (int i = 0; i < n_warmup + n_runs; i++) {
        ctx.iter = i;
        action_heads_build_motor_vec(0.5f, 0.5f, 0.0f, 0.0f, 0.0f, ctx.out.hid_mask, 0.0f, 0, ctx.motor_vec);
        pthread_t tv, tb;
        uint64_t t0 = now_ns();
        pthread_create(&tv, NULL, ov_vis_thread, &ctx);
        pthread_create(&tb, NULL, ov_bb_thread, &ctx);
        pthread_join(tv, NULL);
        pthread_join(tb, NULL);
        // Double-buffer handoff for next tick (zero race with VisionVK write!)
        memcpy(emb_shadow, vision_vk_output_ptr(vis), emb_floats * sizeof(float));
        double tot = (now_ns() - t0) * 1e-6;
        if (i >= n_warmup) {
            int idx = i - n_warmup;
            vis_w[idx] = ctx.vis_wall_ms;
            bb_w[idx]  = ctx.bb_wall_ms;
            rd_w[idx]  = ctx.read_ms;
            mh_w[idx]  = ctx.mh_ms;
            hd_w[idx]  = ctx.head_ms;
            mx_w[idx]  = tot;
            if ((idx & 15) == 0) {
                uint64_t vr = read_u64_file("/sys/class/drm/card1/device/mem_info_vram_used");
                uint64_t gt = read_u64_file("/sys/class/drm/card1/device/mem_info_gtt_used");
                if (vr > peak_vram) peak_vram = vr;
                if (gt > peak_gtt) peak_gtt = gt;
            }
        }
    }
    double m50 = pct(mx_w, (size_t)n_runs, 0.50);
    double m95 = pct(mx_w, (size_t)n_runs, 0.95);
    double m99 = pct(mx_w, (size_t)n_runs, 0.99);
    printf("\n=== [OVERLAP 1-TICK PIPELINE v2 M=%u (VisionVK Q8_0 || LoomBridge+read+action_heads+HID)] (n=%d) ===\n",
           crop->m_tokens, n_runs);
    printf("  concurrent VisionVK:    p50=%.3f ms  p95=%.3f ms\n", pct(vis_w, n_runs, 0.5), pct(vis_w, n_runs, 0.95));
    printf("  concurrent BB+rd+heads: p50=%.3f ms  p95=%.3f ms\n", pct(bb_w, n_runs, 0.5), pct(bb_w, n_runs, 0.95));
    printf("    hidden read+RMSNorm:  p50=%.4f ms  p95=%.4f ms\n", pct(rd_w, n_runs, 0.5), pct(rd_w, n_runs, 0.95));
    printf("    motor_hist_enc:       p50=%.4f ms  p95=%.4f ms\n", pct(mh_w, n_runs, 0.5), pct(mh_w, n_runs, 0.95));
    printf("    action_heads step1:   p50=%.4f ms  p95=%.4f ms\n", pct(hd_w, n_runs, 0.5), pct(hd_w, n_runs, 0.95));
    printf("  STEP max(vis, bb+ah):   p50=%.3f ms (%.1f Hz)  p95=%.3f ms (%.1f Hz)  p99=%.3f ms (%.1f Hz)  [%s]\n",
           m50, 1000.0/m50, m95, 1000.0/m95, m99, 1000.0/m99,
           (m50 <= 16.67 && m95 <= 16.67 && m99 <= 16.67) ? "PASS p50/p95/p99 <= 16.67ms" :
           (m50 <= 16.67 ? "PARTIAL (p50 PASS)" : "FAIL > 16.67ms"));
    long rss_kb = read_proc_kb(getpid(), "VmHWM:");
    double tot_gib = (rss_kb * 1024.0 + peak_vram + peak_gtt) / (1024.0*1024*1024);
    printf("  MEMORY:                 peak RSS=%.1f MiB  VRAM=%.1f MiB  GTT=%.1f MiB  Total=%.2f GiB  [%s]\n",
           rss_kb / 1024.0, peak_vram / (1024.0*1024), peak_gtt / (1024.0*1024), tot_gib,
           tot_gib <= 18.0 ? "PASS <= 18 GiB" : "FAIL > 18 GiB");

    free(emb_shadow); free(ctx.vis_hidden); free(ctx.last_hidden); free(ctx.motor_vec); free(ctx.motor_tok);
    free(vis_w); free(bb_w); free(rd_w); free(mh_w); free(hd_w); free(mx_w);
}

int main(int argc, char **argv) {
    const char *heads_path = "./runtime/mock_heads/action_heads.fp16.safetensors";
    const char *heads_cfg  = "./runtime/mock_heads/head_config.json";
    const char *esc_log    = "./runtime/mock_heads/last_escalation.jsonl";
    int n_overlap = 60;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--heads") == 0 && i + 1 < argc) heads_path = argv[++i];
        if (strcmp(argv[i], "--head-config") == 0 && i + 1 < argc) heads_cfg = argv[++i];
        if (strcmp(argv[i], "--overlap-iters") == 0 && i + 1 < argc) n_overlap = atoi(argv[++i]);
    }

    // 1. Load action_heads.fp16.safetensors
    ActionHeads *ah = action_heads_load(heads_path, heads_cfg);
    if (!ah) { fprintf(stderr, "action_heads_load failed\n"); return 1; }
    const ActionHeadConfig *ac = action_heads_config(ah);
    printf("action_heads loaded: d=%u ptr=%u sub=%u mh=%u hid=%u slot=%u tr=%u chunk_k=%u\n",
           ac->d_model, ac->pointer_dim, ac->subpatch_hidden, ac->motor_hist_dim,
           ac->num_hid_bits, ac->num_type_slots, ac->num_transitions, ac->chunk_k);

    // 2. Wayland persistent capture session
    struct wl_state st = {0};
    st.display = wl_display_connect(NULL);
    if (!st.display) { fprintf(stderr, "wl_display_connect failed\n"); return 1; }
    st.registry = wl_display_get_registry(st.display);
    wl_registry_add_listener(st.registry, &reg_listener, &st);
    wl_display_roundtrip(st.display);
    wl_display_roundtrip(st.display);
    if (!st.output || !st.dmabuf || !st.src_mgr || !st.cap_mgr) {
        fprintf(stderr, "missing Wayland capture protocols\n"); return 1;
    }
    struct ext_image_capture_source_v1 *source = ext_output_image_capture_source_manager_v1_create_source(st.src_mgr, st.output);
    struct ext_image_copy_capture_session_v1 *sess = ext_image_copy_capture_manager_v1_create_session(
        st.cap_mgr, source, EXT_IMAGE_COPY_CAPTURE_MANAGER_V1_OPTIONS_PAINT_CURSORS);
    ext_image_copy_capture_session_v1_add_listener(sess, &sess_listener, &st);
    while (!st.session_done && wl_display_dispatch(st.display) >= 0) {}
    uint32_t chosen_fmt = st.has_xrgb ? DRM_FORMAT_XRGB8888 : DRM_FORMAT_ARGB8888;
    printf("niri persistent session: %ux%u fmt=0x%x\n", st.width, st.height, chosen_fmt);

    // 3. DRM/GBM + Vulkan
    int drm_fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
    if (drm_fd < 0) { perror("open renderD128"); return 1; }
    struct gbm_device *gbm = gbm_create_device(drm_fd);

    VkInstance inst;
    const char *inst_exts[] = { "VK_KHR_external_memory_capabilities" };
    vkCreateInstance(&(VkInstanceCreateInfo){
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &(VkApplicationInfo){ .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3 },
        .enabledExtensionCount = 1, .ppEnabledExtensionNames = inst_exts,
    }, NULL, &inst);
    uint32_t nd = 1; VkPhysicalDevice pd; vkEnumeratePhysicalDevices(inst, &nd, &pd);
    VkPhysicalDeviceProperties pdp; vkGetPhysicalDeviceProperties(pd, &pdp);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    uint32_t nqf = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, NULL);
    VkQueueFamilyProperties *qfs = calloc(nqf, sizeof(*qfs)); vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfs);
    uint32_t qfi = 0; for (uint32_t i = 0; i < nqf; i++) if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }
    free(qfs);

    const char *dev_exts[] = {
        "VK_KHR_external_memory", "VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf",
        "VK_KHR_cooperative_matrix", "VK_KHR_shader_float16_int8", "VK_KHR_16bit_storage",
        "VK_EXT_subgroup_size_control",
    };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, .cooperativeMatrix = VK_TRUE };
    VkPhysicalDeviceSubgroupSizeControlFeatures sgf = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES, .pNext = &cmf, .subgroupSizeControl = VK_TRUE, .computeFullSubgroups = VK_TRUE };
    VkPhysicalDeviceShaderFloat16Int8Features f16f = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, .pNext = &sgf, .shaderFloat16 = VK_TRUE };
    VkPhysicalDevice16BitStorageFeatures s16f = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, .pNext = &f16f, .storageBuffer16BitAccess = VK_TRUE };
    VkPhysicalDeviceFeatures2 feat2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &s16f };
    float prio = 1.0f;
    VkDevice dev;
    if (vkCreateDevice(pd, &(VkDeviceCreateInfo){
            .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &feat2,
            .queueCreateInfoCount = 1,
            .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){ .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qfi, .queueCount = 1, .pQueuePriorities = &prio },
            .enabledExtensionCount = 7, .ppEnabledExtensionNames = dev_exts,
        }, NULL, &dev) != VK_SUCCESS) { fprintf(stderr, "vkCreateDevice failed\n"); return 1; }
    VkQueue queue; vkGetDeviceQueue(dev, qfi, 0, &queue);
    PFN_vkGetMemoryFdPropertiesKHR pfn_fd = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(dev, "vkGetMemoryFdPropertiesKHR");

    // 4. DMA-BUF slots
    struct dmabuf_slot slots[2] = {0};
    for (int i = 0; i < 2; i++) {
        uint64_t mod = DRM_FORMAT_MOD_LINEAR;
        slots[i].bo = gbm_bo_create_with_modifiers2(gbm, st.width, st.height, chosen_fmt, &mod, 1, GBM_BO_USE_LINEAR | GBM_BO_USE_RENDERING);
        if (!slots[i].bo) slots[i].bo = gbm_bo_create(gbm, st.width, st.height, chosen_fmt, GBM_BO_USE_LINEAR | GBM_BO_USE_RENDERING);
        slots[i].dmabuf_fd = gbm_bo_get_fd(slots[i].bo);
        slots[i].stride = gbm_bo_get_stride(slots[i].bo);
        slots[i].modifier = gbm_bo_get_modifier(slots[i].bo);
        slots[i].size = (VkDeviceSize)slots[i].stride * st.height;
        struct zwp_linux_buffer_params_v1 *params = zwp_linux_dmabuf_v1_create_params(st.dmabuf);
        zwp_linux_buffer_params_v1_add(params, slots[i].dmabuf_fd, 0, 0, slots[i].stride,
            (uint32_t)(slots[i].modifier >> 32), (uint32_t)(slots[i].modifier & 0xFFFFFFFFu));
        slots[i].wl_buf = zwp_linux_buffer_params_v1_create_immed(params, (int32_t)st.width, (int32_t)st.height, chosen_fmt, 0);
        zwp_linux_buffer_params_v1_destroy(params);

        int vk_fd = dup(slots[i].dmabuf_fd);
        VkMemoryFdPropertiesKHR fdp = { .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR };
        pfn_fd(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, vk_fd, &fdp);
        VkExternalMemoryBufferCreateInfo embi = { .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT };
        vkCreateBuffer(dev, &(VkBufferCreateInfo){ .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &embi, .size = slots[i].size, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE }, NULL, &slots[i].vk_buf);
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, slots[i].vk_buf, &mr);
        uint32_t mt = find_mem(&mp, mr.memoryTypeBits & fdp.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkMemoryDedicatedAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, .buffer = slots[i].vk_buf };
        VkImportMemoryFdInfoKHR imp = { .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, .pNext = &dai, .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, .fd = vk_fd };
        vkAllocateMemory(dev, &(VkMemoryAllocateInfo){ .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &imp, .allocationSize = mr.size, .memoryTypeIndex = mt }, NULL, &slots[i].vk_mem);
        vkBindBufferMemory(dev, slots[i].vk_buf, slots[i].vk_mem, 0);
    }
    if (capture_blocking(&st, sess, slots[0].wl_buf, 2000) <= 0) {
        fprintf(stderr, "warning: initial capture timed out; continuing with live buffer\n");
    }

    // 5. Buffers + pipelines (crop_diff_patch.spv + overview_slice.spv)
    VkDeviceMemory mem_g, mem_f, mem_d, mem_s, mem_sl;
    VkMemoryPropertyFlags dl = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VkMemoryPropertyFlags uma = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkBuffer buf_g  = make_buf(dev, &mp, GLOB_SZ * GLOB_SZ * 3 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dl, &mem_g, NULL);
    VkBuffer buf_f  = make_buf(dev, &mp, FOV_SZ  * FOV_SZ  * 3 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dl, &mem_f, NULL);
    VkBuffer buf_d  = make_buf(dev, &mp, GLOB_SZ * GLOB_SZ * 4,     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dl, &mem_d, NULL);
    void *stats_raw = NULL;
    VkBuffer buf_s  = make_buf(dev, &mp, sizeof(struct stats_gpu),  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, uma, &mem_s, &stats_raw);
    VkBuffer buf_sl = make_buf(dev, &mp, (VkDeviceSize)OV_W * OV_H * 3 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dl, &mem_sl, NULL);

    VkShaderModule sm_diff = load_spv(dev, "./crop_diff_patch.spv");
    VkDescriptorSetLayoutBinding bs6[6];
    for (int i = 0; i < 6; i++) bs6[i] = (VkDescriptorSetLayoutBinding){ i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL };
    VkDescriptorSetLayout dsl_diff; vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){ .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 6, .pBindings = bs6 }, NULL, &dsl_diff);
    VkPipelineLayout pl_diff; vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){ .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl_diff, .pushConstantRangeCount = 1, .pPushConstantRanges = &(VkPushConstantRange){ VK_SHADER_STAGE_COMPUTE_BIT, 0, 32 } }, NULL, &pl_diff);
    VkPipeline pipe_diff; vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &(VkComputePipelineCreateInfo){ .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm_diff, .pName = "main" }, .layout = pl_diff }, NULL, &pipe_diff);

    VkShaderModule sm_slice = load_spv(dev, "./runtime/shaders/overview_slice.spv");
    VkDescriptorSetLayoutBinding bs2[2] = {
        { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
    };
    VkDescriptorSetLayout dsl_slice; vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){ .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = bs2 }, NULL, &dsl_slice);
    VkPipelineLayout pl_slice; vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){ .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl_slice, .pushConstantRangeCount = 1, .pPushConstantRanges = &(VkPushConstantRange){ VK_SHADER_STAGE_COMPUTE_BIT, 0, 36 } }, NULL, &pl_slice);
    VkPipeline pipe_slice; vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &(VkComputePipelineCreateInfo){ .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm_slice, .pName = "main" }, .layout = pl_slice }, NULL, &pipe_slice);

    VkDescriptorPool dp; vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){ .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 4, .poolSizeCount = 1, .pPoolSizes = &(VkDescriptorPoolSize){ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16 } }, NULL, &dp);
    VkDescriptorSet dsets_diff[2], dsets_slice[2];
    for (int i = 0; i < 2; i++) {
        vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){ .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl_diff }, &dsets_diff[i]);
        VkDescriptorBufferInfo bi[6] = {
            { slots[i].vk_buf, 0, VK_WHOLE_SIZE },
            { slots[1-i].vk_buf, 0, VK_WHOLE_SIZE },
            { buf_g, 0, VK_WHOLE_SIZE }, { buf_f, 0, VK_WHOLE_SIZE },
            { buf_d, 0, VK_WHOLE_SIZE }, { buf_s, 0, VK_WHOLE_SIZE },
        };
        VkWriteDescriptorSet w[6];
        for (int b = 0; b < 6; b++) w[b] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets_diff[i], .dstBinding = b, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[b] };
        vkUpdateDescriptorSets(dev, 6, w, 0, NULL);

        vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){ .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl_slice }, &dsets_slice[i]);
        VkDescriptorBufferInfo bs_i[2] = {
            { slots[i].vk_buf, 0, VK_WHOLE_SIZE },
            { buf_sl, 0, VK_WHOLE_SIZE },
        };
        VkWriteDescriptorSet ws[2];
        for (int b = 0; b < 2; b++) ws[b] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets_slice[i], .dstBinding = b, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bs_i[b] };
        vkUpdateDescriptorSets(dev, 2, ws, 0, NULL);
    }

    VkCommandPool cp; vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){ .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = qfi }, NULL, &cp);
    VkCommandBuffer cbs[3]; vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){ .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 3 }, cbs);
    VkFence fence; vkCreateFence(dev, &(VkFenceCreateInfo){ .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }, NULL, &fence);
    VkQueryPool qp; vkCreateQueryPool(dev, &(VkQueryPoolCreateInfo){ .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 4 }, NULL, &qp);

    // 6. VisionVK Q8_0 + LoomBridge
    VisionVK *vis = vision_vk_create_attached(inst, pd, dev, queue, qfi,
        "./models/mmproj-LFM3-VL-2B-Q8_0.gguf",
        "./runtime/shaders",
        256);
    printf("VisionVK Q8_0 attached on %s (weights=%.2f MiB, scratch=%.2f MiB)\n",
           pdp.deviceName, vision_vk_weight_bytes(vis)/(1024.0*1024), vision_vk_scratch_bytes(vis)/(1024.0*1024));

    LoomBridge *lb = loom_bridge_create(
        "./runtime/lfm3_vision_overlay",
        "./models/LFM3-VL-2B-Q4_K_M.gguf",
        "./models/LFM3-VL-2B-loom/tokenizer.json",
        "amdgpu://?completion_spin_ns=4294967295",
        512, 40960);
    if (!lb) { fprintf(stderr, "loom_bridge_create failed\n"); return 1; }

    // 7. Dry-run HID pipe (NEVER opens /dev/uinput!)
    int uip[2];
    if (pipe2(uip, O_NONBLOCK) != 0) return 1;

    int rc = 0;
    rc |= run_foveated_demo_test(&st, slots, dev, queue, qfi,
        pipe_diff, pl_diff, dsets_diff, pipe_slice, pl_slice, dsets_slice,
        buf_s, (struct stats_gpu *)stats_raw, buf_sl, cbs[0], cbs[2], fence, qp,
        vis, lb, ah, uip[0], uip[1], esc_log);

    CropRect fov32 = make_fovea_crop(STAGE_FOVEA_M32, (float)st.width * 0.5f, (float)st.height * 0.5f, st.width, st.height);
    CropRect fov64 = make_fovea_crop(STAGE_FOVEA_M64, (float)st.width * 0.5f, (float)st.height * 0.5f, st.width, st.height);

    run_serial_v2("SERIAL v2 FOVEA M=32 + LoomBridge + hidden + action_heads + dry-run HID",
        &st, sess, slots, dev, queue, qfi, pdp.limits.timestampPeriod,
        pipe_diff, pl_diff, dsets_diff, pipe_slice, pl_slice, dsets_slice,
        buf_s, buf_sl, cbs, cbs[2], fence, qp,
        vis, &fov32, lb, ah, uip[0], uip[1], 15, 100);

    run_serial_v2("SERIAL v2 FOVEA M=64 + LoomBridge + hidden + action_heads + dry-run HID",
        &st, sess, slots, dev, queue, qfi, pdp.limits.timestampPeriod,
        pipe_diff, pl_diff, dsets_diff, pipe_slice, pl_slice, dsets_slice,
        buf_s, buf_sl, cbs, cbs[2], fence, qp,
        vis, &fov64, lb, ah, uip[0], uip[1], 10, 60);

    // Re-record M=32 command buffers for 1-tick overlap benchmark
    for (int i = 0; i < 2; i++) {
        record_diff_and_slice(cbs[i], qfi, st.width, st.height, &slots[i],
            pipe_diff, pl_diff, dsets_diff[i], pipe_slice, pl_slice, dsets_slice[i],
            buf_s, &fov32, qp);
    }
    record_vision_only(cbs[2], vis, buf_sl, &fov32, qp);
    run_overlap_v2(dev, queue, cbs[0], cbs[2], fence, vis, &fov32, lb, ah, uip[0], uip[1], 10, n_overlap);

    close(uip[0]); close(uip[1]);
    loom_bridge_destroy(lb);
    vision_vk_destroy(vis);
    action_heads_destroy(ah);
    vkDestroyQueryPool(dev, qp, NULL); vkDestroyFence(dev, fence, NULL); vkDestroyCommandPool(dev, cp, NULL);
    vkDestroyDescriptorPool(dev, dp, NULL);
    vkDestroyPipeline(dev, pipe_diff, NULL); vkDestroyPipelineLayout(dev, pl_diff, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl_diff, NULL); vkDestroyShaderModule(dev, sm_diff, NULL);
    vkDestroyPipeline(dev, pipe_slice, NULL); vkDestroyPipelineLayout(dev, pl_slice, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl_slice, NULL); vkDestroyShaderModule(dev, sm_slice, NULL);
    vkDestroyBuffer(dev, buf_g, NULL); vkFreeMemory(dev, mem_g, NULL);
    vkDestroyBuffer(dev, buf_f, NULL); vkFreeMemory(dev, mem_f, NULL);
    vkDestroyBuffer(dev, buf_d, NULL); vkFreeMemory(dev, mem_d, NULL);
    vkUnmapMemory(dev, mem_s); vkDestroyBuffer(dev, buf_s, NULL); vkFreeMemory(dev, mem_s, NULL);
    vkDestroyBuffer(dev, buf_sl, NULL); vkFreeMemory(dev, mem_sl, NULL);
    for (int i = 0; i < 2; i++) {
        vkDestroyBuffer(dev, slots[i].vk_buf, NULL); vkFreeMemory(dev, slots[i].vk_mem, NULL);
        wl_buffer_destroy(slots[i].wl_buf); close(slots[i].dmabuf_fd); gbm_bo_destroy(slots[i].bo);
    }
    ext_image_copy_capture_session_v1_destroy(sess);
    ext_image_capture_source_v1_destroy(source);
    vkDestroyDevice(dev, NULL); vkDestroyInstance(inst, NULL);
    gbm_device_destroy(gbm); close(drm_fd);
    wl_display_disconnect(st.display);
    return rc;
}
