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
#include "loom_bridge.h"
#include "vision_vk.h"

#define DRM_FORMAT_XRGB8888 0x34325258u
#define DRM_FORMAT_ARGB8888 0x34325241u
#define DRM_FORMAT_MOD_LINEAR 0ULL
#define GLOB_SZ 384u
#define FOV_SZ  256u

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

// Record reusable diff command buffer for one DMA-BUF slot (no VisionVK reset conflict!)
static void record_diff_only(
    VkCommandBuffer cb, uint32_t qfi,
    uint32_t img_w, uint32_t img_h,
    struct dmabuf_slot *slot,
    VkPipeline pipe_diff, VkPipelineLayout pl_diff, VkDescriptorSet dset,
    VkBuffer stats_buf, VkBuffer fov_buf, VkBuffer m32_buf,
    uint32_t vis_w, uint32_t vis_h, uint32_t vis_m,
    VkQueryPool qp)
{
    uint32_t pc[8] = {
        img_w, img_h, slot->stride / 4,
        GLOB_SZ, FOV_SZ,
        img_w > FOV_SZ ? (img_w - FOV_SZ) / 2 : 0,
        img_h > FOV_SZ ? (img_h - FOV_SZ) / 2 : 0,
        8u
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
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_diff);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_diff, 0, 1, &dset, 0, NULL);
    vkCmdPushConstants(cb, pl_diff, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    vkCmdDispatch(cb, (GLOB_SZ + 15) / 16, (GLOB_SZ + 15) / 16, 1);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);

    if (vis_m == 32u) {
        VkMemoryBarrier mbc = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mbc, 0, NULL, 0, NULL);
        VkDeviceSize plane_src = (VkDeviceSize)FOV_SZ * FOV_SZ * sizeof(float);
        VkDeviceSize plane_dst = (VkDeviceSize)vis_w * vis_h * sizeof(float);
        VkBufferCopy copies[3] = {
            { 0 * plane_src, 0 * plane_dst, plane_dst },
            { 1 * plane_src, 1 * plane_dst, plane_dst },
            { 2 * plane_src, 2 * plane_dst, plane_dst },
        };
        vkCmdCopyBuffer(cb, fov_buf, m32_buf, 3, copies);
        VkMemoryBarrier mbc2 = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mbc2, 0, NULL, 0, NULL);
    } else {
        VkMemoryBarrier mbv = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mbv, 0, NULL, 0, NULL);
    }
    vkEndCommandBuffer(cb);
}

static void record_vision_only(
    VkCommandBuffer cb, VisionVK *vis,
    VkBuffer fov_buf, VkBuffer m32_buf,
    uint32_t vis_w, uint32_t vis_h, uint32_t vis_m,
    VkQueryPool qp)
{
    VkBuffer vis_in = (vis_m == 32u) ? m32_buf : fov_buf;
    VkDeviceSize vis_in_sz = (vis_m == 32u)
        ? (VkDeviceSize)vis_w * vis_h * 3 * sizeof(float)
        : (VkDeviceSize)FOV_SZ * FOV_SZ * 3 * sizeof(float);
    vkResetCommandBuffer(cb, 0);
    vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){ .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO });
    vision_vk_record(vis, cb, vis_in, vis_in_sz, vis_w, vis_h, 2.0f, -1.0f, qp, 2, 3);
    VkMemoryBarrier mb_out = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb_out, 0, NULL, 0, NULL);
    vkEndCommandBuffer(cb);
}

// Persistent capture session: arms one frame; waits briefly (wait_ms) on live poll,
// returning 1 if a fresh frame arrived or 0 if reusing previous live DMA-BUF (zero session teardown!).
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

// Concurrent overlap worker structs
struct overlap_ctx {
    VkDevice dev;
    VkQueue queue;
    VkCommandBuffer cbs[2];
    VkFence fence;
    LoomBridge *lb;
    const float *emb;
    size_t vis_m;
    volatile double vis_wall_ms;
    volatile double bb_wall_ms;
    volatile int tok;
};

static void *vis_thread_fn(void *arg) {
    struct overlap_ctx *c = arg;
    uint64_t t0 = now_ns();
    vkResetFences(c->dev, 1, &c->fence);
    vkQueueSubmit(c->queue, 1, &(VkSubmitInfo){ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 2, .pCommandBuffers = c->cbs }, c->fence);
    vkWaitForFences(c->dev, 1, &c->fence, VK_TRUE, UINT64_MAX);
    c->vis_wall_ms = (now_ns() - t0) * 1e-6;
    return NULL;
}

static void *bb_thread_fn(void *arg) {
    struct overlap_ctx *c = arg;
    double inj = 0, fwd = 0;
    int32_t tok = 0;
    uint64_t t0 = now_ns();
    loom_bridge_reset(c->lb);
    loom_bridge_prefill_vision(c->lb, c->emb, c->vis_m, NULL, 0, &tok, NULL, &inj, &fwd);
    c->bb_wall_ms = (now_ns() - t0) * 1e-6;
    c->tok = tok;
    return NULL;
}

static void run_serial_mode(
    const char *label,
    struct wl_state *st,
    struct ext_image_copy_capture_session_v1 *sess,
    struct dmabuf_slot slots[2],
    VkDevice dev, VkQueue queue, uint32_t qfi, float ts_period_ns,
    VkPipeline pipe_diff, VkPipelineLayout pl_diff, VkDescriptorSet dsets[2],
    VkBuffer stats_buf, VkBuffer fov_buf, VkBuffer m32_buf,
    VkCommandBuffer cb_diff[2], VkCommandBuffer cb_vis, VkFence fence, VkQueryPool qp,
    VisionVK *vis, uint32_t vis_w, uint32_t vis_h, uint32_t vis_m,
    LoomBridge *lb, int uinput_rd_fd, int uinput_sink_fd,
    int n_warmup, int n_runs,
    double sustained_sec)
{
    // Pre-record BOTH diff command buffers + ONE VisionVK command buffer (zero per-tick descriptor reset!)
    for (int i = 0; i < 2; i++) {
        record_diff_only(cb_diff[i], qfi, st->width, st->height, &slots[i],
            pipe_diff, pl_diff, dsets[i], stats_buf, fov_buf, m32_buf,
            vis_w, vis_h, vis_m, qp);
    }
    record_vision_only(cb_vis, vis, fov_buf, m32_buf, vis_w, vis_h, vis_m, qp);

    size_t max_samples = sustained_sec > 0 ? 10000 : (size_t)n_runs;
    double *cap_ms = calloc(max_samples, sizeof(double));
    double *diff_gpu = calloc(max_samples, sizeof(double));
    double *vis_gpu = calloc(max_samples, sizeof(double));
    double *vis_wall = calloc(max_samples, sizeof(double));
    double *inj_ms = calloc(max_samples, sizeof(double));
    double *fwd_ms = calloc(max_samples, sizeof(double));
    double *ui_ms = calloc(max_samples, sizeof(double));
    double *e2e_ms = calloc(max_samples, sizeof(double));

    int cur_slot = 0;
    struct ext_image_copy_capture_frame_v1 *pending_frame = arm_persistent_frame(st, sess, slots[1 - cur_slot].wl_buf);
    int fresh_frames = 0, reused_frames = 0;
    uint64_t peak_vram = 0, peak_gtt = 0;
    int32_t last_tok = 0;
    float emb_checksum = 0.0f;

    size_t idx = 0;
    uint64_t t_bench_start = 0;
    int total_warmup = n_warmup;
    int it = 0;
    while (1) {
        bool is_meas = (it >= total_warmup);
        if (is_meas && sustained_sec <= 0 && idx >= (size_t)n_runs) break;
        if (is_meas && sustained_sec > 0) {
            if (t_bench_start == 0) t_bench_start = now_ns();
            if ((now_ns() - t_bench_start) * 1e-9 >= sustained_sec || idx >= max_samples) break;
        }

        uint64_t t0 = now_ns();
        // Persistent zero-teardown capture check: non-blocking poll (0 ms on idle -> zero stall!)
        int rc = poll_persistent_frame(st, 0);
        if (rc == 1) {
            ext_image_copy_capture_frame_v1_destroy(pending_frame);
            cur_slot = 1 - cur_slot;
            pending_frame = arm_persistent_frame(st, sess, slots[1 - cur_slot].wl_buf);
            if (is_meas) fresh_frames++;
        } else if (rc == -1) {
            ext_image_copy_capture_frame_v1_destroy(pending_frame);
            pending_frame = arm_persistent_frame(st, sess, slots[1 - cur_slot].wl_buf);
            if (is_meas) reused_frames++;
        } else {
            if (is_meas) reused_frames++;
        }
        uint64_t t_cap = now_ns();

        // Fused diff + M=32 RGB slice + VisionVK Q8_0 (single submit, 2 pre-recorded command buffers!)
        VkCommandBuffer submit_cbs[2] = { cb_diff[cur_slot], cb_vis };
        uint64_t tg0 = now_ns();
        vkResetFences(dev, 1, &fence);
        vkQueueSubmit(queue, 1, &(VkSubmitInfo){ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 2, .pCommandBuffers = submit_cbs }, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        uint64_t tg1 = now_ns();

        uint64_t ts[4] = {0};
        vkGetQueryPoolResults(dev, qp, 0, 4, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);

        const float *emb = vision_vk_output_ptr(vis);
        emb_checksum += emb[0] + emb[vis_m * 2048 - 1];

        // In-process LoomBridge: real raw float[M, 2048] injection into model->state.residual + ppM+tg1!
        uint64_t tb0 = now_ns();
        double inj = 0, fwd = 0;
        int32_t tok = 0;
        loom_bridge_reset(lb);
        if (loom_bridge_prefill_vision(lb, emb, vis_m, NULL, 0, &tok, NULL, &inj, &fwd) != 0) {
            fprintf(stderr, "loom_bridge_prefill_vision failed at it=%d\n", it);
            exit(21);
        }
        uint64_t tb1 = now_ns();
        last_tok = tok;

        // Dry-run HID write to local pipe (NEVER opens /dev/uinput!)
        struct input_event evs[3] = {
            { .type = EV_REL, .code = REL_X, .value = (tok & 1) ? 1 : 0 },
            { .type = EV_REL, .code = REL_Y, .value = (tok & 2) ? 1 : 0 },
            { .type = EV_SYN, .code = SYN_REPORT, .value = 0 },
        };
        uint64_t tu0 = now_ns();
        ssize_t wr = write(uinput_sink_fd, evs, sizeof(evs));
        (void)wr;
        uint64_t tu1 = now_ns();
        // Keep dry-run pipe drained so sustained 60s test never hits EAGAIN
        if ((it & 31) == 0) {
            char drain[4096];
            while (read(uinput_rd_fd, drain, sizeof(drain)) > 0) {}
        }

        if (is_meas) {
            cap_ms[idx]   = (t_cap - t0) * 1e-6;
            diff_gpu[idx] = (double)(ts[1] - ts[0]) * ts_period_ns * 1e-6;
            vis_gpu[idx]  = (double)(ts[3] - ts[2]) * ts_period_ns * 1e-6;
            vis_wall[idx] = (tg1 - tg0) * 1e-6;
            inj_ms[idx]   = inj;
            fwd_ms[idx]   = (tb1 - tb0) * 1e-6 - inj;
            ui_ms[idx]    = (tu1 - tu0) * 1e-6;
            e2e_ms[idx]   = (tu1 - t0) * 1e-6;
            if ((idx & 15) == 0) {
                uint64_t vr = read_u64_file("/sys/class/drm/card1/device/mem_info_vram_used");
                uint64_t gt = read_u64_file("/sys/class/drm/card1/device/mem_info_gtt_used");
                if (vr > peak_vram) peak_vram = vr;
                if (gt > peak_gtt) peak_gtt = gt;
            }
            idx++;
        }
        it++;
    }
    double total_wall_s = (sustained_sec > 0 && t_bench_start > 0) ? (now_ns() - t_bench_start) * 1e-9 : 0.0;
    ext_image_copy_capture_frame_v1_destroy(pending_frame);

    double e50 = pct(e2e_ms, idx, 0.50);
    double e95 = pct(e2e_ms, idx, 0.95);
    double e99 = pct(e2e_ms, idx, 0.99);
    printf("\n=== [%s] (n=%zu, fresh=%d, reused=%d, last_tok=%d, chk=%.3f) ===\n",
           label, idx, fresh_frames, reused_frames, last_tok, emb_checksum);
    printf("  niri persistent poll:   p50=%.4f ms  p95=%.4f ms\n", pct(cap_ms, idx, 0.5), pct(cap_ms, idx, 0.95));
    printf("  crop_diff_patch GPU:    p50=%.4f ms  p95=%.4f ms\n", pct(diff_gpu, idx, 0.5), pct(diff_gpu, idx, 0.95));
    printf("  VisionVK Q8_0 GPU:      p50=%.3f ms  p95=%.3f ms  p99=%.3f ms\n",
           pct(vis_gpu, idx, 0.5), pct(vis_gpu, idx, 0.95), pct(vis_gpu, idx, 0.99));
    printf("  fused diff+copy+vis:    p50=%.3f ms  p95=%.3f ms  p99=%.3f ms\n",
           pct(vis_wall, idx, 0.5), pct(vis_wall, idx, 0.95), pct(vis_wall, idx, 0.99));
    printf("  LoomBridge h2d inject:  p50=%.3f ms  p95=%.3f ms\n", pct(inj_ms, idx, 0.5), pct(inj_ms, idx, 0.95));
    printf("  LoomBridge pp%u+tg1:    p50=%.3f ms  p95=%.3f ms  p99=%.3f ms\n",
           vis_m, pct(fwd_ms, idx, 0.5), pct(fwd_ms, idx, 0.95), pct(fwd_ms, idx, 0.99));
    printf("  dry-run uinput pipe:    p50=%.4f ms  p95=%.4f ms\n", pct(ui_ms, idx, 0.5), pct(ui_ms, idx, 0.95));
    printf("  TOTAL SERIAL E2E:       p50=%.3f ms (%.1f Hz)  p95=%.3f ms (%.1f Hz)  p99=%.3f ms (%.1f Hz)  [%s]\n",
           e50, 1000.0/e50, e95, 1000.0/e95, e99, 1000.0/e99,
           e50 <= 16.67 ? "PASS <= 16.67ms" : "FAIL > 16.67ms");
    if (sustained_sec > 0) {
        printf("  SUSTAINED %.1fs:        %zu ticks = %.2f Hz avg\n", total_wall_s, idx, (double)idx / total_wall_s);
    }
    long rss_kb = read_proc_kb(getpid(), "VmHWM:");
    printf("  MEMORY:                 peak RSS=%.1f MiB  VRAM=%.1f MiB  GTT=%.1f MiB  Total=%.2f GiB\n",
           rss_kb / 1024.0, peak_vram / (1024.0*1024), peak_gtt / (1024.0*1024),
           (rss_kb * 1024.0 + peak_vram + peak_gtt) / (1024.0*1024*1024));

    free(cap_ms); free(diff_gpu); free(vis_gpu); free(vis_wall);
    free(inj_ms); free(fwd_ms); free(ui_ms); free(e2e_ms);
}

static void run_overlap_mode(
    VkDevice dev, VkQueue queue, VkCommandBuffer cb_diff, VkCommandBuffer cb_vis, VkFence fence,
    VisionVK *vis, uint32_t vis_m, LoomBridge *lb, int n_warmup, int n_runs)
{
    struct overlap_ctx ctx = {
        .dev = dev, .queue = queue, .cbs = { cb_diff, cb_vis }, .fence = fence,
        .lb = lb, .emb = vision_vk_output_ptr(vis), .vis_m = vis_m,
    };
    double *vis_w = calloc((size_t)n_runs, sizeof(double));
    double *bb_w  = calloc((size_t)n_runs, sizeof(double));
    double *mx_w  = calloc((size_t)n_runs, sizeof(double));
    // Capture exact peak VRAM/GTT on card1 during overlap
    uint64_t peak_vram = 0, peak_gtt = 0;
    for (int i = 0; i < n_warmup + n_runs; i++) {
        pthread_t tv, tb;
        uint64_t t0 = now_ns();
        pthread_create(&tv, NULL, vis_thread_fn, &ctx);
        pthread_create(&tb, NULL, bb_thread_fn, &ctx);
        pthread_join(tv, NULL);
        pthread_join(tb, NULL);
        double tot = (now_ns() - t0) * 1e-6;
        if (i >= n_warmup) {
            vis_w[i - n_warmup] = ctx.vis_wall_ms;
            bb_w[i - n_warmup]  = ctx.bb_wall_ms;
            mx_w[i - n_warmup]  = tot;
            if ((i & 15) == 0) {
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
    printf("\n=== [OVERLAP 1-TICK PIPELINE M=%u (VisionVK Q8_0 || LoomBridge pp%u+tg1)] (n=%d) ===\n",
           vis_m, vis_m, n_runs);
    printf("  concurrent VisionVK:    p50=%.3f ms  p95=%.3f ms\n", pct(vis_w, n_runs, 0.5), pct(vis_w, n_runs, 0.95));
    printf("  concurrent LoomBridge:  p50=%.3f ms  p95=%.3f ms\n", pct(bb_w, n_runs, 0.5), pct(bb_w, n_runs, 0.95));
    printf("  STEP max(vis, bb):      p50=%.3f ms (%.1f Hz)  p95=%.3f ms (%.1f Hz)  p99=%.3f ms (%.1f Hz)\n",
           m50, 1000.0/m50, m95, 1000.0/m95, m99, 1000.0/m99);
    long rss_kb = read_proc_kb(getpid(), "VmHWM:");
    printf("  MEMORY:                 peak RSS=%.1f MiB  VRAM=%.1f MiB  GTT=%.1f MiB  Total=%.2f GiB\n",
           rss_kb / 1024.0, peak_vram / (1024.0*1024), peak_gtt / (1024.0*1024),
           (rss_kb * 1024.0 + peak_vram + peak_gtt) / (1024.0*1024*1024));
    free(vis_w); free(bb_w); free(mx_w);
}

int main(int argc, char **argv) {
    bool do_sustained = false;
    double sustained_sec = 60.0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--sustained") == 0) do_sustained = true;
        if (strcmp(argv[i], "--sec") == 0 && i + 1 < argc) sustained_sec = atof(argv[++i]);
    }

    // 1. Connect Wayland + bind protocols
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

    // Create ONE persistent niri capture session!
    struct ext_image_capture_source_v1 *source = ext_output_image_capture_source_manager_v1_create_source(st.src_mgr, st.output);
    struct ext_image_copy_capture_session_v1 *sess = ext_image_copy_capture_manager_v1_create_session(
        st.cap_mgr, source, EXT_IMAGE_COPY_CAPTURE_MANAGER_V1_OPTIONS_PAINT_CURSORS);
    ext_image_copy_capture_session_v1_add_listener(sess, &sess_listener, &st);
    while (!st.session_done && wl_display_dispatch(st.display) >= 0) {}
    uint32_t chosen_fmt = st.has_xrgb ? DRM_FORMAT_XRGB8888 : DRM_FORMAT_ARGB8888;
    printf("niri persistent session: %ux%u fmt=0x%x\n", st.width, st.height, chosen_fmt);

    // 2. DRM/GBM
    int drm_fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
    if (drm_fd < 0) { perror("open renderD128"); return 1; }
    struct gbm_device *gbm = gbm_create_device(drm_fd);

    // 3. Vulkan instance + device (shared between DMA-BUF diff & VisionVK Q8_0!)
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

    // 4. Allocate 2 linear DMA-BUF slots + import zero-copy into Vulkan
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
    // Prime slots[0] with one real live desktop frame before timing!
    if (capture_blocking(&st, sess, slots[0].wl_buf, 2000) <= 0) {
        fprintf(stderr, "warning: initial capture timed out; continuing with live buffer\n");
    }

    // 5. crop_diff_patch.spv pipeline + buffers
    VkDeviceMemory mem_g, mem_f, mem_d, mem_s, mem_m32;
    VkMemoryPropertyFlags dl = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VkMemoryPropertyFlags uma = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkBuffer buf_g   = make_buf(dev, &mp, GLOB_SZ * GLOB_SZ * 3 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dl, &mem_g, NULL);
    VkBuffer buf_f   = make_buf(dev, &mp, FOV_SZ  * FOV_SZ  * 3 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, dl, &mem_f, NULL);
    VkBuffer buf_d   = make_buf(dev, &mp, GLOB_SZ * GLOB_SZ * 4,     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dl, &mem_d, NULL);
    void *stats_ptr = NULL;
    VkBuffer buf_s   = make_buf(dev, &mp, sizeof(struct stats_gpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, uma, &mem_s, &stats_ptr);
    VkBuffer buf_m32 = make_buf(dev, &mp, 256u * 128u * 3 * 4,       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, dl, &mem_m32, NULL);

    VkShaderModule sm_diff = load_spv(dev, "./crop_diff_patch.spv");
    VkDescriptorSetLayoutBinding bs[6];
    for (int i = 0; i < 6; i++) bs[i] = (VkDescriptorSetLayoutBinding){ i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL };
    VkDescriptorSetLayout dsl_diff; vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){ .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 6, .pBindings = bs }, NULL, &dsl_diff);
    VkPipelineLayout pl_diff; vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){ .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl_diff, .pushConstantRangeCount = 1, .pPushConstantRanges = &(VkPushConstantRange){ VK_SHADER_STAGE_COMPUTE_BIT, 0, 32 } }, NULL, &pl_diff);
    VkPipeline pipe_diff; vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &(VkComputePipelineCreateInfo){ .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm_diff, .pName = "main" }, .layout = pl_diff }, NULL, &pipe_diff);
    VkDescriptorPool dp; vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){ .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 2, .poolSizeCount = 1, .pPoolSizes = &(VkDescriptorPoolSize){ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 12 } }, NULL, &dp);
    VkDescriptorSet dsets[2];
    for (int i = 0; i < 2; i++) {
        vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){ .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl_diff }, &dsets[i]);
        VkDescriptorBufferInfo bi[6] = {
            { slots[i].vk_buf, 0, VK_WHOLE_SIZE },
            { slots[1-i].vk_buf, 0, VK_WHOLE_SIZE },
            { buf_g, 0, VK_WHOLE_SIZE },
            { buf_f, 0, VK_WHOLE_SIZE },
            { buf_d, 0, VK_WHOLE_SIZE },
            { buf_s, 0, VK_WHOLE_SIZE },
        };
        VkWriteDescriptorSet w[6];
        for (int b = 0; b < 6; b++) w[b] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[i], .dstBinding = b, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[b] };
        vkUpdateDescriptorSets(dev, 6, w, 0, NULL);
    }

    VkCommandPool cp; vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){ .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = qfi }, NULL, &cp);
    VkCommandBuffer cbs[3]; vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){ .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 3 }, cbs);
    VkFence fence; vkCreateFence(dev, &(VkFenceCreateInfo){ .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }, NULL, &fence);
    VkQueryPool qp; vkCreateQueryPool(dev, &(VkQueryPoolCreateInfo){ .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 4 }, NULL, &qp);

    // 6. Attach VisionVK Q8_0 on shared VkDevice/VkQueue!
    VisionVK *vis = vision_vk_create_attached(inst, pd, dev, queue, qfi,
        "./models/mmproj-LFM3-VL-2B-Q8_0.gguf",
        "./runtime/shaders",
        256);
    printf("VisionVK Q8_0 attached on %s (weights=%.2f MiB, scratch=%.2f MiB)\n",
           pdp.deviceName, vision_vk_weight_bytes(vis)/(1024.0*1024), vision_vk_scratch_bytes(vis)/(1024.0*1024));

    // 7. In-process LoomBridge with real raw float vision-embedding injection!
    LoomBridge *lb = loom_bridge_create(
        "./runtime/lfm3_vision_overlay",
        "./models/LFM3-VL-2B-Q4_K_M.gguf",
        "./models/LFM3-VL-2B-loom/tokenizer.json",
        "amdgpu://?completion_spin_ns=4294967295",
        512, 40960);
    if (!lb) { fprintf(stderr, "loom_bridge_create failed\n"); return 1; }

    // 8. Isolated dry-run uinput pipe (NEVER opens /dev/uinput!)
    int uip[2];
    if (pipe2(uip, O_NONBLOCK) != 0) return 1;

    run_serial_mode("SERIAL M=32 Q8_0 + LoomBridge inject pp32+tg1",
        &st, sess, slots, dev, queue, qfi, pdp.limits.timestampPeriod,
        pipe_diff, pl_diff, dsets, buf_s, buf_f, buf_m32, cbs, cbs[2], fence, qp,
        vis, 256, 128, 32, lb, uip[0], uip[1], 15, 100, 0.0);

    run_serial_mode("SERIAL M=64 Q8_0 + LoomBridge inject pp64+tg1",
        &st, sess, slots, dev, queue, qfi, pdp.limits.timestampPeriod,
        pipe_diff, pl_diff, dsets, buf_s, buf_f, buf_m32, cbs, cbs[2], fence, qp,
        vis, 256, 256, 64, lb, uip[0], uip[1], 15, 60, 0.0);

    // Re-record M=32 command buffers for overlap + 60s sustained test!
    for (int i = 0; i < 2; i++) {
        record_diff_only(cbs[i], qfi, st.width, st.height, &slots[i],
            pipe_diff, pl_diff, dsets[i], buf_s, buf_f, buf_m32,
            256, 128, 32, qp);
    }
    record_vision_only(cbs[2], vis, buf_f, buf_m32, 256, 128, 32, qp);
    run_overlap_mode(dev, queue, cbs[0], cbs[2], fence, vis, 32, lb, 10, 60);

    if (do_sustained) {
        run_serial_mode("SUSTAINED 60s SERIAL M=32 Q8_0 + LoomBridge inject pp32+tg1",
            &st, sess, slots, dev, queue, qfi, pdp.limits.timestampPeriod,
            pipe_diff, pl_diff, dsets, buf_s, buf_f, buf_m32, cbs, cbs[2], fence, qp,
            vis, 256, 128, 32, lb, uip[0], uip[1], 10, 0, sustained_sec);
    }

    close(uip[0]); close(uip[1]);
    loom_bridge_destroy(lb);
    vision_vk_destroy(vis);
    vkDestroyQueryPool(dev, qp, NULL); vkDestroyFence(dev, fence, NULL); vkDestroyCommandPool(dev, cp, NULL);
    vkDestroyDescriptorPool(dev, dp, NULL); vkDestroyPipeline(dev, pipe_diff, NULL); vkDestroyPipelineLayout(dev, pl_diff, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl_diff, NULL); vkDestroyShaderModule(dev, sm_diff, NULL);
    vkDestroyBuffer(dev, buf_g, NULL); vkFreeMemory(dev, mem_g, NULL);
    vkDestroyBuffer(dev, buf_f, NULL); vkFreeMemory(dev, mem_f, NULL);
    vkDestroyBuffer(dev, buf_d, NULL); vkFreeMemory(dev, mem_d, NULL);
    vkUnmapMemory(dev, mem_s); vkDestroyBuffer(dev, buf_s, NULL); vkFreeMemory(dev, mem_s, NULL);
    vkDestroyBuffer(dev, buf_m32, NULL); vkFreeMemory(dev, mem_m32, NULL);
    for (int i = 0; i < 2; i++) {
        vkDestroyBuffer(dev, slots[i].vk_buf, NULL); vkFreeMemory(dev, slots[i].vk_mem, NULL);
        wl_buffer_destroy(slots[i].wl_buf); close(slots[i].dmabuf_fd); gbm_bo_destroy(slots[i].bo);
    }
    ext_image_copy_capture_session_v1_destroy(sess);
    ext_image_capture_source_v1_destroy(source);
    vkDestroyDevice(dev, NULL); vkDestroyInstance(inst, NULL);
    gbm_device_destroy(gbm); close(drm_fd);
    wl_display_disconnect(st.display);
    return 0;
}
