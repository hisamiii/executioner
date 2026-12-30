#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <gbm.h>
#include <inttypes.h>
#include <linux/input.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#include <wayland-client.h>

#include "../proto/ext-image-capture-source-v1-client-protocol.h"
#include "../proto/ext-image-copy-capture-v1-client-protocol.h"
#include "../proto/linux-dmabuf-v1-client-protocol.h"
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

static double pct(double *arr, size_t n, double p) {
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

static double mean_arr(const double *a, size_t n) {
    if (!n) return 0.0;
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += a[i];
    return s / (double)n;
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

// Persistent HTTP/1.1 keep-alive client to loom-serve
static int http_connect(const char *ip, int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    struct sockaddr_in sa = { .sin_family = AF_INET, .sin_port = htons((uint16_t)port) };
    inet_pton(AF_INET, ip, &sa.sin_addr);
    if (connect(fd, (struct sockaddr *)&sa, sizeof(sa)) < 0) { close(fd); return -1; }
    return fd;
}

static double parse_json_num(const char *buf, const char *key) {
    const char *p = strstr(buf, key);
    if (!p) return -1.0;
    p += strlen(key);
    while (*p == ' ' || *p == ':') p++;
    return strtod(p, NULL);
}

static int http_post_chat(int fd, const char *req_hdr, size_t hdr_len, const char *body, size_t body_len,
                          double *prompt_n, double *prompt_ms, double *queue_ms)
{
    if (send(fd, req_hdr, hdr_len, MSG_NOSIGNAL) != (ssize_t)hdr_len) return -1;
    if (send(fd, body, body_len, MSG_NOSIGNAL) != (ssize_t)body_len) return -1;

    char resp[16384];
    size_t got = 0;
    int content_len = -1;
    size_t hdr_end = 0;
    while (got < sizeof(resp) - 1) {
        ssize_t n = recv(fd, resp + got, sizeof(resp) - 1 - got, 0);
        if (n <= 0) return -1;
        got += (size_t)n;
        resp[got] = 0;
        if (!hdr_end) {
            char *e = strstr(resp, "\r\n\r\n");
            if (e) {
                hdr_end = (size_t)(e - resp) + 4;
                char *cl = strcasestr(resp, "Content-Length:");
                if (cl) content_len = atoi(cl + 15);
            }
        }
        if (hdr_end && content_len >= 0 && (int)(got - hdr_end) >= content_len) break;
    }
    if (got == 0) return -1;
    if (!strstr(resp, "200 OK")) { fprintf(stderr, "HTTP non-200: %.200s\n", resp); return -2; }
    if (prompt_n)  *prompt_n  = parse_json_num(resp + hdr_end, "\"prompt_n\"");
    if (prompt_ms) *prompt_ms = parse_json_num(resp + hdr_end, "\"prompt_ms\"");
    if (queue_ms)  *queue_ms  = parse_json_num(resp + hdr_end, "\"queue_ms\"");
    return 0;
}

static long read_proc_kb(pid_t pid, const char *key) {
    char path[64], line[256];
    snprintf(path, sizeof(path), "/proc/%d/status", (int)pid);
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    long val = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, strlen(key)) == 0) {
            val = atol(line + strlen(key));
            break;
        }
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

static void run_mode(
    const char *label,
    struct wl_state *st,
    struct ext_image_copy_capture_session_v1 *session,
    struct dmabuf_slot slots[2],
    VkDevice dev, VkQueue queue, uint32_t qfi, float ts_period_ns,
    VkPipeline pipe_diff, VkPipelineLayout pl_diff, VkDescriptorSet dsets[2],
    VkBuffer stats_buf, struct stats_gpu *stats_map,
    VkBuffer fov_buf, VkBuffer m32_buf,
    VkCommandBuffer cb, VkFence fence, VkQueryPool qp,
    VisionVK *vis,
    uint32_t vis_w, uint32_t vis_h, uint32_t vis_m,
    int http_fd, int a_reps,
    int uinput_sink_fd,
    pid_t loom_pid,
    int n_warmup, int n_runs)
{
    char content[256] = {0};
    for (int i = 0; i < a_reps; i++) strcat(content, "a ");
    char body[512];
    int body_len = snprintf(body, sizeof(body),
        "{\"model\":\"LiquidAI/LFM3-VL-2B\",\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}],\"max_tokens\":1,\"temperature\":0.0,\"stream\":false}",
        content);
    char hdr[256];
    int hdr_len = snprintf(hdr, sizeof(hdr),
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:18089\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: keep-alive\r\n\r\n",
        body_len);

    // Note: in fresh-session mode we always get immediate frames on live niri!
    struct ext_output_image_capture_source_manager_v1 *src_mgr = st->src_mgr;
    (void)src_mgr;
    double *cap_ms = calloc((size_t)n_runs, sizeof(double));
    double *diff_gpu_ms = calloc((size_t)n_runs, sizeof(double));
    double *vis_gpu_ms = calloc((size_t)n_runs, sizeof(double));
    double *vis_wall_ms = calloc((size_t)n_runs, sizeof(double));
    double *bb_wall_ms = calloc((size_t)n_runs, sizeof(double));
    double *bb_srv_ms = calloc((size_t)n_runs, sizeof(double));
    double *bb_q_ms = calloc((size_t)n_runs, sizeof(double));
    double *ui_ms = calloc((size_t)n_runs, sizeof(double));
    double *e2e_ms = calloc((size_t)n_runs, sizeof(double));
    double last_pn = 0;
    uint64_t peak_vram = 0, peak_gtt = 0;
    int cur_slot = 0;
    float emb_checksum = 0.0f;

    int total = n_warmup + n_runs;
    for (int it = 0; it < total; it++) {
        // Fresh session for immediate compositor grab (same as bench_dmabuf --fresh)
        struct ext_image_capture_source_v1 *source = ext_output_image_capture_source_manager_v1_create_source(st->src_mgr, st->output);
        st->session_done = false;
        struct ext_image_copy_capture_session_v1 *sess = ext_image_copy_capture_manager_v1_create_session(
            st->cap_mgr, source, EXT_IMAGE_COPY_CAPTURE_MANAGER_V1_OPTIONS_PAINT_CURSORS);
        ext_image_copy_capture_session_v1_add_listener(sess, &sess_listener, st);
        while (!st->session_done && wl_display_dispatch(st->display) >= 0) {}

        uint64_t t0 = now_ns();
        st->frame_done = false; st->frame_failed = false;
        struct ext_image_copy_capture_frame_v1 *frame = ext_image_copy_capture_session_v1_create_frame(sess);
        ext_image_copy_capture_frame_v1_add_listener(frame, &frame_listener, st);
        ext_image_copy_capture_frame_v1_attach_buffer(frame, slots[cur_slot].wl_buf);
        ext_image_copy_capture_frame_v1_capture(frame);
        wl_display_flush(st->display);
        while (!st->frame_done) {
            while (wl_display_prepare_read(st->display) != 0) wl_display_dispatch_pending(st->display);
            if (st->frame_done) { wl_display_cancel_read(st->display); break; }
            wl_display_flush(st->display);
            struct pollfd pfd = { .fd = wl_display_get_fd(st->display), .events = POLLIN };
            if (poll(&pfd, 1, 2000) > 0) { wl_display_read_events(st->display); wl_display_dispatch_pending(st->display); }
            else { wl_display_cancel_read(st->display); break; }
        }
        uint64_t t_cap = now_ns();
        ext_image_copy_capture_frame_v1_destroy(frame);
        ext_image_copy_capture_session_v1_destroy(sess);
        ext_image_capture_source_v1_destroy(source);
        (void)session;

        // Dispatch crop_diff_patch.spv + GPU crop of 256x128 (if M=32) or direct zero-copy 256x256 (if M=64)
        uint32_t pc[8] = {
            st->width, st->height, slots[cur_slot].stride / 4,
            GLOB_SZ, FOV_SZ,
            st->width > FOV_SZ ? (st->width - FOV_SZ) / 2 : 0,
            st->height > FOV_SZ ? (st->height - FOV_SZ) / 2 : 0,
            8u
        };
        vkResetCommandBuffer(cb, 0);
        vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){ .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT });
        vkCmdResetQueryPool(cb, qp, 0, 4);
        vkCmdFillBuffer(cb, stats_buf, 0, sizeof(struct stats_gpu), 0);
        VkMemoryBarrier mb0 = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb0, 0, NULL, 0, NULL);
        VkBufferMemoryBarrier bb_acq = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = 0, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL, .dstQueueFamilyIndex = qfi,
            .buffer = slots[cur_slot].vk_buf, .offset = 0, .size = VK_WHOLE_SIZE,
        };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 1, &bb_acq, 0, NULL);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_diff);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_diff, 0, 1, &dsets[cur_slot], 0, NULL);
        vkCmdPushConstants(cb, pl_diff, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
        vkCmdDispatch(cb, (GLOB_SZ + 15) / 16, (GLOB_SZ + 15) / 16, 1);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);

        VkBuffer vis_in = fov_buf;
        VkDeviceSize vis_in_sz = (VkDeviceSize)FOV_SZ * FOV_SZ * 3 * sizeof(float);
        if (vis_m == 32u) {
            // GPU-side copy of top 128 rows (256x128) of R,G,B planes from fovea_rgb -> m32_buf (zero CPU copy!)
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
            vis_in = m32_buf;
            vis_in_sz = plane_dst * 3;
        } else {
            VkMemoryBarrier mbv = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT };
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mbv, 0, NULL, 0, NULL);
        }

        // Real VisionVK encode directly in the SAME single Vulkan command buffer!
        // crop_diff_patch outputs [0, 1], so pix_scale=2.0, pix_bias=-1.0 gives exact (x - 0.5) / 0.5!
        vision_vk_record(vis, cb, vis_in, vis_in_sz, vis_w, vis_h, 2.0f, -1.0f, qp, 2, 3);

        VkMemoryBarrier mb_out = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb_out, 0, NULL, 0, NULL);
        vkEndCommandBuffer(cb);

        uint64_t tg0 = now_ns();
        vkResetFences(dev, 1, &fence);
        vkQueueSubmit(queue, 1, &(VkSubmitInfo){ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb }, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        uint64_t tg1 = now_ns();

        // Touch output embedding so host read is genuinely part of measured critical path
        const float *emb = vision_vk_output_ptr(vis);
        emb_checksum += emb[0] + emb[vis_m * 2048 - 1];

        uint64_t ts[4] = {0};
        vkGetQueryPoolResults(dev, qp, 0, 4, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);

        // Live loom-serve backbone call (exact aligned pp32+tg1 or pp64+tg1)
        uint64_t tb0 = now_ns();
        double pn = 0, pms = 0, qms = 0;
        int hrc = http_post_chat(http_fd, hdr, (size_t)hdr_len, body, (size_t)body_len, &pn, &pms, &qms);
        if (hrc == -1) {
            close(http_fd);
            http_fd = http_connect("127.0.0.1", 18089);
            if (http_fd >= 0) hrc = http_post_chat(http_fd, hdr, (size_t)hdr_len, body, (size_t)body_len, &pn, &pms, &qms);
        }
        uint64_t tb1 = now_ns();
        if (hrc != 0) { fprintf(stderr, "loom-serve HTTP failed rc=%d (it=%d)\n", hrc, it); exit(20); }

        // Isolated dry-run uinput write (local pipe only, NEVER opens /dev/uinput!)
        uint64_t tu0 = now_ns();
        struct input_event evs[3] = {
            { .type = EV_REL, .code = REL_X, .value = 1 },
            { .type = EV_REL, .code = REL_Y, .value = 0 },
            { .type = EV_SYN, .code = SYN_REPORT, .value = 0 },
        };
        ssize_t wr = write(uinput_sink_fd, evs, sizeof(evs));
        (void)wr;
        uint64_t tu1 = now_ns();

        // Drain pipe so it never blocks
        struct input_event drain[3];
        ssize_t rd = read(uinput_sink_fd - 1, drain, sizeof(drain)); // fd[0] is sink-1 for pipe()
        (void)rd;

        if (it >= n_warmup) {
            int k = it - n_warmup;
            cap_ms[k]      = (double)(t_cap - t0) / 1e6;
            diff_gpu_ms[k] = (double)(ts[1] - ts[0]) * ts_period_ns / 1e6;
            vis_gpu_ms[k]  = (double)(ts[3] - ts[2]) * ts_period_ns / 1e6;
            vis_wall_ms[k] = (double)(tg1 - tg0) / 1e6; // fused diff+copy+vision submit->wait
            bb_wall_ms[k]  = (double)(tb1 - tb0) / 1e6;
            bb_srv_ms[k]   = pms;
            bb_q_ms[k]     = qms;
            ui_ms[k]       = (double)(tu1 - tu0) / 1e6;
            e2e_ms[k]      = (double)(tu1 - t0) / 1e6;
            last_pn = pn;
            uint64_t vram = read_u64_file("/sys/class/drm/card1/device/mem_info_vram_used");
            uint64_t gtt  = read_u64_file("/sys/class/drm/card1/device/mem_info_gtt_used");
            if (vram > peak_vram) peak_vram = vram;
            if (gtt  > peak_gtt)  peak_gtt  = gtt;
        }
        cur_slot = 1 - cur_slot;
        (void)stats_map;
    }

    long self_hwm_kb = read_proc_kb(getpid(), "VmHWM:");
    long loom_hwm_kb = read_proc_kb(loom_pid, "VmHWM:");
    double e2e_p50 = pct(e2e_ms, n_runs, 0.50);
    double e2e_p95 = pct(e2e_ms, n_runs, 0.95);
    double cap_p50 = pct(cap_ms, n_runs, 0.50);
    double diff_p50 = pct(diff_gpu_ms, n_runs, 0.50);
    double visg_p50 = pct(vis_gpu_ms, n_runs, 0.50);
    double visw_p50 = pct(vis_wall_ms, n_runs, 0.50);
    double bbw_p50 = pct(bb_wall_ms, n_runs, 0.50);
    double bbs_p50 = pct(bb_srv_ms, n_runs, 0.50);
    double bbq_p50 = pct(bb_q_ms, n_runs, 0.50);
    double ui_p50  = pct(ui_ms, n_runs, 0.50);

    printf("\n=== LIVE E2E [%s] (M=%u, prompt_n=%.0f, n=%d, chk=%.4f) ===\n", label, vis_m, last_pn, n_runs, emb_checksum);
    printf("  niri capture wait    : p50=%6.3f ms  p95=%6.3f ms  mean=%6.3f ms\n", cap_p50, pct(cap_ms, n_runs, 0.95), mean_arr(cap_ms, n_runs));
    printf("  crop_diff_patch GPU  : p50=%6.4f ms  p95=%6.4f ms\n", diff_p50, pct(diff_gpu_ms, n_runs, 0.95));
    printf("  VisionVK F16 GPU     : p50=%6.3f ms  p95=%6.3f ms\n", visg_p50, pct(vis_gpu_ms, n_runs, 0.95));
    printf("  fused diff+vis wall  : p50=%6.3f ms  p95=%6.3f ms\n", visw_p50, pct(vis_wall_ms, n_runs, 0.95));
    printf("  loom-serve HTTP wall : p50=%6.3f ms  p95=%6.3f ms  (srv prompt=%.3f ms, queue=%.3f ms)\n", bbw_p50, pct(bb_wall_ms, n_runs, 0.95), bbs_p50, bbq_p50);
    printf("  dry-run uinput write : p50=%6.4f ms  p95=%6.4f ms\n", ui_p50, pct(ui_ms, n_runs, 0.95));
    printf("  TOTAL E2E (SERIAL)   : p50=%6.3f ms  p95=%6.3f ms  (%.1f Hz p50 / %.1f Hz p95)\n",
           e2e_p50, e2e_p95, 1000.0 / e2e_p50, 1000.0 / e2e_p95);
    printf("  TOTAL (srv-only bb)  : p50=%6.3f ms  (%.1f Hz)  | 1-tick pipelined stage_max=%.3f ms (%.1f Hz)\n",
           cap_p50 + visw_p50 + bbs_p50 + ui_p50,
           1000.0 / (cap_p50 + visw_p50 + bbs_p50 + ui_p50),
           fmax(cap_p50 + visw_p50, bbw_p50),
           1000.0 / fmax(cap_p50 + visw_p50, bbw_p50));
    printf("  MEM: self VmHWM=%.1f MiB | loom-serve VmHWM=%.1f MiB | peak VRAM=%.1f MiB | peak GTT=%.1f MiB | sum(RSS+VRAM)=%.2f GiB\n",
           self_hwm_kb / 1024.0, loom_hwm_kb / 1024.0,
           peak_vram / (1024.0*1024), peak_gtt / (1024.0*1024),
           (self_hwm_kb * 1024.0 + loom_hwm_kb * 1024.0 + peak_vram) / (1024.0*1024*1024));
    printf("  60 Hz gate (<=16.67 ms serial p50): %s\n", e2e_p50 <= 16.67 ? "PASS" : "FAIL");

    free(cap_ms); free(diff_gpu_ms); free(vis_gpu_ms); free(vis_wall_ms);
    free(bb_wall_ms); free(bb_srv_ms); free(bb_q_ms); free(ui_ms); free(e2e_ms);
}

int main(void) {
    // 1. Read loom-serve PID
    pid_t loom_pid = 0;
    {
        FILE *f = fopen("<scratch>/helix-desktop/runtime/loom_serve.pid", "r");
        if (f) { int p = 0; if (fscanf(f, "%d", &p) == 1) loom_pid = p; fclose(f); }
    }

    // 2. Wayland live session connect (read-only)
    struct wl_state st = {0};
    st.display = wl_display_connect(NULL);
    if (!st.display) { fprintf(stderr, "ERROR: wl_display_connect failed (WAYLAND_DISPLAY=%s)\n", getenv("WAYLAND_DISPLAY") ? getenv("WAYLAND_DISPLAY") : "NULL"); return 1; }
    st.registry = wl_display_get_registry(st.display);
    wl_registry_add_listener(st.registry, &reg_listener, &st);
    wl_display_roundtrip(st.display);
    if (!st.output || !st.dmabuf || !st.src_mgr || !st.cap_mgr) { fprintf(stderr, "ERROR: missing Wayland capture globals\n"); return 1; }

    struct ext_image_capture_source_v1 *source = ext_output_image_capture_source_manager_v1_create_source(st.src_mgr, st.output);
    struct ext_image_copy_capture_session_v1 *session = ext_image_copy_capture_manager_v1_create_session(
        st.cap_mgr, source, EXT_IMAGE_COPY_CAPTURE_MANAGER_V1_OPTIONS_PAINT_CURSORS);
    ext_image_copy_capture_session_v1_add_listener(session, &sess_listener, &st);
    while (!st.session_done && wl_display_dispatch(st.display) >= 0) {}
    uint32_t chosen_fmt = st.has_xrgb ? DRM_FORMAT_XRGB8888 : DRM_FORMAT_ARGB8888;
    printf("niri live output: %ux%u fmt=0x%x (zero-copy DMA-BUF)\n", st.width, st.height, chosen_fmt);
    ext_image_copy_capture_session_v1_destroy(session);
    ext_image_capture_source_v1_destroy(source);

    int drm_fd = open("/dev/dri/renderD128", O_RDWR);
    struct gbm_device *gbm = gbm_create_device(drm_fd);

    // 3. Single shared Vulkan 1.3 device (DMA-BUF import + coopmat VisionVK!)
    VkInstance inst;
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3 };
    if (vkCreateInstance(&(VkInstanceCreateInfo){ .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app }, NULL, &inst) != VK_SUCCESS) return 1;
    uint32_t npd = 1; VkPhysicalDevice pd; vkEnumeratePhysicalDevices(inst, &npd, &pd);
    VkPhysicalDeviceProperties pdp; vkGetPhysicalDeviceProperties(pd, &pdp);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    uint32_t qfi = 0;
    {
        uint32_t nqf = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, NULL);
        VkQueueFamilyProperties *qfs = malloc(nqf * sizeof(*qfs));
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfs);
        for (uint32_t i = 0; i < nqf; i++) if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }
        free(qfs);
    }
    const char *exts[] = {
        VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        "VK_KHR_cooperative_matrix",
        "VK_KHR_shader_float16_int8",
        "VK_KHR_16bit_storage",
        "VK_EXT_subgroup_size_control",
    };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, .cooperativeMatrix = VK_TRUE };
    VkPhysicalDeviceSubgroupSizeControlFeatures sgf = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES, .pNext = &cmf, .subgroupSizeControl = VK_TRUE, .computeFullSubgroups = VK_TRUE };
    VkPhysicalDeviceShaderFloat16Int8Features f16f = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, .pNext = &sgf, .shaderFloat16 = VK_TRUE };
    VkPhysicalDevice16BitStorageFeatures s16f = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, .pNext = &f16f, .storageBuffer16BitAccess = VK_TRUE };
    VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &s16f };
    float prio = 1.0f;
    VkDevice dev;
    if (vkCreateDevice(pd, &(VkDeviceCreateInfo){
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f2,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){ .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qfi, .queueCount = 1, .pQueuePriorities = &prio },
        .enabledExtensionCount = 7, .ppEnabledExtensionNames = exts,
    }, NULL, &dev) != VK_SUCCESS) { fprintf(stderr, "vkCreateDevice failed\n"); return 1; }
    VkQueue queue; vkGetDeviceQueue(dev, qfi, 0, &queue);
    PFN_vkGetMemoryFdPropertiesKHR pfn_fd = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(dev, "vkGetMemoryFdPropertiesKHR");

    // 4. Allocate 2 linear GBM DMA-BUFs & import zero-copy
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

    VkShaderModule sm_diff = load_spv(dev, "<scratch>/helix-desktop/crop_diff_patch.spv");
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
    VkCommandBuffer cb; vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){ .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 }, &cb);
    VkFence fence; vkCreateFence(dev, &(VkFenceCreateInfo){ .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }, NULL, &fence);
    VkQueryPool qp; vkCreateQueryPool(dev, &(VkQueryPoolCreateInfo){ .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 4 }, NULL, &qp);

    // 6. Attach VisionVK to the EXACT same VkDevice / VkQueue!
    VisionVK *vis = vision_vk_create_attached(inst, pd, dev, queue, qfi,
        "<scratch>/helix-desktop/models/mmproj-LFM3-VL-2B-F16.gguf",
        "<scratch>/helix-desktop/runtime/shaders",
        256);
    printf("VisionVK attached on shared %s (weights=%.1f MiB, scratch=%.1f MiB)\n",
        pdp.deviceName, vision_vk_weight_bytes(vis)/(1024.0*1024), vision_vk_scratch_bytes(vis)/(1024.0*1024));

    // 7. Connect persistent keep-alive HTTP socket to loom-serve
    int http_fd = http_connect("127.0.0.1", 18089);
    if (http_fd < 0) { fprintf(stderr, "ERROR: cannot connect to loom-serve 127.0.0.1:18089\n"); return 1; }

    // 8. Isolated dry-run uinput pipe (NEVER opens /dev/uinput!)
    int uip[2];
    if (pipe(uip) != 0) return 1;

    run_mode("M=32 dirty-crop + pp32+tg1", &st, NULL, slots, dev, queue, qfi, pdp.limits.timestampPeriod,
             pipe_diff, pl_diff, dsets, buf_s, stats_ptr, buf_f, buf_m32, cb, fence, qp, vis,
             256, 128, 32, http_fd, 21, uip[1], loom_pid, 10, 50);

    run_mode("M=64 fovea + pp64+tg1", &st, NULL, slots, dev, queue, qfi, pdp.limits.timestampPeriod,
             pipe_diff, pl_diff, dsets, buf_s, stats_ptr, buf_f, buf_m32, cb, fence, qp, vis,
             256, 256, 64, http_fd, 53, uip[1], loom_pid, 10, 50);

    close(uip[0]); close(uip[1]);
    close(http_fd);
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
    vkDestroyDevice(dev, NULL); vkDestroyInstance(inst, NULL);
    gbm_device_destroy(gbm); close(drm_fd);
    wl_display_disconnect(st.display);
    return 0;
}
