#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <gbm.h>
#include <inttypes.h>
#include <libdrm/drm_fourcc.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <wayland-client.h>
#include <vulkan/vulkan.h>
#include <xf86drm.h>

#include "proto/ext-image-capture-source-v1-client-protocol.h"
#include "proto/ext-image-copy-capture-v1-client-protocol.h"
#include "proto/linux-dmabuf-v1-client-protocol.h"

#define GLOB_SZ 384u
#define FOV_SZ  256u
#define MAX_MODS 64
#define MAX_FMTS 32
#define MAX_SAMPLES 2048

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double pct(double *arr, size_t n, double p) {
    if (n == 0) return 0.0;
    double *tmp = malloc(n * sizeof(double));
    memcpy(tmp, arr, n * sizeof(double));
    qsort(tmp, n, sizeof(double), cmp_dbl);
    double idx = p * (double)(n - 1);
    size_t lo = (size_t)idx;
    size_t hi = lo + 1 < n ? lo + 1 : lo;
    double frac = idx - (double)lo;
    double res = tmp[lo] * (1.0 - frac) + tmp[hi] * frac;
    free(tmp);
    return res;
}

static double mean_arr(const double *arr, size_t n) {
    if (!n) return 0.0;
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += arr[i];
    return s / (double)n;
}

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

struct fmt_entry {
    uint32_t fourcc;
    uint64_t mods[MAX_MODS];
    size_t n_mods;
};

struct app_state {
    struct wl_display *display;
    struct wl_registry *registry;
    struct wl_output *output;
    struct ext_output_image_capture_source_manager_v1 *src_mgr;
    struct ext_image_copy_capture_manager_v1 *cap_mgr;
    struct zwp_linux_dmabuf_v1 *dmabuf;

    uint32_t width, height;
    bool has_dmabuf_dev;
    dev_t dmabuf_dev;
    struct fmt_entry fmts[MAX_FMTS];
    size_t n_fmts;
    bool session_done;
    bool session_stopped;

    // per-frame state
    bool frame_done;
    bool frame_failed;
    uint32_t fail_reason;
    uint32_t dmg_rects;
    int64_t dmg_area;
    uint32_t dmg_x0, dmg_y0, dmg_x1, dmg_y1;
    uint64_t pres_ns;
};

static void registry_global(void *data, struct wl_registry *reg, uint32_t name,
                            const char *iface, uint32_t ver) {
    struct app_state *s = data;
    if (strcmp(iface, wl_output_interface.name) == 0 && !s->output) {
        s->output = wl_registry_bind(reg, name, &wl_output_interface, ver < 4 ? ver : 4);
    } else if (strcmp(iface, ext_output_image_capture_source_manager_v1_interface.name) == 0) {
        s->src_mgr = wl_registry_bind(reg, name, &ext_output_image_capture_source_manager_v1_interface, 1);
    } else if (strcmp(iface, ext_image_copy_capture_manager_v1_interface.name) == 0) {
        s->cap_mgr = wl_registry_bind(reg, name, &ext_image_copy_capture_manager_v1_interface, 1);
    } else if (strcmp(iface, zwp_linux_dmabuf_v1_interface.name) == 0) {
        uint32_t v = ver < 4 ? ver : 4;
        s->dmabuf = wl_registry_bind(reg, name, &zwp_linux_dmabuf_v1_interface, v);
    }
}
static void registry_remove(void *d, struct wl_registry *r, uint32_t n) { (void)d; (void)r; (void)n; }
static const struct wl_registry_listener reg_listener = { registry_global, registry_remove };

static void sess_buffer_size(void *d, struct ext_image_copy_capture_session_v1 *s, uint32_t w, uint32_t h) {
    (void)s;
    struct app_state *a = d;
    a->width = w; a->height = h;
}
static void sess_shm_format(void *d, struct ext_image_copy_capture_session_v1 *s, uint32_t f) {
    (void)d; (void)s; (void)f;
}
static void sess_dmabuf_device(void *d, struct ext_image_copy_capture_session_v1 *s, struct wl_array *dev) {
    (void)s;
    struct app_state *a = d;
    if (dev->size == sizeof(dev_t)) {
        memcpy(&a->dmabuf_dev, dev->data, sizeof(dev_t));
        a->has_dmabuf_dev = true;
    }
}
static void sess_dmabuf_format(void *d, struct ext_image_copy_capture_session_v1 *s, uint32_t fmt, struct wl_array *mods) {
    (void)s;
    struct app_state *a = d;
    if (a->n_fmts >= MAX_FMTS) return;
    struct fmt_entry *e = &a->fmts[a->n_fmts++];
    e->fourcc = fmt;
    e->n_mods = 0;
    uint64_t *mp = mods->data;
    size_t cnt = mods->size / sizeof(uint64_t);
    for (size_t i = 0; i < cnt && e->n_mods < MAX_MODS; i++) e->mods[e->n_mods++] = mp[i];
}
static void sess_done(void *d, struct ext_image_copy_capture_session_v1 *s) {
    (void)s;
    ((struct app_state *)d)->session_done = true;
}
static void sess_stopped(void *d, struct ext_image_copy_capture_session_v1 *s) {
    (void)s;
    ((struct app_state *)d)->session_stopped = true;
}
static const struct ext_image_copy_capture_session_v1_listener sess_listener = {
    sess_buffer_size, sess_shm_format, sess_dmabuf_device, sess_dmabuf_format, sess_done, sess_stopped
};

static void frame_transform(void *d, struct ext_image_copy_capture_frame_v1 *f, uint32_t t) { (void)d; (void)f; (void)t; }
static void frame_damage(void *d, struct ext_image_copy_capture_frame_v1 *f, int32_t x, int32_t y, int32_t w, int32_t h) {
    (void)f;
    struct app_state *a = d;
    if (w <= 0 || h <= 0) return;
    if (a->dmg_rects == 0) {
        a->dmg_x0 = (uint32_t)x; a->dmg_y0 = (uint32_t)y;
        a->dmg_x1 = (uint32_t)(x + w); a->dmg_y1 = (uint32_t)(y + h);
    } else {
        if ((uint32_t)x < a->dmg_x0) a->dmg_x0 = (uint32_t)x;
        if ((uint32_t)y < a->dmg_y0) a->dmg_y0 = (uint32_t)y;
        if ((uint32_t)(x + w) > a->dmg_x1) a->dmg_x1 = (uint32_t)(x + w);
        if ((uint32_t)(y + h) > a->dmg_y1) a->dmg_y1 = (uint32_t)(y + h);
    }
    a->dmg_rects++;
    a->dmg_area += (int64_t)w * (int64_t)h;
}
static void frame_pres_time(void *d, struct ext_image_copy_capture_frame_v1 *f, uint32_t hi, uint32_t lo, uint32_t ns) {
    (void)f;
    uint64_t sec = ((uint64_t)hi << 32) | (uint64_t)lo;
    ((struct app_state *)d)->pres_ns = sec * 1000000000ULL + (uint64_t)ns;
}
static void frame_ready(void *d, struct ext_image_copy_capture_frame_v1 *f) {
    (void)f;
    ((struct app_state *)d)->frame_done = true;
}
static void frame_failed(void *d, struct ext_image_copy_capture_frame_v1 *f, uint32_t reason) {
    (void)f;
    struct app_state *a = d;
    a->frame_failed = true;
    a->fail_reason = reason;
    a->frame_done = true;
}
static const struct ext_image_copy_capture_frame_v1_listener frame_listener = {
    frame_transform, frame_damage, frame_pres_time, frame_ready, frame_failed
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

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if ((bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & req) == req) return i;
    }
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if (bits & (1u << i)) return i;
    }
    return UINT32_MAX;
}

static bool create_vk_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                          VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
                          VkBuffer *out_buf, VkDeviceMemory *out_mem) {
    VkBufferCreateInfo bi = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = sz, .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    if (vkCreateBuffer(dev, &bi, NULL, out_buf) != VK_SUCCESS) return false;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, *out_buf, &mr);
    uint32_t mt = find_mem_type(mp, mr.memoryTypeBits, props);
    if (mt == UINT32_MAX) return false;
    VkMemoryAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = mt };
    if (vkAllocateMemory(dev, &ai, NULL, out_mem) != VK_SUCCESS) return false;
    return vkBindBufferMemory(dev, *out_buf, *out_mem, 0) == VK_SUCCESS;
}

static void fourcc_str(uint32_t f, char out[5]) {
    out[0] = (char)(f & 0xFF);
    out[1] = (char)((f >> 8) & 0xFF);
    out[2] = (char)((f >> 16) & 0xFF);
    out[3] = (char)((f >> 24) & 0xFF);
    out[4] = '\0';
}

static uint8_t *load_file(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc((size_t)sz);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(buf); return NULL; }
    fclose(f);
    *out_sz = (size_t)sz;
    return buf;
}

static int open_drm_node(dev_t target_dev, bool has_dev, char out_path[128]) {
    if (has_dev) {
        drmDevice *dev = NULL;
        if (drmGetDeviceFromDevId(target_dev, 0, &dev) == 0 && dev) {
            if (dev->available_nodes & (1 << DRM_NODE_RENDER)) {
                snprintf(out_path, 128, "%s", dev->nodes[DRM_NODE_RENDER]);
                int fd = open(out_path, O_RDWR | O_CLOEXEC);
                drmFreeDevice(&dev);
                if (fd >= 0) return fd;
            } else {
                drmFreeDevice(&dev);
            }
        }
    }
    snprintf(out_path, 128, "/dev/dri/renderD128");
    return open(out_path, O_RDWR | O_CLOEXEC);
}

int main(int argc, char **argv) {
    size_t target_frames = 120;
    uint32_t threshold = 2;
    uint64_t pace_us = 0; // 0 = compositor-paced max rate
    uint64_t max_duration_ms = 0;
    int wait_timeout_ms = 2000;
    bool fresh_session = false;
    const char *spv_path = "<scratch>/helix-desktop/crop_diff_patch.spv";
    const char *label = "live";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) target_frames = (size_t)atol(argv[++i]);
        else if (strcmp(argv[i], "--threshold") == 0 && i + 1 < argc) threshold = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--pace-us") == 0 && i + 1 < argc) pace_us = (uint64_t)atoll(argv[++i]);
        else if (strcmp(argv[i], "--duration-ms") == 0 && i + 1 < argc) max_duration_ms = (uint64_t)atoll(argv[++i]);
        else if (strcmp(argv[i], "--wait-timeout-ms") == 0 && i + 1 < argc) wait_timeout_ms = atoi(argv[++i]);
        else if (strcmp(argv[i], "--fresh") == 0) fresh_session = true;
        else if (strcmp(argv[i], "--label") == 0 && i + 1 < argc) label = argv[++i];
    }
    if (target_frames > MAX_SAMPLES) target_frames = MAX_SAMPLES;

    struct app_state st = {0};
    st.display = wl_display_connect(NULL);
    if (!st.display) {
        fprintf(stderr, "ERROR: wl_display_connect failed (set WAYLAND_DISPLAY/XDG_RUNTIME_DIR)\n");
        return 1;
    }
    st.registry = wl_display_get_registry(st.display);
    wl_registry_add_listener(st.registry, &reg_listener, &st);
    wl_display_roundtrip(st.display);
    if (!st.output || !st.src_mgr || !st.cap_mgr || !st.dmabuf) {
        fprintf(stderr, "ERROR: missing globals out=%p src=%p cap=%p dmabuf=%p\n",
                (void*)st.output, (void*)st.src_mgr, (void*)st.cap_mgr, (void*)st.dmabuf);
        return 1;
    }

    struct ext_image_capture_source_v1 *source =
        ext_output_image_capture_source_manager_v1_create_source(st.src_mgr, st.output);
    struct ext_image_copy_capture_session_v1 *session =
        ext_image_copy_capture_manager_v1_create_session(
            st.cap_mgr, source, EXT_IMAGE_COPY_CAPTURE_MANAGER_V1_OPTIONS_PAINT_CURSORS);
    ext_image_copy_capture_session_v1_add_listener(session, &sess_listener, &st);
    while (!st.session_done && wl_display_dispatch(st.display) >= 0) {}

    printf("=== [%s] niri ext_image_copy_capture_v1 session ===\n", label);
    printf("buffer_size: %ux%u, has_dmabuf_dev: %d, formats: %zu\n",
           st.width, st.height, st.has_dmabuf_dev, st.n_fmts);
    uint32_t chosen_fmt = 0;
    bool linear_ok = false;
    for (size_t i = 0; i < st.n_fmts; i++) {
        char f[5]; fourcc_str(st.fmts[i].fourcc, f);
        bool has_lin = false;
        for (size_t j = 0; j < st.fmts[i].n_mods; j++) {
            if (st.fmts[i].mods[j] == DRM_FORMAT_MOD_LINEAR) has_lin = true;
        }
        printf("  fmt %s (0x%08x): %zu mods, linear=%s\n",
               f, st.fmts[i].fourcc, st.fmts[i].n_mods, has_lin ? "YES" : "NO");
        if (has_lin && (st.fmts[i].fourcc == DRM_FORMAT_XRGB8888 || st.fmts[i].fourcc == DRM_FORMAT_ARGB8888)) {
            if (chosen_fmt != DRM_FORMAT_XRGB8888) { chosen_fmt = st.fmts[i].fourcc; linear_ok = true; }
        }
    }
    if (!chosen_fmt) {
        fprintf(stderr, "ERROR: no linear XRGB8888/ARGB8888 dmabuf format advertised!\n");
        return 1;
    }
    char cf[5]; fourcc_str(chosen_fmt, cf);
    printf("chosen: %s linear=%d\n", cf, linear_ok);

    char drm_path[128];
    int drm_fd = open_drm_node(st.dmabuf_dev, st.has_dmabuf_dev, drm_path);
    if (drm_fd < 0) { fprintf(stderr, "ERROR: open %s failed: %s\n", drm_path, strerror(errno)); return 1; }
    printf("drm node: %s\n", drm_path);
    struct gbm_device *gbm = gbm_create_device(drm_fd);
    if (!gbm) { fprintf(stderr, "ERROR: gbm_create_device failed\n"); return 1; }

    // Vulkan setup with VK_EXT_external_memory_dma_buf
    VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "bench_dmabuf", .apiVersion = VK_API_VERSION_1_2 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai };
    VkInstance inst;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) { fprintf(stderr, "vkCreateInstance failed\n"); return 1; }

    uint32_t npd = 0; vkEnumeratePhysicalDevices(inst, &npd, NULL);
    VkPhysicalDevice *pds = malloc(npd * sizeof(VkPhysicalDevice));
    vkEnumeratePhysicalDevices(inst, &npd, pds);
    VkPhysicalDevice pd = pds[0];
    free(pds);
    VkPhysicalDeviceProperties pdp; vkGetPhysicalDeviceProperties(pd, &pdp);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    printf("vulkan device: %s (timestampPeriod=%.3f ns)\n", pdp.deviceName, pdp.limits.timestampPeriod);

    uint32_t nqf = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, NULL);
    VkQueueFamilyProperties *qfs = malloc(nqf * sizeof(VkQueueFamilyProperties));
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfs);
    uint32_t qfi = 0;
    for (uint32_t i = 0; i < nqf; i++) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }
    }
    free(qfs);

    const char *dev_exts[] = {
        VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
    };
    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qfi, .queueCount = 1, .pQueuePriorities = &qprio };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci, .enabledExtensionCount = 3, .ppEnabledExtensionNames = dev_exts };
    VkDevice dev;
    if (vkCreateDevice(pd, &dci, NULL, &dev) != VK_SUCCESS) {
        fprintf(stderr, "ERROR: vkCreateDevice with VK_EXT_external_memory_dma_buf failed\n");
        return 1;
    }
    VkQueue queue; vkGetDeviceQueue(dev, qfi, 0, &queue);
    PFN_vkGetMemoryFdPropertiesKHR pfn_get_fd_props =
        (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(dev, "vkGetMemoryFdPropertiesKHR");
    if (!pfn_get_fd_props) { fprintf(stderr, "ERROR: missing vkGetMemoryFdPropertiesKHR\n"); return 1; }

    // Allocate 2 linear GBM DMA-BUFs -> wrap as wl_buffer -> import into Vulkan directly
    struct dmabuf_slot slots[2] = {0};
    for (int i = 0; i < 2; i++) {
        uint64_t mod = DRM_FORMAT_MOD_LINEAR;
        slots[i].bo = gbm_bo_create_with_modifiers2(gbm, st.width, st.height, chosen_fmt, &mod, 1, GBM_BO_USE_LINEAR | GBM_BO_USE_RENDERING);
        if (!slots[i].bo) {
            slots[i].bo = gbm_bo_create(gbm, st.width, st.height, chosen_fmt, GBM_BO_USE_LINEAR | GBM_BO_USE_RENDERING);
        }
        if (!slots[i].bo) { fprintf(stderr, "ERROR: gbm_bo_create failed\n"); return 1; }
        slots[i].dmabuf_fd = gbm_bo_get_fd(slots[i].bo);
        slots[i].stride = gbm_bo_get_stride(slots[i].bo);
        slots[i].modifier = gbm_bo_get_modifier(slots[i].bo);
        slots[i].size = (VkDeviceSize)slots[i].stride * st.height;
        printf("slot[%d]: fd=%d stride=%u (px=%u) mod=0x%" PRIx64 " bytes=%" PRIu64 "\n",
               i, slots[i].dmabuf_fd, slots[i].stride, slots[i].stride / 4, slots[i].modifier, (uint64_t)slots[i].size);

        struct zwp_linux_buffer_params_v1 *params = zwp_linux_dmabuf_v1_create_params(st.dmabuf);
        zwp_linux_buffer_params_v1_add(params, slots[i].dmabuf_fd, 0, 0, slots[i].stride,
                                       (uint32_t)(slots[i].modifier >> 32), (uint32_t)(slots[i].modifier & 0xFFFFFFFFu));
        slots[i].wl_buf = zwp_linux_buffer_params_v1_create_immed(params, (int32_t)st.width, (int32_t)st.height, chosen_fmt, 0);
        zwp_linux_buffer_params_v1_destroy(params);
        if (!slots[i].wl_buf) { fprintf(stderr, "ERROR: wl_buffer create_immed failed\n"); return 1; }

        // Direct zero-copy import into Vulkan via VK_EXT_external_memory_dma_buf
        int vk_fd = dup(slots[i].dmabuf_fd);
        VkMemoryFdPropertiesKHR fd_props = { .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR };
        VkResult fr = pfn_get_fd_props(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, vk_fd, &fd_props);
        if (fr != VK_SUCCESS) { fprintf(stderr, "ERROR: vkGetMemoryFdPropertiesKHR failed: %d\n", fr); return 1; }

        VkExternalMemoryBufferCreateInfo embi = {
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        VkBufferCreateInfo bci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = &embi,
            .size = slots[i].size,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        if (vkCreateBuffer(dev, &bci, NULL, &slots[i].vk_buf) != VK_SUCCESS) {
            fprintf(stderr, "ERROR: vkCreateBuffer(dmabuf) failed\n"); return 1;
        }
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, slots[i].vk_buf, &mr);
        uint32_t combined = mr.memoryTypeBits & fd_props.memoryTypeBits;
        uint32_t mt = find_mem_type(&mp, combined, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) { fprintf(stderr, "ERROR: no compatible memoryType for dma-buf (buf=0x%x fd=0x%x)\n", mr.memoryTypeBits, fd_props.memoryTypeBits); return 1; }

        VkMemoryDedicatedAllocateInfo dai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            .buffer = slots[i].vk_buf,
        };
        VkImportMemoryFdInfoKHR imp = {
            .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
            .pNext = &dai,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            .fd = vk_fd,
        };
        VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &imp,
            .allocationSize = mr.size > slots[i].size ? mr.size : slots[i].size,
            .memoryTypeIndex = mt,
        };
        if (vkAllocateMemory(dev, &mai, NULL, &slots[i].vk_mem) != VK_SUCCESS) {
            fprintf(stderr, "ERROR: vkAllocateMemory(import dmabuf) failed\n"); return 1;
        }
        if (vkBindBufferMemory(dev, slots[i].vk_buf, slots[i].vk_mem, 0) != VK_SUCCESS) {
            fprintf(stderr, "ERROR: vkBindBufferMemory(dmabuf) failed\n"); return 1;
        }
        printf("  -> imported directly into Vulkan (memType=%u, flags=0x%x, zero-copy=YES)\n",
               mt, mp.memoryTypes[mt].propertyFlags);
    }

    // Output buffers + tiny cached stats buffer
    VkBuffer glob_buf, fov_buf, diff_buf, stats_buf;
    VkDeviceMemory glob_mem, fov_mem, diff_mem, stats_mem;
    create_vk_buf(dev, &mp, GLOB_SZ * GLOB_SZ * 3 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &glob_buf, &glob_mem);
    create_vk_buf(dev, &mp, FOV_SZ * FOV_SZ * 3 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &fov_buf, &fov_mem);
    create_vk_buf(dev, &mp, GLOB_SZ * GLOB_SZ * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &diff_buf, &diff_mem);
    create_vk_buf(dev, &mp, sizeof(struct stats_gpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, &stats_buf, &stats_mem);
    struct stats_gpu *stats_map = NULL;
    vkMapMemory(dev, stats_mem, 0, sizeof(struct stats_gpu), 0, (void **)&stats_map);

    // Load SPIR-V and build compute pipeline
    size_t spv_sz = 0;
    uint8_t *spv = load_file(spv_path, &spv_sz);
    if (!spv) { fprintf(stderr, "ERROR: failed to load %s\n", spv_path); return 1; }
    VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_sz, .pCode = (const uint32_t *)spv };
    VkShaderModule sm; vkCreateShaderModule(dev, &smci, NULL, &sm);
    free(spv);

    VkDescriptorSetLayoutBinding binds[6];
    for (uint32_t i = 0; i < 6; i++) {
        binds[i] = (VkDescriptorSetLayoutBinding){ .binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT };
    }
    VkDescriptorSetLayoutCreateInfo dslci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 6, .pBindings = binds };
    VkDescriptorSetLayout dsl; vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl);

    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 32 };
    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    VkPipelineLayout pl; vkCreatePipelineLayout(dev, &plci, NULL, &pl);

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" },
        .layout = pl,
    };
    VkPipeline pipe; vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe);

    VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 12 };
    VkDescriptorPoolCreateInfo dpci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 2, .poolSizeCount = 1, .pPoolSizes = &dps };
    VkDescriptorPool dp; vkCreateDescriptorPool(dev, &dpci, NULL, &dp);

    VkDescriptorSetLayout dsls[2] = { dsl, dsl };
    VkDescriptorSetAllocateInfo dsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 2, .pSetLayouts = dsls };
    VkDescriptorSet dsets[2]; vkAllocateDescriptorSets(dev, &dsai, dsets);
    for (int i = 0; i < 2; i++) {
        VkDescriptorBufferInfo bis[6] = {
            { slots[i].vk_buf, 0, slots[i].size },
            { slots[1 - i].vk_buf, 0, slots[1 - i].size },
            { glob_buf, 0, GLOB_SZ * GLOB_SZ * 3 * sizeof(float) },
            { fov_buf, 0, FOV_SZ * FOV_SZ * 3 * sizeof(float) },
            { diff_buf, 0, GLOB_SZ * GLOB_SZ * sizeof(float) },
            { stats_buf, 0, sizeof(struct stats_gpu) },
        };
        VkWriteDescriptorSet ws[6];
        for (uint32_t b = 0; b < 6; b++) {
            ws[b] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[i], .dstBinding = b, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bis[b] };
        }
        vkUpdateDescriptorSets(dev, 6, ws, 0, NULL);
    }

    VkCommandPoolCreateInfo cmdpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = qfi };
    VkCommandPool cmdp; vkCreateCommandPool(dev, &cmdpci, NULL, &cmdp);
    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cmdp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cb; vkAllocateCommandBuffers(dev, &cbai, &cb);
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence; vkCreateFence(dev, &fci, NULL, &fence);
    VkQueryPoolCreateInfo qpci = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 };
    VkQueryPool qp; vkCreateQueryPool(dev, &qpci, NULL, &qp);

    double *cap_ms = calloc(target_frames, sizeof(double));
    double *gpu_ts_ms = calloc(target_frames, sizeof(double));
    double *gpu_wall_ms = calloc(target_frames, sizeof(double));
    double *e2e_ms = calloc(target_frames, sizeof(double));
    uint32_t *p64_arr = calloc(target_frames, sizeof(uint32_t));
    uint32_t *p208_arr = calloc(target_frames, sizeof(uint32_t));
    uint32_t *p64_strict = calloc(target_frames, sizeof(uint32_t)); // >= 4 px changed per tile
    uint32_t *p208_strict = calloc(target_frames, sizeof(uint32_t));
    uint32_t *px_glob_arr = calloc(target_frames, sizeof(uint32_t));

    size_t n_ok = 0, n_fail = 0, n_active = 0, n_dmg = 0;
    uint32_t max_p64 = 0, max_p208 = 0, max_px = 0;
    uint64_t t_start_all = now_ns();
    int cur_slot = 0;
    bool have_prev = false;

    for (size_t it = 0; it < target_frames; it++) {
        if (max_duration_ms > 0 && (now_ns() - t_start_all) / 1000000ULL >= max_duration_ms) break;
        if (st.session_stopped) break;

        uint64_t t0 = now_ns();
        if (fresh_session && it > 0) {
            ext_image_copy_capture_session_v1_destroy(session);
            st.session_done = false; st.n_fmts = 0;
            session = ext_image_copy_capture_manager_v1_create_session(
                st.cap_mgr, source, EXT_IMAGE_COPY_CAPTURE_MANAGER_V1_OPTIONS_PAINT_CURSORS);
            ext_image_copy_capture_session_v1_add_listener(session, &sess_listener, &st);
            while (!st.session_done && wl_display_dispatch(st.display) >= 0) {}
        }
        st.frame_done = false; st.frame_failed = false; st.dmg_rects = 0; st.dmg_area = 0;
        struct ext_image_copy_capture_frame_v1 *frame = ext_image_copy_capture_session_v1_create_frame(session);
        ext_image_copy_capture_frame_v1_add_listener(frame, &frame_listener, &st);
        ext_image_copy_capture_frame_v1_attach_buffer(frame, slots[cur_slot].wl_buf);
        if (have_prev && !fresh_session) {
            ext_image_copy_capture_frame_v1_damage_buffer(frame, 0, 0, (int32_t)st.width, (int32_t)st.height);
        }
        ext_image_copy_capture_frame_v1_capture(frame);
        wl_display_flush(st.display);
        bool timed_out = false;
        while (!st.frame_done) {
            while (wl_display_prepare_read(st.display) != 0) {
                wl_display_dispatch_pending(st.display);
            }
            if (st.frame_done) { wl_display_cancel_read(st.display); break; }
            wl_display_flush(st.display);
            struct pollfd pfd = { .fd = wl_display_get_fd(st.display), .events = POLLIN };
            int pr = poll(&pfd, 1, wait_timeout_ms);
            if (pr > 0) {
                wl_display_read_events(st.display);
                wl_display_dispatch_pending(st.display);
            } else {
                wl_display_cancel_read(st.display);
                timed_out = true;
                break;
            }
        }
        uint64_t t1 = now_ns();
        ext_image_copy_capture_frame_v1_destroy(frame);
        if (timed_out) { printf("  [frame %zu] no compositor damage within %d ms (idle screen)\n", it, wait_timeout_ms); break; }
        if (st.frame_failed) { n_fail++; continue; }

        // Dispatch crop_diff_patch.comp directly on imported DMA-BUFs
        uint32_t pc[8] = {
            st.width, st.height, slots[cur_slot].stride / 4,
            GLOB_SZ, FOV_SZ,
            st.width > FOV_SZ ? (st.width - FOV_SZ) / 2 : 0,
            st.height > FOV_SZ ? (st.height - FOV_SZ) / 2 : 0,
            threshold
        };
        uint64_t tg0 = now_ns();
        vkResetCommandBuffer(cb, 0);
        VkCommandBufferBeginInfo cbbi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        vkBeginCommandBuffer(cb, &cbbi);
        vkCmdResetQueryPool(cb, qp, 0, 2);
        vkCmdFillBuffer(cb, stats_buf, 0, sizeof(struct stats_gpu), 0);
        VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        // External acquire barrier for DMA-BUF coherence
        VkBufferMemoryBarrier bb_acq = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = 0, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL, .dstQueueFamilyIndex = qfi,
            .buffer = slots[cur_slot].vk_buf, .offset = 0, .size = VK_WHOLE_SIZE,
        };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 1, &bb_acq, 0, NULL);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dsets[cur_slot], 0, NULL);
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
        vkCmdDispatch(cb, (GLOB_SZ + 15) / 16, (GLOB_SZ + 15) / 16, 1);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        VkMemoryBarrier mb_out = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb_out, 0, NULL, 0, NULL);
        vkEndCommandBuffer(cb);

        vkResetFences(dev, 1, &fence);
        VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
        vkQueueSubmit(queue, 1, &si, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        uint64_t tg1 = now_ns();

        uint64_t ts[2] = {0, 0};
        vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);

        if (have_prev) {
            cap_ms[n_ok] = (double)(t1 - t0) / 1e6;
            gpu_ts_ms[n_ok] = (double)(ts[1] - ts[0]) * pdp.limits.timestampPeriod / 1e6;
            gpu_wall_ms[n_ok] = (double)(tg1 - tg0) / 1e6;
            e2e_ms[n_ok] = cap_ms[n_ok] + gpu_wall_ms[n_ok];
            uint32_t p64 = stats_map->patch64_changed;
            uint32_t p208 = stats_map->patch144_changed + stats_map->patch64_fov_changed;
            uint32_t s64 = 0, s208 = 0;
            for (int k = 0; k < 64; k++) if (stats_map->tile_px_hits_64[k] >= 4) s64++;
            for (int k = 0; k < 144; k++) if (stats_map->tile_px_hits_144[k] >= 4) s208++;
            for (int k = 0; k < 64; k++) if (stats_map->tile_px_hits_fov[k] >= 4) s208++;
            p64_arr[n_ok] = p64;
            p208_arr[n_ok] = p208;
            p64_strict[n_ok] = s64;
            p208_strict[n_ok] = s208;
            px_glob_arr[n_ok] = stats_map->changed_px_global;
            if (stats_map->changed_px_global > 0) n_active++;
            if (st.dmg_rects > 0) n_dmg++;
            if (p64 > max_p64) max_p64 = p64;
            if (p208 > max_p208) max_p208 = p208;
            if (stats_map->changed_px_global > max_px) max_px = stats_map->changed_px_global;
            n_ok++;
        }
        have_prev = true;
        cur_slot = 1 - cur_slot;
        if (pace_us > 0) usleep((useconds_t)pace_us);
    }

    double total_wall_s = (double)(now_ns() - t_start_all) / 1e9;
    printf("captured=%zu failed=%zu wall=%.2fs (%.1f Hz avg) threshold=%u\n",
           n_ok, n_fail, total_wall_s, n_ok / (total_wall_s > 0 ? total_wall_s : 1.0), threshold);
    printf("  cap_wait_ms : mean=%.3f p50=%.3f p95=%.3f p99=%.3f\n",
           mean_arr(cap_ms, n_ok), pct(cap_ms, n_ok, 0.50), pct(cap_ms, n_ok, 0.95), pct(cap_ms, n_ok, 0.99));
    printf("  gpu_ts_ms   : mean=%.4f p50=%.4f p95=%.4f p99=%.4f\n",
           mean_arr(gpu_ts_ms, n_ok), pct(gpu_ts_ms, n_ok, 0.50), pct(gpu_ts_ms, n_ok, 0.95), pct(gpu_ts_ms, n_ok, 0.99));
    printf("  gpu_wall_ms : mean=%.4f p50=%.4f p95=%.4f p99=%.4f\n",
           mean_arr(gpu_wall_ms, n_ok), pct(gpu_wall_ms, n_ok, 0.50), pct(gpu_wall_ms, n_ok, 0.95), pct(gpu_wall_ms, n_ok, 0.99));
    printf("  e2e_ms      : mean=%.3f p50=%.3f p95=%.3f p99=%.3f\n",
           mean_arr(e2e_ms, n_ok), pct(e2e_ms, n_ok, 0.50), pct(e2e_ms, n_ok, 0.95), pct(e2e_ms, n_ok, 0.99));

    // Patch statistics: all frames vs active (non-zero changed_px_global) frames
    double *p64_act = calloc(n_active + 1, sizeof(double));
    double *p208_act = calloc(n_active + 1, sizeof(double));
    double *p64_s_act = calloc(n_active + 1, sizeof(double));
    double *p208_s_act = calloc(n_active + 1, sizeof(double));
    double *px_act = calloc(n_active + 1, sizeof(double));
    double sum_p64 = 0, sum_p208 = 0, sum_s64 = 0, sum_s208 = 0;
    size_t ai_idx = 0;
    for (size_t i = 0; i < n_ok; i++) {
        sum_p64 += p64_arr[i]; sum_p208 += p208_arr[i];
        sum_s64 += p64_strict[i]; sum_s208 += p208_strict[i];
        if (px_glob_arr[i] > 0) {
            p64_act[ai_idx] = p64_arr[i];
            p208_act[ai_idx] = p208_arr[i];
            p64_s_act[ai_idx] = p64_strict[i];
            p208_s_act[ai_idx] = p208_strict[i];
            px_act[ai_idx] = px_glob_arr[i];
            ai_idx++;
        }
    }
    printf("  damage_frames=%zu/%zu active_frames=%zu/%zu\n", n_dmg, n_ok, n_active, n_ok);
    printf("  all frames  : p64 mean=%.2f/64 max=%u | p208 mean=%.2f/208 max=%u | px_glob max=%u (%.2f%%)\n",
           n_ok ? sum_p64 / n_ok : 0, max_p64,
           n_ok ? sum_p208 / n_ok : 0, max_p208,
           max_px, 100.0 * max_px / (GLOB_SZ * GLOB_SZ));
    printf("  all (>=4px) : p64 mean=%.2f/64 | p208 mean=%.2f/208\n",
           n_ok ? sum_s64 / n_ok : 0, n_ok ? sum_s208 / n_ok : 0);
    if (ai_idx > 0) {
        printf("  active only : p64 p50=%.1f p95=%.1f | p208 p50=%.1f p95=%.1f | px_glob p50=%.0f p95=%.0f\n",
               pct(p64_act, ai_idx, 0.50), pct(p64_act, ai_idx, 0.95),
               pct(p208_act, ai_idx, 0.50), pct(p208_act, ai_idx, 0.95),
               pct(px_act, ai_idx, 0.50), pct(px_act, ai_idx, 0.95));
        printf("  active(>=4p): p64 p50=%.1f p95=%.1f | p208 p50=%.1f p95=%.1f\n",
               pct(p64_s_act, ai_idx, 0.50), pct(p64_s_act, ai_idx, 0.95),
               pct(p208_s_act, ai_idx, 0.50), pct(p208_s_act, ai_idx, 0.95));
    }

    // Cleanup
    vkDestroyQueryPool(dev, qp, NULL);
    vkDestroyFence(dev, fence, NULL);
    vkDestroyCommandPool(dev, cmdp, NULL);
    vkDestroyDescriptorPool(dev, dp, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyShaderModule(dev, sm, NULL);
    vkUnmapMemory(dev, stats_mem);
    vkDestroyBuffer(dev, glob_buf, NULL); vkFreeMemory(dev, glob_mem, NULL);
    vkDestroyBuffer(dev, fov_buf, NULL); vkFreeMemory(dev, fov_mem, NULL);
    vkDestroyBuffer(dev, diff_buf, NULL); vkFreeMemory(dev, diff_mem, NULL);
    vkDestroyBuffer(dev, stats_buf, NULL); vkFreeMemory(dev, stats_mem, NULL);
    for (int i = 0; i < 2; i++) {
        vkDestroyBuffer(dev, slots[i].vk_buf, NULL);
        vkFreeMemory(dev, slots[i].vk_mem, NULL);
        wl_buffer_destroy(slots[i].wl_buf);
        close(slots[i].dmabuf_fd);
        gbm_bo_destroy(slots[i].bo);
    }
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    gbm_device_destroy(gbm);
    close(drm_fd);
    ext_image_copy_capture_session_v1_destroy(session);
    ext_image_capture_source_v1_destroy(source);
    wl_display_disconnect(st.display);
    free(cap_ms); free(gpu_ts_ms); free(gpu_wall_ms); free(e2e_ms);
    free(p64_arr); free(p208_arr); free(p64_strict); free(p208_strict); free(px_glob_arr);
    free(p64_act); free(p208_act); free(p64_s_act); free(p208_s_act); free(px_act);
    return 0;
}
