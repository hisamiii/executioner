#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/uinput.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static void print_stats(const char *label, double *vals, int n) {
    qsort(vals, n, sizeof(double), cmp_double);
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += vals[i];
    double p50 = vals[n / 2];
    double p95 = vals[(int)((n - 1) * 0.95)];
    double p99 = vals[(int)((n - 1) * 0.99)];
    printf("%-38s n=%4d  mean=%7.4f ms  p50=%7.4f ms  p95=%7.4f ms  p99=%7.4f ms  max=%7.4f ms\n",
           label, n, sum / n, p50, p95, p99, vals[n - 1]);
}

static void bench_uinput(void) {
    int fd = open("/dev/uinput", O_WRONLY | O_NONBLOCK);
    if (fd < 0) {
        printf("[uinput] open failed: %s\n", strerror(errno));
        return;
    }
    ioctl(fd, UI_SET_EVBIT, EV_REL);
    ioctl(fd, UI_SET_RELBIT, REL_X);
    ioctl(fd, UI_SET_RELBIT, REL_Y);
    ioctl(fd, UI_SET_EVBIT, EV_SYN);

    struct uinput_setup usetup;
    memset(&usetup, 0, sizeof(usetup));
    usetup.id.bustype = BUS_VIRTUAL;
    usetup.id.vendor = 0x1234;
    usetup.id.product = 0x5678;
    snprintf(usetup.name, UINPUT_MAX_NAME_SIZE, "helix-bench-noop");

    if (ioctl(fd, UI_DEV_SETUP, &usetup) < 0 || ioctl(fd, UI_DEV_CREATE) < 0) {
        printf("[uinput] device create failed: %s\n", strerror(errno));
        close(fd);
        return;
    }
    usleep(50000); // let compositor settle

    // Send strictly zero-delta REL_X=0, REL_Y=0 + SYN_REPORT (zero cursor movement, no clicks)
    const int WARM = 200, N = 2000;
    struct input_event evs[3];
    memset(evs, 0, sizeof(evs));
    evs[0].type = EV_REL; evs[0].code = REL_X; evs[0].value = 0;
    evs[1].type = EV_REL; evs[1].code = REL_Y; evs[1].value = 0;
    evs[2].type = EV_SYN; evs[2].code = SYN_REPORT; evs[2].value = 0;

    for (int i = 0; i < WARM; i++) {
        ssize_t w = write(fd, evs, sizeof(evs));
        (void)w;
    }
    double *lat = malloc(sizeof(double) * N);
    int errs = 0;
    for (int i = 0; i < N; i++) {
        double t0 = now_ms();
        ssize_t w = write(fd, evs, sizeof(evs));
        double t1 = now_ms();
        if (w != (ssize_t)sizeof(evs)) errs++;
        lat[i] = t1 - t0;
    }
    print_stats("uinput write (REL=0,0+SYN batch)", lat, N);
    if (errs) printf("  [uinput] write errors: %d\n", errs);

    // Individual 3-syscall write pattern
    for (int i = 0; i < N; i++) {
        double t0 = now_ms();
        for (int j = 0; j < 3; j++) {
            ssize_t w = write(fd, &evs[j], sizeof(evs[j]));
            (void)w;
        }
        double t1 = now_ms();
        lat[i] = t1 - t0;
    }
    print_stats("uinput write (3x single syscall)", lat, N);

    free(lat);
    ioctl(fd, UI_DEV_DESTROY);
    close(fd);
}

static uint32_t find_mem(const VkPhysicalDeviceMemoryProperties *mp, uint32_t type_bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & req) == req) return i;
    }
    return UINT32_MAX;
}

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    VkDeviceSize size;
} GpuBuf;

static GpuBuf create_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props) {
    GpuBuf b = {0};
    b.size = size;
    VkBufferCreateInfo bi = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    if (vkCreateBuffer(dev, &bi, NULL, &b.buf) != VK_SUCCESS) { fprintf(stderr, "vkCreateBuffer failed\n"); exit(1); }
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, b.buf, &mr);
    uint32_t idx = find_mem(mp, mr.memoryTypeBits, props);
    if (idx == UINT32_MAX) { fprintf(stderr, "find_mem failed\n"); exit(1); }
    VkMemoryAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = idx };
    if (vkAllocateMemory(dev, &ai, NULL, &b.mem) != VK_SUCCESS) { fprintf(stderr, "vkAllocateMemory failed\n"); exit(1); }
    vkBindBufferMemory(dev, b.buf, b.mem, 0);
    return b;
}

static uint32_t *read_spv(const char *path, size_t *out_bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    size_t sz = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *data = malloc(sz);
    if (fread(data, 1, sz, f) != sz) { fprintf(stderr, "short read\n"); exit(1); }
    fclose(f);
    *out_bytes = sz;
    return data;
}

typedef struct {
    uint32_t src_w, src_h, glob_sz, fov_sz, fov_x0, fov_y0, threshold, mode;
} PushParams;

static void bench_vulkan_crop(const char *spv_path) {
    VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "helix-crop-bench", .apiVersion = VK_API_VERSION_1_2 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai };
    VkInstance inst;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) { printf("[vk] vkCreateInstance failed\n"); return; }

    uint32_t pd_count = 0;
    vkEnumeratePhysicalDevices(inst, &pd_count, NULL);
    if (pd_count == 0) { printf("[vk] no physical devices\n"); return; }
    VkPhysicalDevice pds[8];
    vkEnumeratePhysicalDevices(inst, &pd_count, pds);
    VkPhysicalDevice pd = pds[0];
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(pd, &props);
    printf("[vk] device: %s  api=%u.%u.%u  timestampPeriod=%.2f ns\n",
           props.deviceName, VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion), props.limits.timestampPeriod);

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, NULL);
    VkQueueFamilyProperties qfs[16];
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, qfs);
    uint32_t qf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; i++) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
    }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qf, .queueCount = 1, .pQueuePriorities = &prio };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci };
    VkDevice dev;
    if (vkCreateDevice(pd, &dci, NULL, &dev) != VK_SUCCESS) { printf("[vk] vkCreateDevice failed\n"); return; }
    VkQueue queue;
    vkGetDeviceQueue(dev, qf, 0, &queue);

    // 2560x1600 synthetic desktop frame (Flow Z13 native resolution!)
    const uint32_t W = 2560, H = 1600, G = 384, F = 224;
    VkDeviceSize frame_bytes = (VkDeviceSize)W * H * 4;
    VkDeviceSize glob_bytes  = (VkDeviceSize)G * G * 3 * sizeof(float);
    VkDeviceSize fov_bytes   = (VkDeviceSize)F * F * 3 * sizeof(float);
    VkDeviceSize diff_bytes  = (VkDeviceSize)G * G * sizeof(float);

    VkMemoryPropertyFlags dev_local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VkMemoryPropertyFlags host_vis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    GpuBuf b_curr = create_buf(dev, &mp, frame_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, dev_local);
    GpuBuf b_prev = create_buf(dev, &mp, frame_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, dev_local);
    GpuBuf b_glob = create_buf(dev, &mp, glob_bytes,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, dev_local | host_vis);
    GpuBuf b_fov  = create_buf(dev, &mp, fov_bytes,   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, dev_local | host_vis);
    GpuBuf b_diff = create_buf(dev, &mp, diff_bytes,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dev_local);
    GpuBuf b_stat = create_buf(dev, &mp, 16,          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, dev_local | host_vis);

    // Stage one synthetic frame upload via host-visible staging buffer
    GpuBuf b_stage = create_buf(dev, &mp, frame_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_vis);
    uint32_t *ptr = NULL;
    vkMapMemory(dev, b_stage.mem, 0, frame_bytes, 0, (void **)&ptr);
    for (uint32_t i = 0; i < W * H; i++) ptr[i] = (i * 2654435761u) & 0x00FFFFFFu;
    vkUnmapMemory(dev, b_stage.mem);

    VkDescriptorSetLayoutBinding bindings[6];
    for (int i = 0; i < 6; i++) {
        bindings[i] = (VkDescriptorSetLayoutBinding){ .binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT };
    }
    VkDescriptorSetLayoutCreateInfo dslci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 6, .pBindings = bindings };
    VkDescriptorSetLayout dsl;
    vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl);

    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(PushParams) };
    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    VkPipelineLayout pl;
    vkCreatePipelineLayout(dev, &plci, NULL, &pl);

    size_t spv_sz = 0;
    uint32_t *spv = read_spv(spv_path, &spv_sz);
    VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_sz, .pCode = spv };
    VkShaderModule sm;
    vkCreateShaderModule(dev, &smci, NULL, &sm);
    free(spv);

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" },
        .layout = pl
    };
    VkPipeline pipe;
    vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe);

    VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 6 };
    VkDescriptorPoolCreateInfo dpci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps };
    VkDescriptorPool dp;
    vkCreateDescriptorPool(dev, &dpci, NULL, &dp);
    VkDescriptorSetAllocateInfo dsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl };
    VkDescriptorSet ds;
    vkAllocateDescriptorSets(dev, &dsai, &ds);

    VkDescriptorBufferInfo dbis[6] = {
        { b_curr.buf, 0, frame_bytes }, { b_prev.buf, 0, frame_bytes },
        { b_glob.buf, 0, glob_bytes  }, { b_fov.buf,  0, fov_bytes   },
        { b_diff.buf, 0, diff_bytes  }, { b_stat.buf, 0, 16          },
    };
    VkWriteDescriptorSet writes[6];
    for (int i = 0; i < 6; i++) {
        writes[i] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = i, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbis[i] };
    }
    vkUpdateDescriptorSets(dev, 6, writes, 0, NULL);

    VkCommandPoolCreateInfo cmdpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = qf, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT };
    VkCommandPool cmdp;
    vkCreateCommandPool(dev, &cmdpci, NULL, &cmdp);
    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cmdp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cb;
    vkAllocateCommandBuffers(dev, &cbai, &cb);

    VkQueryPoolCreateInfo qpci = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 };
    VkQueryPool qp;
    vkCreateQueryPool(dev, &qpci, NULL, &qp);

    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence;
    vkCreateFence(dev, &fci, NULL, &fence);

    // Init curr and prev on GPU
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(cb, &bi);
    VkBufferCopy copy = { 0, 0, frame_bytes };
    vkCmdCopyBuffer(cb, b_stage.buf, b_curr.buf, 1, &copy);
    vkCmdCopyBuffer(cb, b_stage.buf, b_prev.buf, 1, &copy);
    vkEndCommandBuffer(cb);
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    vkQueueSubmit(queue, 1, &si, fence);
    vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
    vkResetFences(dev, 1, &fence);

    // Pre-record crop+diff command buffer (zero-copy DMA-BUF steady state)
    vkBeginCommandBuffer(cb, &bi);
    vkCmdResetQueryPool(cb, qp, 0, 2);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    vkCmdFillBuffer(cb, b_stat.buf, 0, 4, 0);
    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    PushParams pp0 = { W, H, G, F, 1000, 600, 8, 0 };
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp0), &pp0);
    vkCmdDispatch(cb, (G + 15) / 16, (G + 15) / 16, 1);
    PushParams pp1 = { W, H, G, F, 1000, 600, 8, 1 };
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp1), &pp1);
    vkCmdDispatch(cb, (F + 15) / 16, (F + 15) / 16, 1);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    vkEndCommandBuffer(cb);

    const int WARM = 50, N = 500;
    for (int i = 0; i < WARM; i++) {
        vkQueueSubmit(queue, 1, &si, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        vkResetFences(dev, 1, &fence);
    }
    double *wall = malloc(sizeof(double) * N);
    double *gpu  = malloc(sizeof(double) * N);
    for (int i = 0; i < N; i++) {
        double t0 = now_ms();
        vkQueueSubmit(queue, 1, &si, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        double t1 = now_ms();
        vkResetFences(dev, 1, &fence);
        uint64_t ts[2];
        vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        wall[i] = t1 - t0;
        gpu[i]  = (double)(ts[1] - ts[0]) * props.limits.timestampPeriod * 1e-6;
    }
    print_stats("vk crop+diff 2560x1600 (GPU ts)", gpu, N);
    print_stats("vk crop+diff 2560x1600 (wall+fence)", wall, N);

    // Also measure CPU->GPU upload + crop+diff (non-zero-copy SHM fallback)
    vkBeginCommandBuffer(cb, &bi);
    vkCmdCopyBuffer(cb, b_stage.buf, b_curr.buf, 1, &copy);
    VkMemoryBarrier mb0 = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb0, 0, NULL, 0, NULL);
    vkCmdFillBuffer(cb, b_stat.buf, 0, 4, 0);
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp0), &pp0);
    vkCmdDispatch(cb, (G + 15) / 16, (G + 15) / 16, 1);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp1), &pp1);
    vkCmdDispatch(cb, (F + 15) / 16, (F + 15) / 16, 1);
    vkEndCommandBuffer(cb);
    for (int i = 0; i < 20; i++) {
        vkQueueSubmit(queue, 1, &si, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        vkResetFences(dev, 1, &fence);
    }
    for (int i = 0; i < 200; i++) {
        double t0 = now_ms();
        vkQueueSubmit(queue, 1, &si, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        double t1 = now_ms();
        vkResetFences(dev, 1, &fence);
        wall[i] = t1 - t0;
    }
    print_stats("vk upload 16MB + crop+diff (wall)", wall, 200);

    // Measure GPU->CPU readback of 384x384 + 224x224 fp32 crops (for mtmd CPU bitmap handoff)
    void *gm = NULL, *fm = NULL;
    vkMapMemory(dev, b_glob.mem, 0, glob_bytes, 0, &gm);
    vkMapMemory(dev, b_fov.mem, 0, fov_bytes, 0, &fm);
    void *dst = malloc(glob_bytes + fov_bytes);
    volatile uint64_t sink = 0;
    for (int i = 0; i < 200; i++) {
        double t0 = now_ms();
        memcpy(dst, gm, glob_bytes);
        memcpy((char *)dst + glob_bytes, fm, fov_bytes);
        sink += ((const volatile uint32_t *)dst)[i & 1023];
        double t1 = now_ms();
        wall[i] = t1 - t0;
    }
    (void)sink;
    print_stats("host readback 384+224 fp32 (memcpy)", wall, 200);
    free(dst);
    vkUnmapMemory(dev, b_glob.mem);
    vkUnmapMemory(dev, b_fov.mem);

    free(wall);
    free(gpu);
    vkDestroyFence(dev, fence, NULL);
    vkDestroyQueryPool(dev, qp, NULL);
    vkDestroyCommandPool(dev, cmdp, NULL);
    vkDestroyDescriptorPool(dev, dp, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyShaderModule(dev, sm, NULL);
    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyBuffer(dev, b_stage.buf, NULL); vkFreeMemory(dev, b_stage.mem, NULL);
    vkDestroyBuffer(dev, b_stat.buf, NULL);  vkFreeMemory(dev, b_stat.mem, NULL);
    vkDestroyBuffer(dev, b_diff.buf, NULL);  vkFreeMemory(dev, b_diff.mem, NULL);
    vkDestroyBuffer(dev, b_fov.buf, NULL);   vkFreeMemory(dev, b_fov.mem, NULL);
    vkDestroyBuffer(dev, b_glob.buf, NULL);  vkFreeMemory(dev, b_glob.mem, NULL);
    vkDestroyBuffer(dev, b_prev.buf, NULL);  vkFreeMemory(dev, b_prev.mem, NULL);
    vkDestroyBuffer(dev, b_curr.buf, NULL);  vkFreeMemory(dev, b_curr.mem, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
}

int main(void) {
    printf("=== HELIX STEP-0 IO & PREPROCESS BENCH (flowz13) ===\n");
    bench_uinput();
    bench_vulkan_crop("<scratch>/helix-desktop/crop_diff.spv");
    return 0;
}
