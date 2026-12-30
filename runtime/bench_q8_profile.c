#include "vision_vk.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#define CHECK_VK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { fprintf(stderr, "VK err %d @ %d\n", (int)_r, __LINE__); exit(1); } } while(0)

static VkShaderModule load_spv(VkDevice dev, const char *p) {
    FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *c = malloc(sz); if (fread(c, 1, sz, f) != (size_t)sz) exit(1); fclose(f);
    VkShaderModule m; CHECK_VK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){ .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sz, .pCode = c }, NULL, &m));
    free(c); return m;
}
static uint32_t fmt_mt(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags req) {
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if ((bits & (1u<<i)) && ((mp.memoryTypes[i].propertyFlags & req) == req)) return i;
    exit(1);
}
static VkBuffer mk_buf(VkPhysicalDevice phys, VkDevice dev, VkDeviceSize sz, VkMemoryPropertyFlags props, VkDeviceMemory *om) {
    VkBuffer b; CHECK_VK(vkCreateBuffer(dev, &(VkBufferCreateInfo){ .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = sz, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE }, NULL, &b));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b, &mr);
    CHECK_VK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){ .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = fmt_mt(phys, mr.memoryTypeBits, props) }, NULL, om));
    CHECK_VK(vkBindBufferMemory(dev, b, *om, 0));
    return b;
}
static int cmp_d(const void *a, const void *b) { double x=*(const double*)a, y=*(const double*)b; return (x>y)-(x<y); }

static double time_pipe(VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkFence fen, VkQueryPool qp, float tsp,
    VkPipeline pipe, VkPipelineLayout pl, VkDescriptorSet ds, uint32_t M, uint32_t N, uint32_t K, uint32_t gx, uint32_t gy)
{
    uint32_t pc[4] = { M, N, K, 0 };
    CHECK_VK(vkResetCommandBuffer(cmd, 0));
    CHECK_VK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){ .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }));
    vkCmdResetQueryPool(cmd, qp, 0, 2);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    vkCmdDispatch(cmd, gx, gy, 1);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    CHECK_VK(vkEndCommandBuffer(cmd));
    for (int i = 0; i < 10; i++) {
        CHECK_VK(vkResetFences(dev, 1, &fen));
        CHECK_VK(vkQueueSubmit(q, 1, &(VkSubmitInfo){ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd }, fen));
        CHECK_VK(vkWaitForFences(dev, 1, &fen, VK_TRUE, UINT64_MAX));
    }
    double ms[40];
    for (int i = 0; i < 40; i++) {
        CHECK_VK(vkResetFences(dev, 1, &fen));
        CHECK_VK(vkQueueSubmit(q, 1, &(VkSubmitInfo){ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd }, fen));
        CHECK_VK(vkWaitForFences(dev, 1, &fen, VK_TRUE, UINT64_MAX));
        uint64_t ts[2]; CHECK_VK(vkGetQueryPoolResults(dev, qp, 0, 2, 16, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        ms[i] = (double)(ts[1]-ts[0]) * tsp * 1e-6;
    }
    qsort(ms, 40, sizeof(double), cmp_d);
    return ms[20];
}

int main(void) {
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3 };
    VkInstance inst; CHECK_VK(vkCreateInstance(&(VkInstanceCreateInfo){ .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app }, NULL, &inst));
    uint32_t nd = 1; VkPhysicalDevice phys; vkEnumeratePhysicalDevices(inst, &nd, &phys);
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(phys, &props);
    uint32_t nqf = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, NULL);
    VkQueueFamilyProperties *qfs = calloc(nqf, sizeof(*qfs)); vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qfs);
    uint32_t qf = 0; for (uint32_t i=0;i<nqf;i++) if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf=i; break; }
    float prio = 1.0f;
    const char *exts[] = { "VK_KHR_cooperative_matrix", "VK_KHR_shader_float16_int8", "VK_KHR_16bit_storage", "VK_EXT_subgroup_size_control" };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, .cooperativeMatrix = VK_TRUE };
    VkPhysicalDeviceSubgroupSizeControlFeatures sgf = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES, .pNext = &cmf, .subgroupSizeControl = VK_TRUE, .computeFullSubgroups = VK_TRUE };
    VkPhysicalDeviceShaderFloat16Int8Features f16f = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, .pNext = &sgf, .shaderFloat16 = VK_TRUE };
    VkPhysicalDevice16BitStorageFeatures s16f = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, .pNext = &f16f, .storageBuffer16BitAccess = VK_TRUE };
    VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &s16f };
    VkDevice dev; CHECK_VK(vkCreateDevice(phys, &(VkDeviceCreateInfo){ .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f2, .queueCreateInfoCount = 1, .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){ .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qf, .queueCount = 1, .pQueuePriorities = &prio }, .enabledExtensionCount = 4, .ppEnabledExtensionNames = exts }, NULL, &dev));
    VkQueue q; vkGetDeviceQueue(dev, qf, 0, &q);
    VkCommandPool cp; CHECK_VK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){ .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = qf }, NULL, &cp));
    VkCommandBuffer cmd; CHECK_VK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){ .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 }, &cmd));
    VkFence fen; CHECK_VK(vkCreateFence(dev, &(VkFenceCreateInfo){ .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }, NULL, &fen));
    VkQueryPool qp; CHECK_VK(vkCreateQueryPool(dev, &(VkQueryPoolCreateInfo){ .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 }, NULL, &qp));

    VkMemoryPropertyFlags dl = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VkDeviceMemory dm[7];
    VkBuffer b[7];
    VkDeviceSize sz[7] = { 4*1024*1024, 32*1024*1024, 2*1024*1024, 65536, 4*1024*1024, 4*1024*1024, 4*1024*1024 };
    for (int i=0;i<7;i++) b[i] = mk_buf(phys, dev, sz[i], dl, &dm[i]);

    VkDescriptorSetLayoutBinding lbs[7];
    for (int i=0;i<7;i++) lbs[i] = (VkDescriptorSetLayoutBinding){ i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL };
    VkDescriptorSetLayout dsl; CHECK_VK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){ .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 7, .pBindings = lbs }, NULL, &dsl));
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 16 };
    VkPipelineLayout pl; CHECK_VK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){ .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr }, NULL, &pl));
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16 };
    VkDescriptorPool dp; CHECK_VK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){ .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 2, .poolSizeCount = 1, .pPoolSizes = &ps }, NULL, &dp));
    VkDescriptorSet ds; CHECK_VK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){ .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl }, &ds));
    VkDescriptorBufferInfo bi[7]; VkWriteDescriptorSet w[7];
    for (int i=0;i<7;i++) { bi[i]=(VkDescriptorBufferInfo){ b[i], 0, sz[i] }; w[i]=(VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = i, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[i] }; }
    vkUpdateDescriptorSets(dev, 7, w, 0, NULL);

    VkShaderModule sm_fast = load_spv(dev, "./runtime/shaders/gemm_q8_fast.spv");
    VkShaderModule sm_small = load_spv(dev, "./runtime/shaders/gemm_q8_small.spv");
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, .requiredSubgroupSize = 32 };
    VkSpecializationMapEntry map7[7]; for (int i=0;i<7;i++) map7[i]=(VkSpecializationMapEntry){i,i*4,4};
    VkSpecializationMapEntry map4[4]; for (int i=0;i<4;i++) map4[i]=(VkSpecializationMapEntry){i,i*4,4};

    struct { const char *name; uint32_t M,N,K,cnt; } shapes[] = {
        { "conv_in ", 128, 3072, 1024, 8 },
        { "conv_out", 128, 1024, 1024, 8 },
        { "attn_q/o", 128, 1024, 1024, 12 },
        { "attn_k/v", 128,  512, 1024, 12 },
        { "ffn_g/u ", 128, 2560, 1024, 28 },
        { "ffn_down", 128, 1024, 2560, 14 },
        { "mm0     ",  32, 4096, 4096, 1 },
        { "mm2     ",  32, 2048, 4096, 1 },
    };

    uint32_t cfgs[][7] = {
        { 128, 64, 64, 4, 2, 0, 256 },
        { 128, 32, 64, 8, 1, 0, 256 },
        { 128, 32, 64, 4, 2, 0, 256 },
        {  64, 64, 64, 2, 2, 0, 128 },
        {  64, 32, 64, 4, 1, 0, 128 },
    };
    const char *cnames[] = { "128x64_4x2", "128x32_8x1", "128x32_4x2", "64x64_2x2", "64x32_4x1" };

    VkPipeline pipes[5];
    for (int c=0;c<5;c++) {
        VkSpecializationInfo si = { 7, map7, sizeof(cfgs[c]), cfgs[c] };
        CHECK_VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &(VkComputePipelineCreateInfo){ .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &sg, .flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm_fast, .pName = "main", .pSpecializationInfo = &si }, .layout = pl }, NULL, &pipes[c]));
    }
    double total_best = 0;
    for (int s=0;s<6;s++) {
        double wmb = (double)shapes[s].N * shapes[s].K / 1e6;
        printf("%s (%ux%ux%u x%u, %.1f MB):", shapes[s].name, shapes[s].M, shapes[s].N, shapes[s].K, shapes[s].cnt, wmb);
        double best = 1e9;
        for (int c=0;c<5;c++) {
            uint32_t bm=cfgs[c][0], bn=cfgs[c][1];
            double t = time_pipe(dev, q, cmd, fen, qp, props.limits.timestampPeriod, pipes[c], pl, ds, shapes[s].M, shapes[s].N, shapes[s].K, (shapes[s].N+bn-1)/bn, (shapes[s].M+bm-1)/bm);
            printf("  %s=%.4f(%.0fGB/s)", cnames[c], t, wmb/t);
            if (t < best) best = t;
        }
        printf("  -> sum=%.3f ms\n", best * shapes[s].cnt);
        total_best += best * shapes[s].cnt;
    }
    // Projector
    for (int s=6;s<8;s++) {
        double wmb = (double)shapes[s].N * shapes[s].K / 1e6;
        printf("%s (%ux%ux%u x%u, %.1f MB):", shapes[s].name, shapes[s].M, shapes[s].N, shapes[s].K, shapes[s].cnt, wmb);
        double best = 1e9;
        uint32_t scfgs[][4] = { {32, 2, 2, 2}, {64, 2, 2, 2} };
        for (int c=0;c<2;c++) {
            VkSpecializationInfo si = { 4, map4, sizeof(scfgs[c]), scfgs[c] };
            VkPipeline p; CHECK_VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &(VkComputePipelineCreateInfo){ .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &sg, .flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm_small, .pName = "main", .pSpecializationInfo = &si }, .layout = pl }, NULL, &p));
            uint32_t bn = scfgs[c][0];
            double t = time_pipe(dev, q, cmd, fen, qp, props.limits.timestampPeriod, p, pl, ds, shapes[s].M, shapes[s].N, shapes[s].K, shapes[s].N/bn, 1);
            printf("  s%u=%.4f(%.0fGB/s)", bn, t, wmb/t);
            if (t < best) best = t;
            vkDestroyPipeline(dev, p, NULL);
        }
        printf("  -> sum=%.3f ms\n", best);
        total_best += best;
    }
    printf("TOTAL BEST GEMM = %.3f ms\n", total_best);
    return 0;
}
