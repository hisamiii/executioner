#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vulkan/vulkan.h>

// Quick cold-DRAM benchmark: cycles through 8 distinct weight matrices (> 24MB total)
// comparing Q8_0 FP16-WMMA vs Q8_0 DOT4 vs F16 WMMA on REAL 8060S DRAM!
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

static double time_cold(VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkFence fen, VkQueryPool qp, float tsp,
    VkPipeline pipe, VkPipelineLayout pl, VkDescriptorSet *dss, int nds, uint32_t M, uint32_t N, uint32_t K, uint32_t gx, uint32_t gy)
{
    uint32_t pc[4] = { M, N, K, 0 };
    CHECK_VK(vkResetCommandBuffer(cmd, 0));
    CHECK_VK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){ .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }));
    vkCmdResetQueryPool(cmd, qp, 0, 2);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    for (int i = 0; i < nds; i++) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dss[i], 0, NULL);
        vkCmdDispatch(cmd, gx, gy, 1);
    }
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    CHECK_VK(vkEndCommandBuffer(cmd));
    for (int i = 0; i < 8; i++) {
        CHECK_VK(vkResetFences(dev, 1, &fen));
        CHECK_VK(vkQueueSubmit(q, 1, &(VkSubmitInfo){ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd }, fen));
        CHECK_VK(vkWaitForFences(dev, 1, &fen, VK_TRUE, UINT64_MAX));
    }
    double ms[30];
    for (int i = 0; i < 30; i++) {
        CHECK_VK(vkResetFences(dev, 1, &fen));
        CHECK_VK(vkQueueSubmit(q, 1, &(VkSubmitInfo){ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd }, fen));
        CHECK_VK(vkWaitForFences(dev, 1, &fen, VK_TRUE, UINT64_MAX));
        uint64_t ts[2]; CHECK_VK(vkGetQueryPoolResults(dev, qp, 0, 2, 16, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        ms[i] = (double)(ts[1]-ts[0]) * tsp * 1e-6 / nds;
    }
    qsort(ms, 30, sizeof(double), cmp_d);
    return ms[15];
}

int main(void) {
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3 };
    VkInstance inst; CHECK_VK(vkCreateInstance(&(VkInstanceCreateInfo){ .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app }, NULL, &inst));
    uint32_t nd = 1; VkPhysicalDevice phys; vkEnumeratePhysicalDevices(inst, &nd, &phys);
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(phys, &props);
    uint32_t qf = 0; uint32_t nqf = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, NULL);
    VkQueueFamilyProperties *qfs = calloc(nqf, sizeof(*qfs)); vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qfs);
    for (uint32_t i=0;i<nqf;i++) if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf=i; break; }
    float prio = 1.0f;
    const char *exts[] = { "VK_KHR_cooperative_matrix", "VK_KHR_shader_float16_int8", "VK_KHR_16bit_storage", "VK_EXT_subgroup_size_control" };
    VkPhysicalDeviceVulkan13Features f13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .shaderIntegerDotProduct = VK_TRUE };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, .pNext = &f13, .cooperativeMatrix = VK_TRUE };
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

    // Allocate 200 MB of distinct weight slices -> 100% cold DRAM!
    const int NDS = 16;
    VkDeviceSize stride = 8 * 1024 * 1024;
    VkMemoryPropertyFlags dl = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VkDeviceMemory m_a, m_ad, m_w, m_wd, m_aux, m_res, m_c16, m_c32;
    VkBuffer b_a   = mk_buf(phys, dev, 4*1024*1024, dl, &m_a);
    VkBuffer b_ad  = mk_buf(phys, dev, 512*1024, dl, &m_ad);
    VkBuffer b_w   = mk_buf(phys, dev, NDS * stride, dl, &m_w);
    VkBuffer b_wd  = mk_buf(phys, dev, NDS * 512*1024, dl, &m_wd);
    VkBuffer b_aux = mk_buf(phys, dev, 65536, dl, &m_aux);
    VkBuffer b_res = mk_buf(phys, dev, 4*1024*1024, dl, &m_res);
    VkBuffer b_c16 = mk_buf(phys, dev, 4*1024*1024, dl, &m_c16);
    VkBuffer b_c32 = mk_buf(phys, dev, 4*1024*1024, dl, &m_c32);

    VkDescriptorSetLayoutBinding lbs7[7]; for (int i=0;i<7;i++) lbs7[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayout dsl7; CHECK_VK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){ .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 7, .pBindings = lbs7 }, NULL, &dsl7));
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 16 };
    VkPipelineLayout pl7; CHECK_VK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){ .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl7, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr }, NULL, &pl7));
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256 };
    VkDescriptorPool dp; CHECK_VK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){ .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 32, .poolSizeCount = 1, .pPoolSizes = &ps }, NULL, &dp));

    VkDescriptorSet dss7[NDS];
    for (int i=0;i<NDS;i++) {
        CHECK_VK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){ .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl7 }, &dss7[i]));
        VkDescriptorBufferInfo bi[7] = { {b_a,0,4*1024*1024}, {b_w, i*stride, stride}, {b_wd, i*512*1024, 512*1024}, {b_aux,0,65536}, {b_res,0,4*1024*1024}, {b_c16,0,4*1024*1024}, {b_c32,0,4*1024*1024} };
        VkWriteDescriptorSet w[7]; for (int j=0;j<7;j++) w[j]=(VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dss7[i], .dstBinding = j, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[j] };
        vkUpdateDescriptorSets(dev, 7, w, 0, NULL);
    }

    VkDescriptorSetLayoutBinding lbs8[8]; for (int i=0;i<8;i++) lbs8[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayout dsl8; CHECK_VK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){ .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 8, .pBindings = lbs8 }, NULL, &dsl8));
    VkPipelineLayout pl8; CHECK_VK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){ .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl8, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr }, NULL, &pl8));
    VkDescriptorSet dss8[NDS];
    for (int i=0;i<NDS;i++) {
        CHECK_VK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){ .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl8 }, &dss8[i]));
        VkDescriptorBufferInfo bi[8] = { {b_a,0,4*1024*1024}, {b_ad,0,512*1024}, {b_w, i*stride, stride}, {b_wd, i*512*1024, 512*1024}, {b_aux,0,65536}, {b_res,0,4*1024*1024}, {b_c16,0,4*1024*1024}, {b_c32,0,4*1024*1024} };
        VkWriteDescriptorSet w[8]; for (int j=0;j<8;j++) w[j]=(VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dss8[i], .dstBinding = j, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[j] };
        vkUpdateDescriptorSets(dev, 8, w, 0, NULL);
    }

    VkShaderModule sm_w = load_spv(dev, "./runtime/shaders/gemm_q8_fast.spv");
    VkShaderModule sm_d = load_spv(dev, "./runtime/shaders/gemm_q8_dot4.spv");
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, .requiredSubgroupSize = 32 };
    VkSpecializationMapEntry m7[7]; for (int i=0;i<7;i++) m7[i]=(VkSpecializationMapEntry){i,i*4,4};
    VkSpecializationMapEntry m5[5]; for (int i=0;i<5;i++) m5[i]=(VkSpecializationMapEntry){i,i*4,4};

    uint32_t wcfg[][7] = { {128,64,64,4,2,0,256}, {128,32,64,8,1,0,256}, {64,64,64,2,2,0,128}, {64,32,64,4,1,0,128} };
    const char *wn[] = { "W128x64", "W128x32", "W64x64", "W64x32" };
    VkPipeline wp[4];
    for (int c=0;c<4;c++) {
        VkSpecializationInfo si = { 7, m7, sizeof(wcfg[c]), wcfg[c] };
        CHECK_VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &(VkComputePipelineCreateInfo){ .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &sg, .flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm_w, .pName = "main", .pSpecializationInfo = &si }, .layout = pl7 }, NULL, &wp[c]));
    }
    uint32_t dcfg[][5] = { {128,4,8,0,256}, {64,16,4,0,512} };
    const char *dn[] = { "D128x4", "D64x16" };
    VkPipeline dp_[2];
    for (int c=0;c<2;c++) {
        VkSpecializationInfo si = { 5, m5, sizeof(dcfg[c]), dcfg[c] };
        CHECK_VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &(VkComputePipelineCreateInfo){ .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &sg, .flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm_d, .pName = "main", .pSpecializationInfo = &si }, .layout = pl8 }, NULL, &dp_[c]));
    }

    struct { const char *name; uint32_t M,N,K,cnt; } sh[] = {
        { "conv_in ", 128, 3072, 1024, 8 },
        { "conv_out", 128, 1024, 1024, 8 },
        { "attn_q/o", 128, 1024, 1024, 12 },
        { "attn_k/v", 128,  512, 1024, 12 },
        { "ffn_g/u ", 128, 2560, 1024, 28 },
        { "ffn_down", 128, 1024, 2560, 14 },
    };
    printf("=== COLD DRAM BENCH (16 distinct slices, 128MB > L2!) ===\n");
    double tot_w = 0, tot_d = 0;
    for (int s=0;s<6;s++) {
        double wmb = (double)sh[s].N * sh[s].K * 1.0625 / 1e6;
        printf("%s (%.2fMB x%u):", sh[s].name, wmb, sh[s].cnt);
        double bw = 1e9, bd = 1e9;
        for (int c=0;c<4;c++) {
            double t = time_cold(dev, q, cmd, fen, qp, props.limits.timestampPeriod, wp[c], pl7, dss7, NDS, sh[s].M, sh[s].N, sh[s].K, sh[s].N/wcfg[c][1], sh[s].M/wcfg[c][0]);
            printf(" %s=%.4f(%.0f)", wn[c], t, wmb/t);
            if (t < bw) bw = t;
        }
        for (int c=0;c<2;c++) {
            double t = time_cold(dev, q, cmd, fen, qp, props.limits.timestampPeriod, dp_[c], pl8, dss8, NDS, sh[s].M, sh[s].N, sh[s].K, sh[s].N/dcfg[c][1], sh[s].M/dcfg[c][0]);
            printf(" %s=%.4f(%.0f)", dn[c], t, wmb/t);
            if (t < bd) bd = t;
        }
        printf("  [best %.3fms]\n", (bw<bd?bw:bd)*sh[s].cnt);
        tot_w += bw * sh[s].cnt;
        tot_d += bd * sh[s].cnt;
    }
    printf("COLD DRAM TOTALS: WMMA=%.3f ms, DOT4=%.3f ms\n", tot_w, tot_d);
    return 0;
}
