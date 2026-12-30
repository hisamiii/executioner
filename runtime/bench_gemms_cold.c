#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#define CHECK_VK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { fprintf(stderr, "VK err %d line %d\n", (int)_r, __LINE__); exit(1); } } while(0)

static uint32_t find_mem(VkPhysicalDevice p, uint32_t bits, VkMemoryPropertyFlags f) {
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(p, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & f) == f)) return i;
    exit(2);
}

static VkShaderModule load_spv(VkDevice d, const char *p) {
    FILE *f = fopen(p, "rb"); fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *c = malloc(sz); size_t r = fread(c, 1, sz, f); (void)r; fclose(f);
    VkShaderModuleCreateInfo ci = {.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,.codeSize=sz,.pCode=c};
    VkShaderModule m; CHECK_VK(vkCreateShaderModule(d, &ci, NULL, &m)); free(c); return m;
}

typedef struct {
    const char *name;
    VkShaderModule sm;
    uint32_t nvals;
    uint32_t vals[7];
    uint32_t tile_m, tile_n;
} Cfg;

int main(void) {
    VkApplicationInfo app = {.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,.apiVersion=VK_API_VERSION_1_3};
    VkInstance inst; CHECK_VK(vkCreateInstance(&(VkInstanceCreateInfo){.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&app}, NULL, &inst));
    uint32_t nd = 1; VkPhysicalDevice phys; CHECK_VK(vkEnumeratePhysicalDevices(inst, &nd, &phys));
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(phys, &props);
    float tsp = props.limits.timestampPeriod;
    float prio = 1.0f;
    const char *exts[] = {"VK_KHR_cooperative_matrix","VK_KHR_shader_float16_int8","VK_KHR_16bit_storage","VK_EXT_subgroup_size_control"};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,.cooperativeMatrix=VK_TRUE};
    VkPhysicalDeviceSubgroupSizeControlFeatures sgf = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,.pNext=&cmf,.subgroupSizeControl=VK_TRUE,.computeFullSubgroups=VK_TRUE};
    VkPhysicalDeviceShaderFloat16Int8Features f16f = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,.pNext=&sgf,.shaderFloat16=VK_TRUE};
    VkPhysicalDevice16BitStorageFeatures s16f = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,.pNext=&f16f,.storageBuffer16BitAccess=VK_TRUE};
    VkPhysicalDeviceFeatures2 f2 = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,.pNext=&s16f};
    VkDevice dev; CHECK_VK(vkCreateDevice(phys, &(VkDeviceCreateInfo){.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,.pNext=&f2,.queueCreateInfoCount=1,.pQueueCreateInfos=&(VkDeviceQueueCreateInfo){.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,.queueFamilyIndex=0,.queueCount=1,.pQueuePriorities=&prio},.enabledExtensionCount=4,.ppEnabledExtensionNames=exts}, NULL, &dev));
    VkQueue q; vkGetDeviceQueue(dev, 0, 0, &q);

    VkDeviceSize sz = 512u * 1024 * 1024;
    VkBuffer buf; CHECK_VK(vkCreateBuffer(dev, &(VkBufferCreateInfo){.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.size=sz,.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,.sharingMode=VK_SHARING_MODE_EXCLUSIVE}, NULL, &buf));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, buf, &mr);
    VkDeviceMemory mem; CHECK_VK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.allocationSize=mr.size,.memoryTypeIndex=find_mem(phys, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)}, NULL, &mem));
    CHECK_VK(vkBindBufferMemory(dev, buf, mem, 0));

    VkDescriptorSetLayoutBinding bs[6];
    for (int i = 0; i < 6; i++) bs[i] = (VkDescriptorSetLayoutBinding){.binding=i,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=1,.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayout dsl; CHECK_VK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,.bindingCount=6,.pBindings=bs}, NULL, &dsl));
    VkPipelineLayout pl; CHECK_VK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,.setLayoutCount=1,.pSetLayouts=&dsl,.pushConstantRangeCount=1,.pPushConstantRanges=&(VkPushConstantRange){VK_SHADER_STAGE_COMPUTE_BIT,0,16}}, NULL, &pl));
    VkDescriptorPool dp; CHECK_VK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,.maxSets=64,.poolSizeCount=1,.pPoolSizes=&(VkDescriptorPoolSize){VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,512}}, NULL, &dp));
    VkCommandPool cp; CHECK_VK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,.queueFamilyIndex=0}, NULL, &cp));
    VkCommandBuffer cmd; CHECK_VK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,.commandPool=cp,.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,.commandBufferCount=1}, &cmd));
    VkFence fence; CHECK_VK(vkCreateFence(dev, &(VkFenceCreateInfo){.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}, NULL, &fence));
    VkQueryPool qp; CHECK_VK(vkCreateQueryPool(dev, &(VkQueryPoolCreateInfo){.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,.queryType=VK_QUERY_TYPE_TIMESTAMP,.queryCount=2}, NULL, &qp));

    VkShaderModule sm_coop   = load_spv(dev, "<scratch>/helix-desktop/runtime/shaders/gemm_coop.spv");
    VkShaderModule sm_fast   = load_spv(dev, "<scratch>/helix-desktop/runtime/shaders/gemm_fast.spv");
    VkShaderModule sm_direct = load_spv(dev, "<scratch>/helix-desktop/runtime/shaders/gemm_direct.spv");

    // 10 distinct weight slices of 34 MB = 340 MB cold!
    VkDescriptorSet dss[10];
    for (int k = 0; k < 10; k++) {
        CHECK_VK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,.descriptorPool=dp,.descriptorSetCount=1,.pSetLayouts=&dsl}, &dss[k]));
        VkDeviceSize woff = (VkDeviceSize)k * 34u * 1024 * 1024 + 64u * 1024 * 1024;
        VkDescriptorBufferInfo dbis[6] = {{buf,0,32*1024*1024},{buf,woff,34*1024*1024},{buf,0,4096},{buf,0,4096},{buf,32*1024*1024,32*1024*1024},{buf,0,4096}};
        VkWriteDescriptorSet ws[6];
        for (int i=0;i<6;i++) ws[i]=(VkWriteDescriptorSet){.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=dss[k],.dstBinding=i,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&dbis[i]};
        vkUpdateDescriptorSets(dev, 6, ws, 0, NULL);
    }

    Cfg cfgs[] = {
        {"coop   64x64x32",          sm_coop,   6, {64,64,32,2,2,0,0},    64, 64},
        {"fast  128x32x64 (8x1)",    sm_fast,   7, {128,32,64,8,1,0,256},128, 32},
        {"fast  128x32x64 (4x2)",    sm_fast,   7, {128,32,64,4,2,0,256},128, 32},
        {"fast  128x64x64 (4x2)",    sm_fast,   7, {128,64,64,4,2,0,256},128, 64},
        {"fast   64x64x64 (2x2)",    sm_fast,   7, {64,64,64,2,2,0,128},  64, 64},
        {"fast   32x64x64 (2x2)",    sm_fast,   7, {32,64,64,2,2,0,128},  32, 64},
        {"dir   128x32 (2x1, 4x1)",  sm_direct, 7, {2,1,4,1,0,128,2},    128, 16},
        {"dir   128x32 (2x1, 4x2)",  sm_direct, 7, {2,1,4,2,0,256,2},    128, 32},
        {"dir    64x64 (2x2, 2x2)",  sm_direct, 7, {2,2,2,2,0,128,2},     64, 64},
        {"dir    32x64 (1x2, 2x2)",  sm_direct, 7, {1,2,2,2,0,128,2},     32, 64},
        {"dir    32x32 (1x1, 2x2)",  sm_direct, 7, {1,1,2,2,0,128,2},     32, 32},
        {"dir    32x32 (1x1, 2x2)u4",sm_direct, 7, {1,1,2,2,0,128,4},     32, 32},
    };
    uint32_t shapes[][3] = {
        {128, 2560, 1024},
        {128, 3072, 1024},
        {128, 1024, 2560},
        {32,  4096, 4096},
        {256, 2560, 1024},
        {832, 2560, 1024},
    };
    for (size_t si2 = 0; si2 < 6; si2++) {
        uint32_t M=shapes[si2][0], N=shapes[si2][1], K=shapes[si2][2];
        double wmb = (double)N*K*2.0 / (1024*1024);
        printf("=== COLD 10x (%ux%ux%u, %.2f MB/op = %.1f MB total) ===\n", M, N, K, wmb, 10*wmb);
        for (size_t ci = 0; ci < sizeof(cfgs)/sizeof(cfgs[0]); ci++) {
            if (cfgs[ci].tile_m > M && !(M == 32 && cfgs[ci].tile_m == 32)) continue;
            if (M == 32 && cfgs[ci].tile_m > 32) continue;
            if (M == 128 && cfgs[ci].tile_m == 32) continue;
            VkSpecializationMapEntry me[7]; for (int i=0;i<7;i++) me[i]=(VkSpecializationMapEntry){i,i*4,4};
            VkSpecializationInfo si = {cfgs[ci].nvals, me, cfgs[ci].nvals*4, cfgs[ci].vals};
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg = {.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,.requiredSubgroupSize=32};
            VkPipeline pg; CHECK_VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &(VkComputePipelineCreateInfo){.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,.stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.pNext=&sg,.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,.stage=VK_SHADER_STAGE_COMPUTE_BIT,.module=cfgs[ci].sm,.pName="main",.pSpecializationInfo=&si},.layout=pl}, NULL, &pg));
            uint32_t pc[4] = {M,N,K,0};
            vkResetCommandBuffer(cmd, 0);
            vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO});
            vkCmdResetQueryPool(cmd, qp, 0, 2);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pg);
            vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
            for (int k = 0; k < 10; k++) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dss[k], 0, NULL);
                vkCmdDispatch(cmd, (N+cfgs[ci].tile_n-1)/cfgs[ci].tile_n, (M+cfgs[ci].tile_m-1)/cfgs[ci].tile_m, 1);
                VkMemoryBarrier mb = {.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT,.dstAccessMask=VK_ACCESS_SHADER_READ_BIT};
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
            }
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
            vkEndCommandBuffer(cmd);
            // warmup + measure
            vkResetFences(dev, 1, &fence); vkQueueSubmit(q, 1, &(VkSubmitInfo){.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cmd}, fence); vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
            vkResetFences(dev, 1, &fence); vkQueueSubmit(q, 1, &(VkSubmitInfo){.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cmd}, fence); vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
            uint64_t ts[2]; vkGetQueryPoolResults(dev, qp, 0, 2, 16, ts, 8, VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT);
            double ms = (double)(ts[1]-ts[0])*tsp*1e-6/10.0;
            double eff_bw = (double)N*K*2.0*1e-9/(ms*1e-3);
            double tflops = 2.0*M*N*K*1e-12/(ms*1e-3);
            printf("  %-26s : %.3f ms/op | %6.1f GB/s | %5.2f TFLOPS\n", cfgs[ci].name, ms, eff_bw, tflops);
            vkDestroyPipeline(dev, pg, NULL);
        }
    }
    return 0;
}
