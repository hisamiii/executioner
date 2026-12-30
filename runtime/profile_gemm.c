#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>

// Microbenchmark VisionVK kernels and GEMM shapes directly
#define CHECK_VK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { fprintf(stderr, "VK err %d at %d\n", (int)_r, __LINE__); exit(1); } } while(0)

static uint32_t find_mem(VkPhysicalDevice p, uint32_t bits, VkMemoryPropertyFlags f) {
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(p, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & f) == f)) return i;
    exit(2);
}

static VkShaderModule load_spv(VkDevice d, const char *p) {
    FILE *f = fopen(p, "rb"); fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *c = malloc(sz); fread(c, 1, sz, f); fclose(f);
    VkShaderModuleCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sz, .pCode = c};
    VkShaderModule m; CHECK_VK(vkCreateShaderModule(d, &ci, NULL, &m)); free(c); return m;
}

int main(void) {
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkInstance inst; CHECK_VK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t nd = 1; VkPhysicalDevice phys; CHECK_VK(vkEnumeratePhysicalDevices(inst, &nd, &phys));
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(phys, &props);
    float tsp = props.limits.timestampPeriod;
    uint32_t qf = 0;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qf, .queueCount = 1, .pQueuePriorities = &prio};
    const char *exts[] = {"VK_KHR_cooperative_matrix","VK_KHR_shader_float16_int8","VK_KHR_16bit_storage","VK_EXT_subgroup_size_control"};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, .cooperativeMatrix = VK_TRUE};
    VkPhysicalDeviceSubgroupSizeControlFeatures sgf = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES, .pNext = &cmf, .subgroupSizeControl = VK_TRUE, .computeFullSubgroups = VK_TRUE};
    VkPhysicalDeviceShaderFloat16Int8Features f16f = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, .pNext = &sgf, .shaderFloat16 = VK_TRUE};
    VkPhysicalDevice16BitStorageFeatures s16f = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, .pNext = &f16f, .storageBuffer16BitAccess = VK_TRUE};
    VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &s16f};
    VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f2, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci, .enabledExtensionCount = 4, .ppEnabledExtensionNames = exts};
    VkDevice dev; CHECK_VK(vkCreateDevice(phys, &dci, NULL, &dev));
    VkQueue q; vkGetDeviceQueue(dev, qf, 0, &q);

    VkDeviceSize sz = 64u * 1024 * 1024;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = sz, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    VkBuffer buf; CHECK_VK(vkCreateBuffer(dev, &bi, NULL, &buf));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, buf, &mr);
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = find_mem(phys, mr.memoryTypeBits, 1)};
    VkDeviceMemory mem; CHECK_VK(vkAllocateMemory(dev, &ai, NULL, &mem)); CHECK_VK(vkBindBufferMemory(dev, buf, mem, 0));

    VkShaderModule sm = load_spv(dev, "<scratch>/helix-desktop/runtime/shaders/gemm_coop.spv");
    VkDescriptorSetLayoutBinding bs[6];
    for (int i = 0; i < 6; i++) bs[i] = (VkDescriptorSetLayoutBinding){.binding=i,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=1,.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayout dsl; VkDescriptorSetLayoutCreateInfo dslci = {.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,.bindingCount=6,.pBindings=bs};
    CHECK_VK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));
    VkPushConstantRange pcr = {.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT,.size=16};
    VkPipelineLayout pl; VkPipelineLayoutCreateInfo plci = {.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,.setLayoutCount=1,.pSetLayouts=&dsl,.pushConstantRangeCount=1,.pPushConstantRanges=&pcr};
    CHECK_VK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));
    VkDescriptorPoolSize dps = {.type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=6};
    VkDescriptorPool dp; VkDescriptorPoolCreateInfo dpci = {.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,.maxSets=1,.poolSizeCount=1,.pPoolSizes=&dps};
    CHECK_VK(vkCreateDescriptorPool(dev, &dpci, NULL, &dp));
    VkDescriptorSet ds; VkDescriptorSetAllocateInfo dsai = {.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,.descriptorPool=dp,.descriptorSetCount=1,.pSetLayouts=&dsl};
    CHECK_VK(vkAllocateDescriptorSets(dev, &dsai, &ds));
    VkDescriptorBufferInfo dbis[6]; VkWriteDescriptorSet ws[6];
    for (int i = 0; i < 6; i++) {
        dbis[i] = (VkDescriptorBufferInfo){buf, 0, sz};
        ws[i] = (VkWriteDescriptorSet){.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=ds,.dstBinding=i,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&dbis[i]};
    }
    vkUpdateDescriptorSets(dev, 6, ws, 0, NULL);

    VkCommandPool cp; VkCommandPoolCreateInfo cpci = {.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,.queueFamilyIndex=qf};
    CHECK_VK(vkCreateCommandPool(dev, &cpci, NULL, &cp));
    VkCommandBuffer cmd; VkCommandBufferAllocateInfo cbai = {.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,.commandPool=cp,.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,.commandBufferCount=1};
    CHECK_VK(vkAllocateCommandBuffers(dev, &cbai, &cmd));
    VkFence fence; VkFenceCreateInfo fci = {.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; CHECK_VK(vkCreateFence(dev, &fci, NULL, &fence));
    VkQueryPool qp; VkQueryPoolCreateInfo qpci = {.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,.queryType=VK_QUERY_TYPE_TIMESTAMP,.queryCount=2};
    CHECK_VK(vkCreateQueryPool(dev, &qpci, NULL, &qp));

    uint32_t cfgs[][5] = {{64,64,32,2,2}, {32,64,32,2,2}, {32,32,32,2,2}};
    uint32_t shapes[][3] = {
        {128, 3072, 1024},
        {128, 1024, 1024},
        {128, 2560, 1024},
        {128, 1024, 2560},
        {32,  4096, 4096},
        {32,  2048, 4096},
        {256, 3072, 1024},
        {832, 3072, 1024},
    };
    for (int ci = 0; ci < 3; ci++) {
        uint32_t vals[6] = {cfgs[ci][0], cfgs[ci][1], cfgs[ci][2], cfgs[ci][3], cfgs[ci][4], 0};
        VkSpecializationMapEntry me[6]; for (int i=0;i<6;i++) me[i]=(VkSpecializationMapEntry){i,i*4,4};
        VkSpecializationInfo si = {6, me, sizeof(vals), vals};
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg = {.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,.requiredSubgroupSize=32};
        VkComputePipelineCreateInfo cci = {.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,.stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.pNext=&sg,.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,.stage=VK_SHADER_STAGE_COMPUTE_BIT,.module=sm,.pName="main",.pSpecializationInfo=&si},.layout=pl};
        VkPipeline pipe; CHECK_VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cci, NULL, &pipe));
        printf("=== Tile BM=%u BN=%u BK=%u ===\n", vals[0], vals[1], vals[2]);
        for (int si2 = 0; si2 < 8; si2++) {
            uint32_t M=shapes[si2][0], N=shapes[si2][1], K=shapes[si2][2];
            uint32_t pc[4] = {M,N,K,0};
            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi2 = {.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkBeginCommandBuffer(cmd, &bi2);
            vkCmdResetQueryPool(cmd, qp, 0, 2);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
            vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
            for (int r = 0; r < 20; r++) vkCmdDispatch(cmd, (N+vals[1]-1)/vals[1], (M+vals[0]-1)/vals[0], 1);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
            vkEndCommandBuffer(cmd);
            VkSubmitInfo sinfo = {.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cmd};
            vkResetFences(dev, 1, &fence); vkQueueSubmit(q, 1, &sinfo, fence); vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
            vkResetFences(dev, 1, &fence); vkQueueSubmit(q, 1, &sinfo, fence); vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
            uint64_t ts[2]; vkGetQueryPoolResults(dev, qp, 0, 2, 16, ts, 8, VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT);
            double ms = (double)(ts[1]-ts[0])*tsp*1e-6/20.0;
            double gf = 2.0*M*N*K*1e-9;
            double tflops = gf/(ms*1e-3);
            double bw = ((double)N*K*2.0 + (double)M*K*2.0 + (double)M*N*2.0)*1e-9/(ms*1e-3);
            printf("  %4u x %4u x %4u: %.3f ms | %.2f TFLOPS | %.1f GB/s (grid %ux%u=%u)\n",
                M, N, K, ms, tflops, bw, (N+vals[1]-1)/vals[1], (M+vals[0]-1)/vals[0], ((N+vals[1]-1)/vals[1])*((M+vals[0]-1)/vals[0]));
        }
        vkDestroyPipeline(dev, pipe, NULL);
    }
    return 0;
}
