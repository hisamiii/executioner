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
    return UINT32_MAX;
}

static VkShaderModule load_spv(VkDevice d, const char *p) {
    FILE *f = fopen(p, "rb"); fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *c = malloc(sz); size_t r = fread(c, 1, sz, f); (void)r; fclose(f);
    VkShaderModuleCreateInfo ci = {.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,.codeSize=sz,.pCode=c};
    VkShaderModule m; CHECK_VK(vkCreateShaderModule(d, &ci, NULL, &m)); free(c); return m;
}

int main(void) {
    VkApplicationInfo app = {.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,.apiVersion=VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici = {.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&app};
    VkInstance inst; CHECK_VK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t nd = 1; VkPhysicalDevice phys; CHECK_VK(vkEnumeratePhysicalDevices(inst, &nd, &phys));
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(phys, &props);
    float tsp = props.limits.timestampPeriod;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,.queueFamilyIndex=0,.queueCount=1,.pQueuePriorities=&prio};
    const char *exts[] = {"VK_KHR_cooperative_matrix","VK_KHR_shader_float16_int8","VK_KHR_16bit_storage","VK_EXT_subgroup_size_control"};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,.cooperativeMatrix=VK_TRUE};
    VkPhysicalDeviceSubgroupSizeControlFeatures sgf = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,.pNext=&cmf,.subgroupSizeControl=VK_TRUE,.computeFullSubgroups=VK_TRUE};
    VkPhysicalDeviceShaderFloat16Int8Features f16f = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,.pNext=&sgf,.shaderFloat16=VK_TRUE};
    VkPhysicalDevice16BitStorageFeatures s16f = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,.pNext=&f16f,.storageBuffer16BitAccess=VK_TRUE};
    VkPhysicalDeviceFeatures2 f2 = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,.pNext=&s16f};
    VkDeviceCreateInfo dci = {.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,.pNext=&f2,.queueCreateInfoCount=1,.pQueueCreateInfos=&qci,.enabledExtensionCount=4,.ppEnabledExtensionNames=exts};
    VkDevice dev; CHECK_VK(vkCreateDevice(phys, &dci, NULL, &dev));
    VkQueue q; vkGetDeviceQueue(dev, 0, 0, &q);

    // 400 MB cold streaming buffer!
    VkDeviceSize sz = 400u * 1024 * 1024;
    VkDescriptorSetLayoutBinding bs[6];
    for (int i = 0; i < 6; i++) bs[i] = (VkDescriptorSetLayoutBinding){.binding=i,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=1,.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayout dsl; CHECK_VK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,.bindingCount=6,.pBindings=bs}, NULL, &dsl));
    VkPushConstantRange pcr = {.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT,.size=16};
    VkPipelineLayout pl; CHECK_VK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,.setLayoutCount=1,.pSetLayouts=&dsl,.pushConstantRangeCount=1,.pPushConstantRanges=&pcr}, NULL, &pl));
    VkShaderModule sm = load_spv(dev, "<scratch>/helix-desktop/runtime/shaders/gemm_coop.spv");
    VkCommandPool cp; CHECK_VK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,.queueFamilyIndex=0}, NULL, &cp));
    VkCommandBuffer cmd; CHECK_VK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,.commandPool=cp,.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,.commandBufferCount=1}, &cmd));
    VkFence fence; CHECK_VK(vkCreateFence(dev, &(VkFenceCreateInfo){.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}, NULL, &fence));
    VkQueryPool qp; CHECK_VK(vkCreateQueryPool(dev, &(VkQueryPoolCreateInfo){.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,.queryType=VK_QUERY_TYPE_TIMESTAMP,.queryCount=2}, NULL, &qp));
    VkDescriptorPool dp; CHECK_VK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,.maxSets=64,.poolSizeCount=1,.pPoolSizes=&(VkDescriptorPoolSize){VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,512}}, NULL, &dp));

    // Also compile a pure bandwidth read shader inline via disk
    VkShaderModule sm_bw = load_spv(dev, "<scratch>/helix-desktop/runtime/shaders/bw_read.spv");
    VkDescriptorSetLayout dsl_bw; CHECK_VK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,.bindingCount=2,.pBindings=bs}, NULL, &dsl_bw));
    VkPipelineLayout pl_bw; CHECK_VK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,.setLayoutCount=1,.pSetLayouts=&dsl_bw,.pushConstantRangeCount=1,.pPushConstantRanges=&(VkPushConstantRange){VK_SHADER_STAGE_COMPUTE_BIT,0,4}}, NULL, &pl_bw));
    VkPipeline p_bw; CHECK_VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &(VkComputePipelineCreateInfo){.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,.stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_COMPUTE_BIT,.module=sm_bw,.pName="main"},.layout=pl_bw}, NULL, &p_bw));

    VkMemoryPropertyFlags mflags[] = {
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    };
    const char *mnames[] = {"DEVICE_LOCAL_ONLY (memType0)", "DEVICE_LOCAL|HOST_VIS|COH (memType3)"};
    for (int mi = 0; mi < 2; mi++) {
        VkBuffer buf; CHECK_VK(vkCreateBuffer(dev, &(VkBufferCreateInfo){.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.size=sz,.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,.sharingMode=VK_SHARING_MODE_EXCLUSIVE}, NULL, &buf));
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, buf, &mr);
        uint32_t mt = find_mem(phys, mr.memoryTypeBits, mflags[mi]);
        VkDeviceMemory mem; CHECK_VK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.allocationSize=mr.size,.memoryTypeIndex=mt}, NULL, &mem));
        CHECK_VK(vkBindBufferMemory(dev, buf, mem, 0));

        VkDescriptorSet ds_bw; CHECK_VK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,.descriptorPool=dp,.descriptorSetCount=1,.pSetLayouts=&dsl_bw}, &ds_bw));
        VkDescriptorBufferInfo bbi[2] = {{buf, 0, sz}, {buf, 0, 4096}};
        VkWriteDescriptorSet ww[2] = {
            {.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=ds_bw,.dstBinding=0,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&bbi[0]},
            {.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=ds_bw,.dstBinding=1,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&bbi[1]},
        };
        vkUpdateDescriptorSets(dev, 2, ww, 0, NULL);
        uint32_t nvec = (uint32_t)(sz / 16);
        vkResetCommandBuffer(cmd, 0);
        vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO});
        vkCmdResetQueryPool(cmd, qp, 0, 2);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_bw);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_bw, 0, 1, &ds_bw, 0, NULL);
        vkCmdPushConstants(cmd, pl_bw, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &nvec);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        vkCmdDispatch(cmd, nvec / 256, 1, 1);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        vkEndCommandBuffer(cmd);
        vkResetFences(dev, 1, &fence);
        vkQueueSubmit(q, 1, &(VkSubmitInfo){.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cmd}, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        vkResetFences(dev, 1, &fence);
        vkQueueSubmit(q, 1, &(VkSubmitInfo){.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cmd}, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        uint64_t ts[2]; vkGetQueryPoolResults(dev, qp, 0, 2, 16, ts, 8, VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT);
        double ms = (double)(ts[1]-ts[0])*tsp*1e-6;
        printf("[%s mt=%u] pure 400 MiB read: %.3f ms = %.1f GB/s\n", mnames[mi], mt, ms, (double)sz*1e-9/(ms*1e-3));

        // Now test cold GEMM streaming 32 slices of (32 x 4096 x 4096) or (128 x 2560 x 1024)
        uint32_t vals[6] = {64, 64, 32, 2, 2, 0};
        VkSpecializationMapEntry me[6]; for (int i=0;i<6;i++) me[i]=(VkSpecializationMapEntry){i,i*4,4};
        VkSpecializationInfo si = {6, me, sizeof(vals), vals};
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg = {.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,.requiredSubgroupSize=32};
        VkPipeline pg; CHECK_VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &(VkComputePipelineCreateInfo){.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,.stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.pNext=&sg,.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,.stage=VK_SHADER_STAGE_COMPUTE_BIT,.module=sm,.pName="main",.pSpecializationInfo=&si},.layout=pl}, NULL, &pg));
        // 32 distinct weight slices of 10 MB = 320 MB cold!
        VkDescriptorSet dss[32];
        for (int k = 0; k < 32; k++) {
            CHECK_VK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,.descriptorPool=dp,.descriptorSetCount=1,.pSetLayouts=&dsl}, &dss[k]));
            VkDeviceSize woff = (VkDeviceSize)k * 10u * 1024 * 1024;
            VkDescriptorBufferInfo dbis[6] = {{buf,0,16*1024*1024},{buf,woff,10*1024*1024},{buf,0,4096},{buf,0,4096},{buf,16*1024*1024,16*1024*1024},{buf,0,4096}};
            VkWriteDescriptorSet ws[6];
            for (int i=0;i<6;i++) ws[i]=(VkWriteDescriptorSet){.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=dss[k],.dstBinding=i,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&dbis[i]};
            vkUpdateDescriptorSets(dev, 6, ws, 0, NULL);
        }
        uint32_t pc[4] = {128, 2560, 1024, 0};
        vkResetCommandBuffer(cmd, 0);
        vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO});
        vkCmdResetQueryPool(cmd, qp, 0, 2);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pg);
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        for (int k = 0; k < 32; k++) {
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dss[k], 0, NULL);
            vkCmdDispatch(cmd, 2560/64, 128/64, 1);
            VkMemoryBarrier mb = {.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT,.dstAccessMask=VK_ACCESS_SHADER_READ_BIT};
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        }
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        vkEndCommandBuffer(cmd);
        vkResetFences(dev, 1, &fence);
        vkQueueSubmit(q, 1, &(VkSubmitInfo){.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cmd}, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        vkGetQueryPoolResults(dev, qp, 0, 2, 16, ts, 8, VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT);
        ms = (double)(ts[1]-ts[0])*tsp*1e-6;
        double wbytes = 32.0 * 2560.0 * 1024.0 * 2.0;
        printf("[%s mt=%u] cold 32x(128x2560x1024) w=167.8MB: %.3f ms (eff %.1f GB/s)\n", mnames[mi], mt, ms, wbytes*1e-9/(ms*1e-3));
        vkResetDescriptorPool(dev, dp, 0);
        vkDestroyPipeline(dev, pg, NULL);
        vkDestroyBuffer(dev, buf, NULL);
        vkFreeMemory(dev, mem, NULL);
    }
    return 0;
}
