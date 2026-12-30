#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

int main(void) {
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkInstance inst;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) { printf("no inst\n"); return 1; }
    uint32_t nd = 0;
    vkEnumeratePhysicalDevices(inst, &nd, NULL);
    VkPhysicalDevice *devs = calloc(nd, sizeof(*devs));
    vkEnumeratePhysicalDevices(inst, &nd, devs);
    for (uint32_t i = 0; i < nd; i++) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(devs[i], &props);
        printf("dev[%u]: %s api=%u.%u.%u type=%u\n", i, props.deviceName,
            VK_API_VERSION_MAJOR(props.apiVersion),
            VK_API_VERSION_MINOR(props.apiVersion),
            VK_API_VERSION_PATCH(props.apiVersion),
            props.deviceType);
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(devs[i], NULL, &ne, NULL);
        VkExtensionProperties *exts = calloc(ne, sizeof(*exts));
        vkEnumerateDeviceExtensionProperties(devs[i], NULL, &ne, exts);
        int has_coop = 0, has_fp16 = 0, has_16bit = 0, has_bda = 0, has_sub = 0;
        for (uint32_t j = 0; j < ne; j++) {
            if (!strcmp(exts[j].extensionName, "VK_KHR_cooperative_matrix")) has_coop = 1;
            if (!strcmp(exts[j].extensionName, "VK_KHR_shader_float16_int8")) has_fp16 = 1;
            if (!strcmp(exts[j].extensionName, "VK_KHR_16bit_storage")) has_16bit = 1;
            if (!strcmp(exts[j].extensionName, "VK_KHR_buffer_device_address")) has_bda = 1;
            if (!strcmp(exts[j].extensionName, "VK_EXT_subgroup_size_control")) has_sub = 1;
        }
        printf("  exts: coop_mat=%d fp16_int8=%d 16bit_storage=%d bda=%d sub_ctrl=%d\n",
            has_coop, has_fp16, has_16bit, has_bda, has_sub);
        VkPhysicalDeviceSubgroupProperties sg = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceSubgroupSizeControlProperties sgc = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
        sg.pNext = &sgc;
        VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &sg};
        vkGetPhysicalDeviceProperties2(devs[i], &p2);
        printf("  subgroup: size=%u min=%u max=%u\n", sg.subgroupSize, sgc.minSubgroupSize, sgc.maxSubgroupSize);
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(devs[i], &mp);
        for (uint32_t h = 0; h < mp.memoryHeapCount; h++)
            printf("  heap[%u]: %.2f GiB flags=0x%x\n", h, mp.memoryHeaps[h].size / (1024.0*1024*1024), mp.memoryHeaps[h].flags);
        for (uint32_t m = 0; m < mp.memoryTypeCount; m++)
            printf("  memType[%u]: heap=%u flags=0x%x\n", m, mp.memoryTypes[m].heapIndex, mp.memoryTypes[m].propertyFlags);
        printf("  maxSharedMem=%u maxComputeWGInvoc=%u tsPeriod=%.3f ns\n",
            props.limits.maxComputeSharedMemorySize, props.limits.maxComputeWorkGroupInvocations, props.limits.timestampPeriod);
        if (has_coop) {
            PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR fn =
                (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
            if (fn) {
                uint32_t nc = 0;
                fn(devs[i], &nc, NULL);
                VkCooperativeMatrixPropertiesKHR *cp = calloc(nc, sizeof(*cp));
                for (uint32_t k = 0; k < nc; k++) cp[k].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                fn(devs[i], &nc, cp);
                printf("  coop_mat count=%u:\n", nc);
                for (uint32_t k = 0; k < nc; k++) {
                    if (cp[k].MSize == 16 && cp[k].NSize == 16 && cp[k].KSize == 16)
                        printf("    %ux%ux%u A=%u B=%u C=%u R=%u scope=%u\n",
                            cp[k].MSize, cp[k].NSize, cp[k].KSize, cp[k].AType, cp[k].BType, cp[k].CType, cp[k].ResultType, cp[k].scope);
                }
                free(cp);
            }
        }
        free(exts);
    }
    free(devs);
    vkDestroyInstance(inst, NULL);
    return 0;
}
