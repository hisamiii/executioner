#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>

// Include vision_vk internals by copying? No, simpler: add a tiny timestamped copy via sed/python or just measure inside vision_vk.c?
// Actually let's check via environment variable VISION_PROFILE=1 or a helper file!
