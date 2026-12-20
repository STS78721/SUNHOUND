// SteelTemple Native Pure-Vulkan Frame Warp (Reflex 2-style late camera reprojection, zero external DLLs).
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

typedef struct VkCtx VkCtx;

// 1 when TOTK_FRAMEWARP / NS2_FRAMEWARP is enabled (live via cfg_version).
int vk_framewarp_active(void);

// Applies late-latched camera reprojection to swapchain image `img` (currently in TRANSFER_DST_OPTIMAL,
// returns in TRANSFER_DST_OPTIMAL). Uses an internal ping-pong snapshot image so the swapchain image
// does not need STORAGE_BIT. Returns 1 if Frame Warp ran, 0 if bypassed.
int vk_framewarp_apply(VkCommandBuffer cb, VkImage img, VkFormat fmt, uint32_t w, uint32_t h,
                       uint64_t frame, uint32_t slot);

void vk_framewarp_release(void);
