// SteelTemple Universal Present-Stage Temporal Super Resolution & Streamline DLSS-G Bridge (vk_temporal.h).
// Enables genuine GPU-executing NVIDIA Streamline DLSS 4/4.5, Streamline DLSS-G (2x/3x/4x/6x MFG), AMD FSR 4.1.2 / 3.1.6,
// and Intel XeSS 2 on non-UE5 / non-NVN2-DLSS Switch 2 titles by computing GPU optical-flow motion vectors + depth at present.
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

typedef struct VkCtx VkCtx;

// Runs present-stage temporal SR (DLSS / FSR 4 / FSR 3.1 / XeSS 2) and/or Streamline DLSS-G tagging when no native
// engine NVN2 EvaluateDlss pass ran this frame. Returns 1 if it wrote the upscaled picture into dst (leaving dst in
// VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL), or 0 if the caller should run its normal spatial upscaler / blit.
int vk_temporal_present(VkCommandBuffer cb, VkImage src, VkImageLayout src_layout, VkFormat src_fmt,
                        const int src_rect[4], VkImage dst, const int dst_rect[4], uint32_t sw_w, uint32_t sw_h,
                        uint32_t frame_id, int menu_open);

void vk_temporal_shutdown(VkCtx *c);
