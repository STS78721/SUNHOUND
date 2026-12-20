// SteelTemple AMD FidelityFX Super Resolution 4.1.2 & 3.1.6 Vulkan integration (Windows + Linux / Steam Deck).
// Uses AMD FidelityFX SDK 2.4.0 (amd_fidelityfx_loader_vk.dll + amd_fidelityfx_upscaler_vk.dll on Windows;
// native amd_fidelityfx_upscaler_vk.so or libffx_vk_linux.so + SDK 2.4.0 DLLs on Linux / Steam Deck).
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VkCtx VkCtx;
typedef struct p_eval_dlss_s p_eval_dlss;

// 1 when NS2_UPSCALER is "fsr4" or "fsr3".
int vk_fsr4_wanted(void);
int vk_fsr4_is_fsr3_mode(void);

// Optional Vulkan device extensions & features needed by FSR 4.1.2 (compute shader derivatives, cooperative matrix, coherent memory).
void vk_fsr4_pre_device(const VkExtensionProperties *avail, uint32_t n_avail, const char **ext, uint32_t *n_ext, uint32_t cap);
void vk_fsr4_post_device(VkPhysicalDevice phys, VkDevice dev);
void vk_fsr4_shutdown(VkCtx *c);

// Runtime status for F1 menu & performance overlay.
int vk_fsr4_available(void);
int vk_fsr4_is_lite_standin(void);
const char *vk_fsr4_version_str(void); // e.g. "4.1.2", "4.1.2 Lite", "3.1.6", or ""

// Engine-native NVN2 EvaluateDlss execution inside vk_exec_xfer.c (returns 1 if FSR 4/3.1 ran, 0 to fallback blit).
int vk_fsr4_eval_nvn2(VkCommandBuffer cb, const p_eval_dlss *p, uint64_t fence);

// Universal present-stage hook (vk_temporal.c) for non-UE5 / non-NVN2-DLSS titles.
int vk_fsr4_nvn2_recent(void);
int vk_fsr4_eval_present(VkCommandBuffer cb, VkImage in_img, VkFormat in_fmt, uint32_t in_w, uint32_t in_h,
                         VkImage out_img, VkFormat out_fmt, uint32_t out_w, uint32_t out_h, VkImage dep_img,
                         VkImage mv_img, int reset, uint32_t frame_id);

#ifdef __cplusplus
}
#endif
