// SteelTemple Intel XeSS 2 (libxess.dll 2.0.2+) Vulkan Super Resolution integration.
// Works on Intel Arc (XMX), NVIDIA RTX/GTX (DP4a), and AMD Radeon (DP4a) on Windows.
// Compiles cleanly to a zero-overhead stub on Linux (Intel publishes no Linux XeSS binary).
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VkCtx VkCtx;
typedef struct p_eval_dlss_s p_eval_dlss;

int vk_xess_wanted(void);
int vk_xess_available(void);
const char *vk_xess_version_str(void); // e.g. "2.0.2" or ""

// Vulkan instance & device creation hooks (vk_device.c).
void vk_xess_pre_instance(const VkExtensionProperties *avail, uint32_t n_avail, const char **ext, uint32_t *n_ext,
                          uint32_t cap, uint32_t api_version);
void vk_xess_pre_device(VkInstance inst, VkPhysicalDevice phys, const VkExtensionProperties *avail, uint32_t n_avail,
                        const char **ext, uint32_t *n_ext, uint32_t cap);
void vk_xess_device_features(VkInstance inst, VkPhysicalDevice phys, void **first_pnext);
void vk_xess_post_device(VkInstance inst, VkPhysicalDevice phys, VkDevice dev);
void vk_xess_shutdown(VkCtx *c);

// Engine-native NVN2 EvaluateDlss execution inside vk_exec_xfer.c (returns 1 if XeSS ran, 0 to fallback blit).
int vk_xess_eval_nvn2(VkCommandBuffer cb, const p_eval_dlss *p, uint64_t fence);

// Universal present-stage hook (vk_temporal.c) for non-UE5 / non-NVN2-DLSS titles.
int vk_xess_nvn2_recent(void);
int vk_xess_eval_present(VkCommandBuffer cb, VkImage in_img, VkImageView in_v, VkFormat in_fmt, uint32_t in_w,
                         uint32_t in_h, VkImage out_img, VkImageView out_v, VkFormat out_fmt, uint32_t out_w,
                         uint32_t out_h, VkImage dep_img, VkImageView dep_v, VkImage mv_img, VkImageView mv_v,
                         int reset, uint32_t frame_id);

#ifdef __cplusplus
}
#endif
