// SteelTemple NVIDIA Streamline 2.14.16 integration (DLSS 4/4.5 Super Resolution + DLSS-G 2x/3x/4x/6x MFG + Reflex/PCL).
// Starts only on Windows NVIDIA GPUs when sl.interposer.dll is beside the executable and DLSS or DLSS-G is requested.
// Degrades cleanly to zero overhead on AMD, Intel, Linux/Steam Deck, or when DLLs are absent.
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

typedef struct VkCtx VkCtx;
typedef struct p_eval_dlss_s p_eval_dlss;

// 1 when user requested NVIDIA DLSS upscaling or NVIDIA DLSS Frame Generation at start.
int vk_dlss_wanted(void);
int vk_dlss_sr_wanted(void);
int vk_dlssg_wanted(void);
// 1 when Streamline has initialized and is interposing Vulkan (Notebook §3.1: keep host_image_copy off).
int vk_dlss_interposing(void);

// Vulkan instance & device creation hooks (vk_device.c).
void vk_dlss_pre_instance(const VkExtensionProperties *avail, uint32_t n_avail, const char **ext, uint32_t *n_ext,
                          uint32_t cap);
void vk_dlss_pre_device(uint32_t vendor, const VkExtensionProperties *avail, uint32_t n_avail, const char **ext,
                        uint32_t *n_ext, uint32_t cap, uint32_t *extra_queues);
void vk_dlss_abort_pre_device(void);
void vk_dlss_post_device(VkInstance inst, VkPhysicalDevice phys, VkDevice dev, uint32_t gfx_family,
                         uint32_t gfx_queue_count);
void vk_dlss_shutdown(VkCtx *c);

// Streamline interposer device & instance proc lookup (for surface + swapchain when Streamline DLSS-G is active).
PFN_vkVoidFunction vk_dlss_proc(const char *name);
PFN_vkVoidFunction vk_dlss_instance_proc(VkInstance inst, const char *name);

// Runtime capability & status queries (for F1 menu, perf overlay, and Reflex/FG dispatch).
int vk_dlss_available(void);        // SL_SHIM_DLSS active on this GPU
int vk_dlssg_available(void);       // SL_SHIM_FG active on this GPU (RTX 40/50 + HAGS + plugins)
int vk_dlssg_reflex(void);          // SL_SHIM_REFLEX active (Streamline drives Reflex + PCL)
uint32_t vk_dlssg_max_mult(void);   // highest DLSS-G multiplier reported by GPU (e.g. 2, 4, 6), 0 if unavailable
uint32_t vk_dlssg_frames(void);     // generated frames per game frame (mult - 1), 0 when off/unavailable
uint32_t vk_dlssg_running(void);    // active DLSS-G multiplier currently engaged (2..6), or 0 when paused/off
uint32_t vk_dlssg_take_presented(void); // exact Streamline numFramesActuallyPresented since last overlay poll
uint32_t vk_dlssg_last_status(void);    // last slDLSSGGetState status flags

// Swapchain & present hooks (gfx_present.c).
void vk_dlssg_before_swapchain(void);
void vk_dlssg_on_blit(VkCommandBuffer cb, uint32_t sw_w, uint32_t sw_h, int menu_open);
void vk_dlssg_on_present(uint32_t sw_w, uint32_t sw_h, uint32_t num_back_buffers, int menu_open, uint32_t frame_id);
void vk_dlssg_post_present(void);
void vk_dlssg_take_inputs_wait(VkSemaphore *sem, uint64_t *val);

// Streamline Reflex & PCL passthrough (gfx_present.c / vk_backend.c).
void vk_dlss_reflex_frame_start(uint32_t frame_id);
void vk_dlss_pcl_marker(int marker, uint32_t frame_id);

// Engine-native NVN2 EvaluateDlss execution inside vk_exec_xfer.c (returns 1 if Streamline DLSS ran, 0 to fallback blit).
int vk_dlss_eval_nvn2(VkCommandBuffer cb, const p_eval_dlss *p, uint64_t fence);
// Tag UE5 depth + motion vectors for Streamline DLSS-G when another temporal upscaler (FSR 4 / FSR 3.1 / XeSS) ran SR.
int vk_dlss_tag_fg_nvn2(VkCommandBuffer cb, const p_eval_dlss *p, uint64_t fence);

// Universal present-stage hooks (vk_temporal.c) for non-UE5 / non-NVN2-DLSS titles.
int vk_dlss_nvn2_recent(void);
int vk_dlss_nvn2_for_frame(uint32_t frame_id);
int vk_dlss_eval_present(VkCommandBuffer cb, VkImage in_img, VkImageView in_v, VkFormat in_fmt, uint32_t in_w,
                         uint32_t in_h, VkImage out_img, VkImageView out_v, VkFormat out_fmt, uint32_t out_w,
                         uint32_t out_h, VkImage dep_img, VkImageView dep_v, VkImage mv_img, VkImageView mv_v,
                         int reset, int tag_fg, uint32_t frame_id);
int vk_dlss_tag_fg_present(VkCommandBuffer cb, VkImage dep_img, VkImageView dep_v, VkImage mv_img, VkImageView mv_v,
                           uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h, int reset, uint32_t frame_id);
