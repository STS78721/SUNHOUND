// SteelTemple AMD Native Vulkan FSR Frame Generation (FidelityFX SDK 2.4.0: FSR 4.0.2 ML FG / FSR 3.1.x FG).
// Dynamically loads amd_fidelityfx_loader_vk.dll + amd_fidelityfx_framegeneration_vk.dll at runtime on Windows
// (zero link-time DLL dependencies; clean no-op stubs on non-Windows until AMD ships native Linux FG .so).
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VkCtx VkCtx;
typedef struct p_eval_dlss_s p_eval_dlss;

// 1 when AMD FSR FG runtime DLLs are present and a compatible FG provider is available for the active Vulkan GPU.
int vk_fsr_fg_available(void);

// 1 when FG_MODE selects AMD native FSR Frame Generation ("fsr3_fg", "fsr4_fg", or "fsr_fg").
int vk_fsr_fg_wanted(void);

// 1 when the active swapchain is currently owned by AMD FidelityFX FrameInterpolationSwapChainVK.
int vk_fsr_fg_active(void);

// Active AMD FSR FG provider version string (e.g. "3.1.7", "4.0.2"), or "" when inactive.
const char *vk_fsr_fg_version_str(void);

// Total interpolated frames generated/presented by AMD FSR FG on the current swapchain (for F1 menu & perf overlay).
uint64_t vk_fsr_fg_generated_frames(void);

// Device-init hook (does not load DLLs unless vk_fsr_fg_wanted() is true; live toggles load lazily on demand).
void vk_fsr_fg_post_device(VkPhysicalDevice phys, VkDevice dev);

// Creates an AMD FidelityFX Frame Generation swapchain + FG context and populates out_imgs / out_img_count.
// Caller must destroy any previous non-FFX swapchain first so *io_sc is VK_NULL_HANDLE on entry.
// Returns 1 on success (leaving *io_sc set to the FFX swapchain handle), 0 on failure (caller falls back to normal swapchain).
int vk_fsr_fg_create_swapchain(const VkCtx *c, const VkSwapchainCreateInfoKHR *ci, VkSwapchainKHR *io_sc,
                               uint32_t *out_img_count, VkImage *out_imgs, uint32_t max_imgs);

// Waits for pending presents, disables FG, destroys FG + swapchain contexts, and destroys the FFX swapchain handle.
void vk_fsr_fg_destroy_swapchain(const VkCtx *c, VkSwapchainKHR sc);

// Replacement for vkAcquireNextImageKHR on an active FFX swapchain.
VkResult vk_fsr_fg_acquire_next_image(VkDevice dev, VkSwapchainKHR sc, uint64_t timeout, VkSemaphore sem,
                                      VkFence fence, uint32_t *idx);

// Captures deterministic NVN2 engine depth + motion vectors (Tier 1 Hybrid FG) during main-scene EvaluateDlss so AMD
// FSR-FG bypasses present-stage optical flow completely and uses exact engine geometry data.
void vk_fsr_fg_capture_nvn2(VkCommandBuffer cb, const p_eval_dlss *p, int depth_inverted);

// Commits the pending Tier 1 NVN2 capture to `frame` strictly AFTER frame's render command buffer has been submitted
// to gfx_queue and BEFORE PresentJob(frame) is handed to the present thread (prevents cross-thread frame races).
void vk_fsr_fg_commit_frame(uint64_t frame);

// Records present-stage optical-flow RG16F motion vectors + D32F depth proxy (or consumes Tier 1 NVN2 engine data
// committed for exact `frame` with 2D HUD protection), snapshots pre-ImGui HUDLessColor when `has_overlay` is set,
// pauses generation cleanly while `menu_open` is set, configures FG for frameID, and dispatches
// ffxDispatchDescFrameGenerationPrepareV2 into cb BEFORE vkQueueSubmit2. dst_rect is {x, y, w, h} of the game viewport.
// present_color enters and leaves in color_layout. Returns 1 on success, 0 on failure.
int vk_fsr_fg_record_prepare(const VkCtx *c, VkCommandBuffer cb, VkImage present_color, VkImageLayout color_layout,
                             VkFormat present_fmt, uint32_t w, uint32_t h, const int dst_rect[4], uint64_t frame,
                             int has_overlay, int menu_open, float dt_ms, int reset);

// Replacement for vkQueuePresentKHR on an active FFX swapchain (must be called WITHOUT holding vk_queue_lock).
VkResult vk_fsr_fg_queue_present(VkQueue queue, const VkPresentInfoKHR *pi);

// Releases all internal GPU pipelines/images and tears down any remaining active swapchain before device destruction.
void vk_fsr_fg_release(void);

#ifdef __cplusplus
}
#endif
