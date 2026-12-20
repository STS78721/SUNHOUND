// Intel XeSS Frame Generation (XeSS-FG / MFG, libxess_fg.dll) & Intel Xe Low Latency (XeLL, libxell.dll)
// via a lightweight Windows Vulkan -> DX12 interop bridge (zero link-time D3D12/DXGI/Intel SDK dependencies).
// Clean no-op stubs on Linux/macOS. Title-agnostic.
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VkCtx VkCtx;

// ---- Part A: Intel Xe Low Latency (XeLL, libxell.dll) ----
// Standalone XeLL works alongside normal Vulkan presentation (never touches VkSwapchainKHR) and is also
// auto-engaged whenever XeSS-FG is active.
int vk_xell_available(void);
int vk_xell_active(void);
const char *vk_xell_version_str(void);
void vk_xell_update(const VkCtx *c, int enable, uint32_t min_interval_us);
void vk_xell_sleep(uint32_t frame_id);
// marker_type maps 0..6 to XELL_SIMULATION_START..XELL_INPUT_SAMPLE.
void vk_xell_marker(uint32_t frame_id, int marker_type);

// ---- Part B: Intel XeSS-FG / MFG (libxess_fg.dll) Vulkan -> DX12 Swapchain Interop Bridge ----
int vk_xefg_wanted(void);
int vk_xefg_available(void);
int vk_xefg_active(void);
int vk_xefg_active_multiplier(void);
uint32_t vk_xefg_max_interpolations(void);
const char *vk_xefg_version_str(void);
uint64_t vk_xefg_generated_frames(void);
VkFormat vk_xefg_format(void);

// Ensures DXGI/XeSS-FG swapchain & shared Vulkan<->DX12 resources exist for (hwnd, w, h).
// Caller MUST destroy any active VkSwapchainKHR on hwnd first.
// Returns 1 on success, 0 on failure (logged once, cleaned up cleanly for immediate Vulkan swapchain fallback).
int vk_xefg_ensure(const VkCtx *c, void *hwnd, uint32_t w, uint32_t h, int mult, int vsync_fifo);

// Live multiplier update (clamped to [2, maxSupportedInterpolations + 1]) without swapchain recreation.
void vk_xefg_set_mult(int mult);

// Acquires the next shared color image slot and monotonic timeline semaphore sync values for Vulkan present recording.
// Vulkan waits on (wait_sem, wait_val) when wait_val > 0, and signals (sig_sem, sig_val).
int vk_xefg_begin_frame(const VkCtx *c, uint32_t *out_slot, VkImage *out_img, VkImageView *out_view,
                        VkSemaphore *out_wait_sem, uint64_t *out_wait_val,
                        VkSemaphore *out_sig_sem, uint64_t *out_sig_val, int *out_was_released);

// Computes present-stage GPU optical-flow RG16F motion vectors (temporal_mv.comp) into shared mv[slot] and clears
// shared depth proxy once, leaving dst in VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL.
void vk_xefg_record_mv(VkCommandBuffer cb, const VkCtx *c, VkImage dst, VkImageLayout dst_layout,
                       VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_write,
                       uint32_t slot, uint32_t w, uint32_t h, int *out_reset);

// Releases shared color image dst to VK_QUEUE_FAMILY_EXTERNAL in VK_IMAGE_LAYOUT_GENERAL before signaling shared_sem.
void vk_xefg_record_release(VkCommandBuffer cb, const VkCtx *c, VkImage dst, VkImageLayout dst_layout,
                            VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_write, uint32_t slot);

// Runs the DX12 GPU-waited copy + XeSS-FG resource/constant tagging + IDXGISwapChain3::Present + fence signal.
// Returns 1 on success, 0 if swapchain needs rebuild or fell back.
int vk_xefg_present(const VkCtx *c, uint32_t slot, uint64_t vk_sig_val, uint32_t frame_id,
                    float dt_ms, int reset, int vsync_fifo);

// Destroys DXGI/XeSS-FG swapchain and shared interop resources (keeping XeLL + D3D12 device alive for live toggle).
void vk_xefg_destroy_swapchain(const VkCtx *c);

// Full teardown before VkDevice destruction (destroys swapchain, XeLL context, D3D12 device, DXGI factory).
void vk_xefg_shutdown(const VkCtx *c);

#ifdef __cplusplus
}
#endif
