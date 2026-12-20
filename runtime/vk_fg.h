// Real GPU Compute Optical-Flow Frame Generation (vk_fg.c, fg_interp_spv.h).
#pragma once
#include <stdint.h>
#include "vk.h"

// Called on the present path (gfx_present.c, g_pl held):
// Captures the rendered game picture (after blit/FSR/grade, before ImGui overlay) into the 4-slot FG history ring.
// Writes the previous and current ring slot indices into out_prev / out_cur when non-NULL.
// Returns 1 when both prev and cur frames are valid so intermediate interpolated frames can be generated.
int vk_fg_capture_record(VkCommandBuffer cb, VkImage src_swap_img, VkImageLayout src_layout, VkFormat sc_fmt, uint32_t w, uint32_t h,
                         int *out_prev, int *out_cur);

// Records an optical-flow interpolated frame at fractional time alpha in (0, 1) from prev_slot -> cur_slot into
// dst_swap_img (expected in TRANSFER_DST_OPTIMAL, left in TRANSFER_DST_OPTIMAL). Pass < 0 for slots to use the latest
// pair. Returns 1 on success.
int vk_fg_interp_record(VkCommandBuffer cb, float alpha, int prev_slot, int cur_slot, VkImage dst_swap_img,
                        uint32_t w, uint32_t h);

// Non-black fallback: blits the captured real frame cur_slot (or latest if < 0) into dst_swap_img if available.
int vk_fg_blit_cur_record(VkCommandBuffer cb, int cur_slot, VkImage dst_swap_img, uint32_t w, uint32_t h);

// Returns 1 when FG has >=2 valid frames matching w x h (or any size when w == 0) ready for interpolation.
int vk_fg_can_interp(uint32_t w, uint32_t h);

// Resets history validity (e.g. on swapchain rebuild, teleport/scene cut, or mode toggle).
void vk_fg_reset_history(void);

// Releases all GPU resources (called in gfx_window_release_vk).
void vk_fg_release(void);

// Telemetry: total GPU-interpolated frames generated & presented this session.
uint64_t vk_fg_generated_frames(void);
uint32_t vk_fg_take_generated(void);
void vk_fg_note_generated(void);
