// DLSS 5 Neural Rendering (NGX feature 18) over the temporal upscaler's output. NVIDIA's model library,
// nvngx_dlssnr.dll, is the player's own file beside the executable; nothing here ships or downloads it. Without the
// file, an NVIDIA GPU or a driver that knows the feature, everything below answers "no" and costs nothing.
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VkCtx VkCtx;
typedef struct p_eval_dlss_s p_eval_dlss;

typedef enum {
    DLSSNR_NO_FILE,       // no nvngx_dlssnr.dll beside the executable
    DLSSNR_NO_GPU,        // not an NVIDIA GPU, or its Vulkan driver lacks what the model needs
    DLSSNR_READY,         // can run; not asked to yet
    DLSSNR_RUNNING,
    DLSSNR_FAILED,        // the driver or the model refused; the log says why
} DlssNrState;
DlssNrState vk_dlssnr_state(void);

// Device creation (vk_device.c): appends the extensions the model needs when the file is there.
void vk_dlssnr_pre_device(uint32_t vendor, const VkExtensionProperties *avail, uint32_t n_avail, const char **ext,
                          uint32_t *n_ext, uint32_t cap);
// Device idle, before Streamline and the allocator go.
void vk_dlssnr_shutdown(VkCtx *c);

// Runs the model over p->out_color, which a temporal upscaler has just written in cb (vk_exec_xfer.c).
void vk_dlssnr_eval_nvn2(VkCommandBuffer cb, const p_eval_dlss *p, uint64_t fence);

#ifdef __cplusplus
}
#endif
