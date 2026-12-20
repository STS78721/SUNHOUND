// LeiaSR displays (Acer SpatialLabs, Samsung Odyssey 3D and others): glasses-free 3D. The display maker's runtime
// follows the viewer's eyes and interleaves ("weaves") the two pictures for the lens in front of the panel.
#pragma once
#ifdef __cplusplus
extern "C" {
#endif
#include "vk.h"

typedef enum {
    LEIA_IDLE,         // not asked for yet
    LEIA_READY,
    LEIA_NO_RUNTIME,   // the display maker's software is not installed, or is of an unknown version
    LEIA_NO_SERVICE,   // its service does not answer
    LEIA_NO_DISPLAY,   // it runs, but finds no 3D display
    LEIA_NO_INTEROP,   // the picture cannot be shared with Direct3D 11
} LeiaState;
LeiaState leia_state(void);
int leia_flat(void);   // ready, but the window is covered or not on the 3D display: the picture is shown in 2D

// Presenter thread. leia_begin loads the runtime on its first call and makes the shared pictures for a window of this
// size; 0 when weaving is not possible. leia_end switches the lens back to 2D. leia_release also frees the pictures; the
// GPU must be idle.
int leia_begin(VkCtx *c, void *hwnd, uint32_t w, uint32_t h, int hdr);
void leia_end(void);
void leia_release(VkCtx *c);

// For each frame: leia_record_in copies the side-by-side picture out of img (TRANSFER_SRC) at the end of a command
// buffer, which is submitted to signal *sem at *signal. leia_weave then queues the weaving; the next command buffer waits
// for *sem_out at *wait and starts with leia_record_out, which copies the result into img (TRANSFER_DST).
void leia_record_in(VkCommandBuffer cb, VkImage img, VkSemaphore *sem, uint64_t *signal);
void leia_weave(VkSemaphore *sem_out, uint64_t *wait);
void leia_record_out(VkCommandBuffer cb, VkImage img);

#ifdef __cplusplus
}
#endif
