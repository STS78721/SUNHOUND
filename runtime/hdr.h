// Native HDR10 output: the settings, the PQ / Rec. 2020 colour maths the host's own drawing needs, and the hand-over
// between the engine (which renders and tone maps for the display's peak itself) and the presenter (which owns the
// swapchain). The game's picture is never converted from SDR: with HDR on, the engine's own tone mapper writes
// ST 2084 values into a 10-bit back buffer and the presenter shows those values in an HDR10 swapchain.
#pragma once
#include <stdint.h>

#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

// The settings (NS2_HDR*), clamped to what the menu offers.
typedef struct {
    int on;           // NS2_HDR
    int peak;         // NS2_HDR_PEAK: the display's peak luminance, cd/m2
    int paper;        // NS2_HDR_PAPER_WHITE: diffuse white of the 3D scene, cd/m2
    int ui;           // NS2_HDR_UI_BRIGHTNESS: white of the game's interface and of our menu, cd/m2
} HdrSettings;
void hdr_settings(HdrSettings *s);

int hdr_supported(void);          // the running game has an HDR output path we can drive (GAME_QUIRK_UE5_HDR)
// The presenter's answer to "can this window show HDR10": -1 not known yet, 0 no, 1 yes. The engine follows it.
void hdr_set_display(int ok);
int hdr_display(void);
int hdr_active(void);             // wanted, supported and displayable: what the engine is told

// Whether a presented image of this format holds ST 2084 values. The game's SDR back buffers have 8 bits a channel.
int hdr_is_pq_format(VkFormat f);

// The presenter says whether the frame it records holds ST 2084 values; the scalers ask how far their sharpening may go:
// the ST 2084 value of the player's peak, 1 for an SDR frame. Present lock held.
void hdr_set_frame(int pq);
int hdr_frame_is_pq(void);
float hdr_frame_limit(void);

// ImGui vertex colour (sRGB, IM_COL32 order) to the ST 2084 / Rec. 2020 value of the same colour with white at nits.
uint32_t hdr_encode_ui(uint32_t rgba, float nits);
// n pixels of an HDR10 image (A2B10G10R10 or A2R10G10B10) as sRGB RGBA8 for screenshots, with paper at full white.
// Returns the brightest channel of the pixels in cd/m2.
float hdr_to_srgb8(const uint32_t *src, VkFormat f, uint8_t *rgba, uint64_t n, float paper);

#ifdef __cplusplus
}
#endif
