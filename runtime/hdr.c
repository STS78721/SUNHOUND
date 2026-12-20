// Native HDR10 output (hdr.h): settings, colour maths and the Unreal Engine 5 side.
//
// The game ships the engine's complete HDR output path (ACES output transforms to ST 2084 at any peak, a separate
// interface target composited at its own luminance), but the console RHI never reports a display that can show it. These
// of its functions are wrapped:
//   FSlateRHIRenderer::ConditionalResizeViewport (f_7001adcf00) runs before each drawn frame and makes the back buffer
//   again when HDR was switched. The wrapper first hands over the settings: the RHI's "HDR supported" flag, the back
//   buffer format and the r.HDR.* console variables.
//   UGameUserSettings::GetCurrentHDRDisplayNits (f_70026d517c) is what UpdateHDR (f_7002d41a30, run after console
//   variables changed) takes the display's peak from. Its result is the player's peak.
//   The FRHITexture constructor (f_70010db580): the console RHI makes its window textures 8-bit whatever format the
//   engine asked for; with HDR on they get the 10 bits ST 2084 needs.
// Everything else is the engine's own code.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "game_profile.h"
#include "hdr.h"
#include "host.h"
#include "nvn_api.h"
#include "platform/platform.h"

// ---- settings
static int clamped(const char *key, int lo, int hi) {
    int v = cfg_int(key);
    return v < lo ? lo : v > hi ? hi : v;
}

void hdr_settings(HdrSettings *s) {
    s->on = !strcmp(cfg_value("NS2_HDR"), "on");
    s->peak = clamped("NS2_HDR_PEAK", 400, 10000);
    s->paper = clamped("NS2_HDR_PAPER_WHITE", 80, 500);
    s->ui = clamped("NS2_HDR_UI_BRIGHTNESS", 80, 500);
}

static int g_display = -1;

int hdr_supported(void) { return game_profile_has(GAME_QUIRK_UE5_HDR); }
void hdr_set_display(int ok) {
    if (__atomic_exchange_n(&g_display, ok, __ATOMIC_ACQ_REL) != ok && hdr_supported())
        rt_log("hdr: the window's display %s", ok ? "takes an HDR10 (ST 2084) swapchain"
                                                  : "offers no HDR10 swapchain (is HDR on in the system's display settings?)");
}
int hdr_display(void) { return __atomic_load_n(&g_display, __ATOMIC_ACQUIRE); }
int hdr_active(void) { return hdr_supported() && hdr_display() > 0 && !strcmp(cfg_value("NS2_HDR"), "on"); }

int hdr_is_pq_format(VkFormat f) {
    return hdr_supported() && (f == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || f == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
}

// ---- colour: SMPTE ST 2084, and Rec. 709 <-> Rec. 2020 primaries (ITU-R BT.2087)
static float pq_encode(float nits) {
    float y = powf(fmaxf(nits, 0.0f) / 10000.0f, 0.1593017578125f);
    return powf((0.8359375f + 18.8515625f * y) / (1.0f + 18.6875f * y), 78.84375f);
}
static float pq_decode(float v) {
    float p = powf(v, 1.0f / 78.84375f);
    return 10000.0f * powf(fmaxf(p - 0.8359375f, 0.0f) / (18.8515625f - 18.6875f * p), 1.0f / 0.1593017578125f);
}
static float srgb_decode(float v) { return v <= 0.04045f ? v / 12.92f : powf((v + 0.055f) / 1.055f, 2.4f); }
static float srgb_encode(float v) { return v <= 0.0031308f ? v * 12.92f : 1.055f * powf(v, 1.0f / 2.4f) - 0.055f; }

static int g_frame_pq;
void hdr_set_frame(int pq) { g_frame_pq = pq; }
int hdr_frame_is_pq(void) { return g_frame_pq != 0; }
float hdr_frame_limit(void) {
    if (!g_frame_pq) return 1.0f;
    HdrSettings s;
    hdr_settings(&s);
    return pq_encode((float)s.peak);
}

uint32_t hdr_encode_ui(uint32_t rgba, float nits) {
    float r = srgb_decode((rgba & 255) / 255.0f), g = srgb_decode((rgba >> 8 & 255) / 255.0f),
          b = srgb_decode((rgba >> 16 & 255) / 255.0f);
    float o[3] = {0.627404f * r + 0.329283f * g + 0.043313f * b, 0.069097f * r + 0.919540f * g + 0.011362f * b,
                  0.016391f * r + 0.088013f * g + 0.895595f * b};
    uint32_t out = rgba & 0xff000000u;
    for (int i = 0; i < 3; i++) out |= (uint32_t)(pq_encode(o[i] * nits) * 255.0f + 0.5f) << (8 * i);
    return out;
}

float hdr_to_srgb8(const uint32_t *src, VkFormat f, uint8_t *rgba, uint64_t n, float paper) {
    float lut[1024], peak = 0;
    for (int i = 0; i < 1024; i++) lut[i] = pq_decode(i / 1023.0f);
    int bgr = f == VK_FORMAT_A2R10G10B10_UNORM_PACK32;
    for (uint64_t i = 0; i < n; i++) {
        uint32_t p = src[i];
        float c[3] = {lut[p & 1023], lut[p >> 10 & 1023], lut[p >> 20 & 1023]};
        float r = c[bgr ? 2 : 0], g = c[1], b = c[bgr ? 0 : 2];
        peak = fmaxf(peak, fmaxf(r, fmaxf(g, b)));
        float o[3] = {1.660491f * r - 0.587641f * g - 0.072850f * b, -0.124550f * r + 1.132900f * g - 0.008349f * b,
                      -0.018151f * r - 0.100579f * g + 1.118730f * b};
        for (int k = 0; k < 3; k++) {
            float v = o[k] / paper;
            rgba[4 * i + k] = (uint8_t)(srgb_encode(v < 0 ? 0 : v > 1 ? 1 : v) * 255.0f + 0.5f);
        }
        rgba[4 * i + 3] = 255;
    }
    return peak;
}

// ---- Unreal Engine 5 (addresses: Yoshi and the Mysterious Book 1.0.2, like the hooks in resolution.c)
#define UE5_RHI_GLOBALS      0x7009d16958ull
#define UE5_HDR_SUPPORTED    (UE5_RHI_GLOBALS + 0x19f)   // bool GRHIGlobals.HDR.SupportsHDROutput
#define UE5_HDR_FORMAT       (UE5_RHI_GLOBALS + 0x1c8)   // EPixelFormat of an HDR back buffer
#define UE5_CVAR_HDR_ENABLED 0x7009d26fc8ull             // int *: the value of r.HDR.EnableHDROutput
#define UE5_IS_IN_GAME_THREAD 0x70000a7cf0ull
#define UE5_VIEWPORT_NAME    0x7006d6b490ull             // L"NvnViewport", the window textures' debug name
#define UE5_VIEWINFO_VIEWPORT 0x90                       // FViewportInfo: its FNVNViewport
#define UE5_VIEWINFO_HDR     0xf1                        // FViewportInfo::bHDREnabled, what the viewport was made for
#define UE5_NVN_OPTIONS      0x7009d13858ull             // * to the NVN RHI's options; byte 1: reuse larger window textures
#define UE5_PF_R8G8B8A8      37
#define UE5_PF_A2B10G10R10   18
#define UE5_OUTPUT_ACES1000_ST2084 "3"                   // EDisplayOutputFormat; the curve follows r.HDR.Display.*
#define UE5_GAMUT_REC2020    "2"                         // EDisplayColorGamut

static int g_ue5_on;   // what the engine was last told

static void set_num(Cpu *c, const char *name, double v) {
    char b[32];
    snprintf(b, sizeof b, "%.4g", v);
    ue5_cvar_set(c, name, b);
}

// Game thread, before each drawn frame. Console variables are only written when a setting changed.
static void ue5_hdr_tick(Cpu *c) {
    int was_on = g_ue5_on;
    static HdrSettings now;
    if (!hdr_supported() || hdr_display() < 0 || !plat_mem_readable(UE5_HDR_FORMAT, 1)) return;
    HdrSettings s;
    hdr_settings(&s);
    s.on = hdr_active();
    if (!s.on && !was_on) return;
    uint64_t val = plat_mem_readable(UE5_CVAR_HDR_ENABLED, 8) ? LD64(UE5_CVAR_HDR_ENABLED) : 0;
    int engine = val && plat_mem_readable(val, 4) ? (int)LD32(val) : -1;
    if (s.on && !was_on) {
        ST8(UE5_HDR_FORMAT, UE5_PF_A2B10G10R10);
        ST8(UE5_HDR_SUPPORTED, 1);
        rt_log("hdr: engine back buffer format %u, HDR flag %d before switching on", LD8(UE5_HDR_FORMAT), engine);
        ue5_cvar_set(c, "r.HDR.Display.OutputDevice", UE5_OUTPUT_ACES1000_ST2084);
        ue5_cvar_set(c, "r.HDR.Display.ColorGamut", UE5_GAMUT_REC2020);
        ue5_cvar_set(c, "r.HDR.UI.CompositeMode", "1");
        ue5_cvar_set(c, "r.HDR.UI.Level", "1");
    }
    if (!s.on && was_on) {   // the flag stays: it only says what the display could do
        ue5_cvar_set(c, "r.HDR.Display.OutputDevice", "0");
        ue5_cvar_set(c, "r.HDR.Display.ColorGamut", "0");
    }
    if (engine != s.on) ue5_cvar_set(c, "r.HDR.EnableHDROutput", s.on ? "1" : "0");   // the game's own settings reset it
    // The engine places middle grey at MidLuminance. 12 % of paper white gives the mid-tones the SDR picture has when
    // its white is shown at paper white (measured on the same scenes).
    if (s.on && (!was_on || s.paper != now.paper)) set_num(c, "r.HDR.Display.MidLuminance", s.paper * 0.12);
    if (s.on && (!was_on || s.peak != now.peak)) set_num(c, "r.HDR.Display.MaxLuminance", s.peak);
    if (s.on && (!was_on || s.ui != now.ui)) set_num(c, "r.HDR.UI.Luminance", s.ui);
    if (s.on != was_on || memcmp(&s, &now, sizeof s))
        rt_log("hdr: engine output %s, peak %d, paper white %d, interface %d cd/m2",
               s.on ? "HDR10 (ST 2084, Rec. 2020)" : "SDR", s.peak, s.paper, s.ui);
    __atomic_store_n(&g_ue5_on, s.on, __ATOMIC_RELEASE);
    now = s;
}

#define CALL_REAL(fn, addr) do { if (fn) fn(c); else { GuestFn orig = rt_dispatch_lookup(addr); if (orig) orig(c); } } while (0)

extern void __real_f_70026d517c(Cpu *c) __attribute__((weak));
extern void __real_f_7001adcf00(Cpu *c) __attribute__((weak));
extern void __real_f_70010db580(Cpu *c) __attribute__((weak));

// int32 UGameUserSettings::GetCurrentHDRDisplayNits() const
void __wrap_f_70026d517c(Cpu *c) {
    CALL_REAL(__real_f_70026d517c, 0x70026d517cull);
    if (!hdr_active()) return;
    HdrSettings s;
    hdr_settings(&s);
    c->x[0] = (uint64_t)(uint32_t)s.peak;
}

// void FSlateRHIRenderer::ConditionalResizeViewport(FViewportInfo *, uint32 w, uint32 h, bool fullscreen, SWindow *)
void __wrap_f_7001adcf00(Cpu *c) {
    if (hdr_supported()) {
        uint64_t x[sizeof c->x / sizeof c->x[0]], pc = c->pc;
        memcpy(x, c->x, sizeof x);
        uint64_t game_thread = rt_call(c, UE5_IS_IN_GAME_THREAD, 0) & 1;   // a loading screen draws on its own thread
        memcpy(c->x, x, sizeof x);
        c->pc = pc;
        if (game_thread) ue5_hdr_tick(c);
        // FNVNViewport::Resize (f_7001094160) keeps the window textures when the size is the one it has (0x2d8, 0x2dc),
        // or reuses larger ones when the RHI's option allows it. A switch of HDR needs new ones of the other format.
        uint64_t info = c->x[1], vp = info ? LD64(info + UE5_VIEWINFO_VIEWPORT) : 0;
        if (game_thread && vp && LD8(info + UE5_VIEWINFO_HDR) != (unsigned)g_ue5_on) {
            uint64_t reuse = LD64(UE5_NVN_OPTIONS) + 1;
            unsigned had = LD8(reuse);
            ST8(reuse, 0);
            ST32(vp + 0x2d8, 0);
            CALL_REAL(__real_f_7001adcf00, 0x7001adcf00ull);
            ST8(reuse, had);
            return;
        }
    }
    CALL_REAL(__real_f_7001adcf00, 0x7001adcf00ull);
}

// FRHITexture::FRHITexture(const FRHITextureCreateDesc &): the format is the byte at 0x33, the debug name at 0x40, and
// the console RHI's extension keeps the nvnTextureBuilder it made from them at 0x78
void __wrap_f_70010db580(Cpu *c) {
    uint64_t d = c->x[1];
    if (__atomic_load_n(&g_ue5_on, __ATOMIC_ACQUIRE) && LD64(d + 0x40) == UE5_VIEWPORT_NAME && LD8(d + 0x33) == UE5_PF_R8G8B8A8) {
        ST8(d + 0x33, UE5_PF_A2B10G10R10);
        tex_builder_t *b = (tex_builder_t *)(uintptr_t)(d + 0x78);
        if (b->d.format == NVN_FORMAT_RGBA8) b->d.format = NVN_FORMAT_RGB10A2;
    }
    CALL_REAL(__real_f_70010db580, 0x70010db580ull);
}
