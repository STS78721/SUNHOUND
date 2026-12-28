// Game resolution: the size the game composes its frame in (its output: canvas, UI and swapchain) and the size of its
// 3D scene, above the shipped 1920x1080 and 1600x900. The game does the rendering itself, as with the community
// resolution mods (UltraCam, Visual Fixes): the patch sets output and scene (recomp/patches-v121.txt,
// patches-v143.txt; MacNativeGames games/totk/runtime/game_patches.c and game_patches_v143.c, MIT, Copyright (c) 2026
// MacNativeGames contributors) make the game read both sizes from the patch page, and the texture heap that holds the
// output- and scene-sized render targets grows with them.
//
// Settings, read at start: TOTK_OUTPUT_RES = <w>x<h> (default 1920x1080, the game's own), TOTK_RENDER_SCALE = the
// scene's size relative to the output: "game" (default, 5/6, the game's 1600x900 at 1080p) or a percentage; above 100
// the game supersamples its scene, which smooths edges (anti-aliasing) at the cost of GPU time. The game's own final
// pass (FSR 1 EASU) scales the scene to the output; the present scales the output to the window (vk_fsr.c).
//
// Patch page: +16 the scene size {w, h} as floats, +32 the output size and +48 the swapchain size as {w, h} in one
// 64-bit word, +40 the renderer (1.2.1) or display configuration (1.4.3) the patched code stores there.
// +56 the camera's aspect ratio as a float when the output is not 16:9 (set aspect), +60 the field-of-view factor
// (set fov, res_fov_live).
// 1.4.3 scales the scene it reads by output width / 1920 (a 2560x1440 output renders its 1600x900 scene at 2128x1200;
// MacNativeGames measured the same), so its page holds the wanted size divided by that factor and the game's 5/6 needs
// no scene patch. 1.2.1 renders the size it reads (1600x900 on a 2560x1440 output): its page holds the wanted size, and
// the scene set is on whenever the output differs from 1920x1080.
//
// Heap: agl's DynamicTextureAllocator is one fixed heap, "DynamicTextureAllocatorMem" in
// System/HeapSize/Product.Nin_NX_NVN.HeapDef.byml.zs (113664 KiB, carved from "Graphics", 201728 KiB). At 2560x1440
// the shipped size runs out at the title screen. Both heaps grow by the same amount: the shipped size times the output's
// pixel ratio above 1920x1080 plus the scene's above 1600x900 (MacNativeGames' measurement: a 3440x1440 canvas with a
// 4620x1935 scene crashed at +258 MiB and loaded at +400 MiB; this formula gives +750 MiB there). romfs.c serves the
// rewritten table (res_heapdef_build) in place of the original; memory.c adds the amount to the application pool, so
// no other heap shrinks. Without the rewritten table (a RomFS that lacks it, a format this code does not know) the
// patch sets stay off and the game keeps its own sizes.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>

#include "cfg.h"
#include "game_profile.h"
#include "gfx_wsys.h"
#include "host.h"
#include "hud_plan.h"
#include "platform/platform.h"
#include "ui/menu.h"
#include "vk_dlss.h"
#include "vk_fsr4.h"
#include "vk_xess.h"

#define BASE_W 1920
#define BASE_H 1080
#define SCENE_W 1600
#define SCENE_H 900
#define DTA_KIB 113664u      // DynamicTextureAllocatorMem, shipped
#define SCENE_MAX 16384      // per side, up to 16K on modern PC GPUs

int res_mtf_lines(void);                 // defined with the MTF wrap below
void res_mtf_size(uint32_t *w, uint32_t *h);
static int mtf_latch_boot_lines(void);

static struct {
    int decided;
    unsigned ow, oh, sw, sh;   // output and scene
    int scene_set;             // the scene differs from the game's 5/6 of the output
    int heapdef_ok;            // romfs.c serves the grown HeapDef
    int on;                    // res_init switched the patch sets on
} R;

static volatile uint32_t g_live_win_w, g_live_win_h, g_live_crop_w, g_live_crop_h;

void res_record_game_surface(uint32_t win_w, uint32_t win_h, int cx, int cy, int cw, int ch) {
    (void)cx;
    (void)cy;
    if (win_w > 0 && win_h > 0) {
        __atomic_store_n(&g_live_win_w, win_w, __ATOMIC_RELAXED);
        __atomic_store_n(&g_live_win_h, win_h, __ATOMIC_RELAXED);
    }
    if (cw > 0 && ch > 0) {
        __atomic_store_n(&g_live_crop_w, (uint32_t)cw, __ATOMIC_RELAXED);
        __atomic_store_n(&g_live_crop_h, (uint32_t)ch, __ATOMIC_RELAXED);
    } else if (win_w > 0 && win_h > 0) {
        __atomic_store_n(&g_live_crop_w, win_w, __ATOMIC_RELAXED);
        __atomic_store_n(&g_live_crop_h, win_h, __ATOMIC_RELAXED);
    }
}

static void decide(void) {
    static char last_out[64] = {0};
    static char last_scale[64] = {0};

    const char *o = cfg_value("TOTK_OUTPUT_RES");
    const char *s = cfg_value("TOTK_RENDER_SCALE");
    if (!o) o = "1920x1080";
    if (!s) s = "game";

    if (R.decided && !strcmp(o, last_out) && !strcmp(s, last_scale))
        return;
    R.decided = 1;
    snprintf(last_out, sizeof last_out, "%s", o);
    snprintf(last_scale, sizeof last_scale, "%s", s);

    R.ow = BASE_W;
    R.oh = BASE_H;
    unsigned w = 0, h = 0;
    char tail;
    if (sscanf(o, "%ux%u%c", &w, &h, &tail) == 2 && w >= 1280 && h >= 720 && w <= 7680 && h <= 4320) {
        R.ow = w & ~1u;
        R.oh = h & ~1u;
    } else {
        rt_log("resolution: TOTK_OUTPUT_RES=%s is not <width>x<height> in 1280x720..7680x4320; 1920x1080", o);
    }

    double k = 1.0;
    if (strcmp(s, "game")) {
        char *end = NULL;
        double val = strtod(s, &end);
        if (end && (*end == 'x' || *end == 'X')) {
            k = (R.ow >= 3840) ? (val * 0.5) : val; // 1x = 1080p, 2x = 4K, 3x = 6K, 4x = 8K
            R.scene_set = 1;
        } else if (val >= 1.0 && val <= 8.0 && val == (int)val && end != s && !*end) {
            k = (R.ow >= 3840) ? (val * 0.5) : val;
            R.scene_set = 1;
        } else if (end != s && !*end && val >= 25 && val <= 800) {
            k = val / 100.0;
            R.scene_set = 1;
        } else {
            rt_log("resolution: TOTK_RENDER_SCALE=%s is not game or a percentage/multiplier; using game", s);
        }
    }
    double sw = R.ow * k, sh = R.oh * k;
    double fit = fmin(1.0, fmin(SCENE_MAX / sw, SCENE_MAX / sh));
    if (fit < 1.0) R.scene_set = 1;
    R.sw = (unsigned)(sw * fit + 0.5) & ~1u;
    R.sh = (unsigned)(sh * fit + 0.5) & ~1u;
}

static int bigger(void) {
    decide();
    return R.ow != BASE_W || R.oh != BASE_H || R.scene_set;
}

uint64_t res_heap_extra_kib(void) {
    if (!bigger()) return 0;
    double grow = fmax(0.0, (double)R.ow * R.oh / (BASE_W * BASE_H) - 1.0) +
                  fmax(0.0, (double)R.sw * R.sh / (SCENE_W * SCENE_H) - 1.0);
    if (grow <= 0) return 0;
    return (uint64_t)ceil(DTA_KIB * (1.0 + grow) / 1024.0) * 1024 - DTA_KIB;
}

static int parse_mtf_lines_cfg(void);
static void ue5_frame_size(uint32_t lines, uint32_t *w, uint32_t *h);
static int ue5_aspect_window(void);
static void ue5_window_shape(int *w, int *h);

// Unreal Engine 5 takes its render targets from the application pool. The console's 9 GiB, and 16 GiB too, run out at
// 7680x4320 when a level loads (the engine aborts on a 255 MiB allocation; Yoshi's first level was seen to use 18.7
// GiB), so frames of more pixels than 3840x2160 (7680x2160 on a 32:9 monitor is one) get a pool of 22 GiB, and 26 GiB
// on a GPU with 32 GB or more (such a GPU reports a little under 32 GiB). Only what the game allocates is committed on
// the host.
#define UE5_HIRES_EXTRA (13ull << 30)
#define UE5_HIRES_EXTRA_32GB (17ull << 30)
uint64_t res_heap_extra_bytes(void) {
    uint64_t extra = ((res_heap_extra_kib() << 10) + 0x1fffff) & ~0x1fffffull;
    uint32_t w = 0, h = 0;
    int lines = game_profile_has(GAME_QUIRK_UE5_CVAR_RES) ? parse_mtf_lines_cfg() : 0;
    if (lines <= 0 && game_profile_has(GAME_QUIRK_UE5_CVAR_RES) && ue5_aspect_window()) {
        int ww = 0, wh = 0;
        ue5_window_shape(&ww, &wh);
        if (wh >= 360) lines = wh & ~1;
    }
    if (lines > 0) ue5_frame_size((uint32_t)lines, &w, &h);
    if ((uint64_t)w * h > 3840ull * 2160) {
        uint64_t vram = vk_vram_bytes_early();
        extra += vram >= 31ull << 30 ? UE5_HIRES_EXTRA_32GB : UE5_HIRES_EXTRA;
        rt_log("resolution: %llu MiB of video memory; the game's memory pool grows by %llu MiB",
               (unsigned long long)(vram >> 20), (unsigned long long)(extra >> 20));
    }
    return extra;
}

// ---- the HeapDef table. BYML version 2..7, little endian ("YB"): a hash node is {u8 0xC1, u24 count} and count
// entries {u24 key index, u8 type, u32 value}; an int (type 0xD1) is stored in the entry, so a size changes in place.
typedef struct { uint8_t *p; size_t n; uint32_t keys; } Byml;

static int u32_at(const Byml *b, size_t off, uint32_t *v) {
    if (off + 4 > b->n) return 0;
    memcpy(v, b->p + off, 4);
    return 1;
}

static const char *key_name(const Byml *b, uint32_t k) {
    uint32_t head, at;
    if (!u32_at(b, b->keys, &head) || (head & 0xff) != 0xc2 || k >= head >> 8 || !u32_at(b, b->keys + 4 + 4 * k, &at) ||
        b->keys + at >= b->n || !memchr(b->p + b->keys + at, 0, b->n - b->keys - at))
        return NULL;
    return (const char *)b->p + b->keys + at;
}

// The offset of the value of hash node `node`'s entry `name`, which must have type `type`; 0 when there is none.
static size_t field(const Byml *b, uint32_t node, const char *name, uint8_t type) {
    uint32_t head;
    if (!u32_at(b, node, &head) || (head & 0xff) != 0xc1) return 0;
    for (uint32_t i = 0; i < head >> 8; i++) {
        uint32_t e;
        if (!u32_at(b, node + 4 + 8 * (size_t)i, &e)) return 0;
        const char *k = key_name(b, e & 0xffffff);
        if (k && !strcmp(k, name)) return e >> 24 == type ? node + 8 + 8 * (size_t)i : 0;
    }
    return 0;
}

static size_t heap_size_field(const Byml *b, uint32_t heaps, const char *heap) {
    size_t at = field(b, heaps, heap, 0xc1);
    uint32_t node;
    return at && u32_at(b, at, &node) ? field(b, node, "Size", 0xd1) : 0;
}

int res_heapdef_build(const void *in, size_t n, void **out, size_t *out_n) {
    uint64_t extra = res_heap_extra_kib();
    *out = NULL;
    if (!extra) return 0;
    if (ZSTD_getDictID_fromFrame(in, n)) {
        rt_log("resolution: the HeapDef table needs a zstd dictionary; the game keeps its own resolution");
        return 0;
    }
    unsigned long long raw = ZSTD_getFrameContentSize(in, n);
    if (raw == ZSTD_CONTENTSIZE_UNKNOWN || raw == ZSTD_CONTENTSIZE_ERROR || raw > (64u << 20)) {
        rt_log("resolution: the HeapDef table is not a zstd frame with a size; the game keeps its own resolution");
        return 0;
    }
    Byml b = {malloc((size_t)raw), (size_t)raw, 0};
    if (!b.p) return 0;
    size_t got = ZSTD_decompress(b.p, b.n, in, n);
    uint32_t root, heaps = 0;
    uint16_t ver = 0;
    if (!ZSTD_isError(got) && got == b.n && b.n >= 16) memcpy(&ver, b.p + 2, 2);
    size_t heaps_at = 0, dta_at = 0, gfx_at = 0;
    if (ver >= 2 && ver <= 7 && !memcmp(b.p, "YB", 2) && u32_at(&b, 4, &b.keys) && u32_at(&b, 12, &root) &&
        (heaps_at = field(&b, root, "Heaps", 0xc1)) && u32_at(&b, heaps_at, &heaps)) {
        dta_at = heap_size_field(&b, heaps, "DynamicTextureAllocatorMem");
        gfx_at = heap_size_field(&b, heaps, "Graphics");
    }
    if (!dta_at || !gfx_at) {
        rt_log("resolution: the HeapDef table has no DynamicTextureAllocatorMem / Graphics sizes; the game keeps its own "
               "resolution");
        free(b.p);
        return 0;
    }
    int32_t dta, gfx;
    memcpy(&dta, b.p + dta_at, 4);
    memcpy(&gfx, b.p + gfx_at, 4);
    int32_t dta2 = dta + (int32_t)extra, gfx2 = gfx + (int32_t)extra;
    memcpy(b.p + dta_at, &dta2, 4);
    memcpy(b.p + gfx_at, &gfx2, 4);
    size_t cap = ZSTD_compressBound(b.n);
    void *z = malloc(cap);
    size_t zn = z ? ZSTD_compress(z, cap, b.p, b.n, 9) : 0;
    free(b.p);
    if (!z || ZSTD_isError(zn)) {
        free(z);
        return 0;
    }
    *out = z;
    *out_n = zn;
    rt_log("resolution: HeapDef DynamicTextureAllocatorMem %d -> %d KiB, Graphics %d -> %d KiB", dta, dta2, gfx, gfx2);
    return 1;
}

void res_heapdef_served(void) { R.heapdef_ok = 1; }

// ---- start: the patch page and the sets
static uint64_t pack(unsigned w, unsigned h) { return (uint64_t)h << 32 | w; }

void res_init(void) {
    if (!game_profile_has(GAME_QUIRK_TOTK_PATCH_RES)) {
        const RtGameProfile *gp = game_profile();
        int is_mtf = (gp->short_name && !strcmp(gp->short_name, "mtf"));
        int lines = mtf_latch_boot_lines();
        rt_log("resolution: Universal NS2 live hooks active for %s (Docked %ux%u, Handheld %ux%u)",
               gp->display_name, gp->docked_w, gp->docked_h, gp->handheld_w, gp->handheld_h);
        if (is_mtf) {
            int mtf_res = rt_patch_set("mtf_res");
            if (lines > 0) {
                uint32_t tw = ((uint32_t)lines * 16u / 9u) & ~1u;
                uint32_t th = (uint32_t)lines & ~1u;
                uint32_t packed = (th << 16) | tw;
                if (mtf_res >= 0) {
                    memcpy(rt_patch_page() + 64, &packed, sizeof packed);
                    rt_patch_switch(mtf_res, 1);
                }
                rt_log("resolution: MTF internal frame %d lines (%ux%u, 16:9); Original keeps the console size", lines,
                       tw, th);
            } else {
                if (mtf_res >= 0) rt_patch_switch(mtf_res, 0);
                rt_log("resolution: MTF internal frame unchanged (NS2_RESOLUTION=original)");
            }
        }
        return;
    }
    if (!bigger()) {
        rt_log("resolution: the game's own (output 1920x1080, scene 1600x900)");
        return;
    }
    int output = rt_patch_set("output"), scene = rt_patch_set("scene");
    if (output < 0 || scene < 0) {
        rt_log("resolution: the generated C has no output and scene patch sets; the game keeps its own resolution");
        return;
    }
    fs_init();   // romfs.c serves the grown HeapDef from here on (res_heapdef_served)
    if (res_heap_extra_kib() && !R.heapdef_ok) {   // sizes at or below the shipped ones fit the shipped heaps
        rt_log("resolution: no grown HeapDef table; the game keeps its own resolution");
        return;
    }
    uint8_t *page = rt_patch_page();
    double k = RT_V143 ? (double)R.ow / BASE_W : 1.0;   // 1.4.3's own scaling of the scene with the output width
    int scene_on = R.scene_set || (!RT_V143 && (R.ow != BASE_W || R.oh != BASE_H));
    float sc[2] = {(float)(R.sw / k), (float)(R.sh / k)};
    uint64_t out = pack(R.ow, R.oh), none = 0;
    memcpy(page + 16, sc, sizeof sc);
    memcpy(page + 32, &out, 8);
    memcpy(page + 40, &none, 8);
    memcpy(page + 48, &out, 8);
    rt_patch_switch(output, R.ow != BASE_W || R.oh != BASE_H);
    rt_patch_switch(scene, scene_on);
    R.on = 1;
    // Another shape than 16:9 (more than 1% off): the camera takes the output's ratio (recomp/patches-v121.txt and
    // patches-v143.txt, set aspect), so a 21:9 output shows more of the world at the sides instead of a stretched 16:9 view. The HUD's layouts
    // for that shape come from romfs-patches-<w>x<h> (romfs.c overlay_init, tools/make_romfs_patches.py --aspect).
    double ratio = (double)R.ow / R.oh, game = (double)BASE_W / BASE_H;
    int aspect = rt_patch_set("aspect");
    if (!res_is_16x9(R.ow, R.oh)) {
        if (aspect < 0) {
            rt_log("resolution: output %ux%u is not 16:9 and this game version has no camera aspect patch; the view "
                   "is stretched", R.ow, R.oh);
        } else {
            float r = (float)ratio;
            memcpy(page + 56, &r, sizeof r);
            rt_patch_switch(aspect, 1);
            rt_log("resolution: camera aspect ratio %.4f (16:9 is %.4f)", ratio, game);
        }
    } else {
        rt_patch_switch(aspect, 0);   // the page holds no ratio
    }
    rt_log("resolution: output %ux%u, scene %ux%u%s; texture heap +%llu KiB", R.ow, R.oh, R.sw, R.sh,
           scene_on ? "" : " (the game's own 5/6 of the output)", (unsigned long long)res_heap_extra_kib());
}

// 16:9 within 1% (1366x768 counts): the shape the game's own layouts and camera are made for.
int res_is_16x9(unsigned w, unsigned h) {
    double rel = ((double)w / h) / ((double)BASE_W / BASE_H);
    return rel >= 0.99 && rel <= 1.01;
}

// The game resolution asks for a romfs-patches-<w>x<h> overlay: it is not 16:9 and the game version has the camera
// aspect patch (set aspect); the UI layouts of another shape only fit a camera that follows the same shape.
int res_wants_wide_overlay(const unsigned out[2]) {
    return !res_is_16x9(out[0], out[1]) && rt_patch_set("aspect") >= 0;
}

// Field of view (TOTK_FOV, percent of the game's own, 70..140, live): the camera's vertical view angle times the
// factor on page +60 (recomp/patches-v143.txt, set fov). The horizontal angle follows through the aspect ratio. 100
// switches the set off, so the camera code is the game's own. Runs on a settings change (gfx_present.c
// window_settings_live), the first time at the first present.
#define FOV_MIN 70
#define FOV_MAX 140
void res_fov_live(void) {
    static int set = -2, shown = 100;
    if (set == -2) set = rt_patch_set("fov");
    int pct = cfg_int("TOTK_FOV");
    pct = pct < FOV_MIN ? FOV_MIN : pct > FOV_MAX ? FOV_MAX : pct;
    if (pct == shown) return;
    shown = pct;
    if (set < 0) {
        if (game_profile_has(GAME_QUIRK_TOTK_PATCH_RES))
            rt_log("resolution: this game version has no field-of-view patch; TOTK_FOV=%d does nothing", pct);
        return;
    }
    float k = pct / 100.0f;
    memcpy((uint8_t *)rt_patch_page() + 60, &k, sizeof k);   // before the switch: a site that sees it on reads k
    rt_patch_switch(set, pct != 100);
    rt_log("resolution: field of view %d%% of the game's", pct);
}

void res_wanted(unsigned out[2]) {
    decide();
    out[0] = R.ow, out[1] = R.oh;
}

// Display size reported to the guest (nn::oe / nn::vi). TotK uses OUTPUT_RES. MTF/MKW-style titles compose their
// own frame and present crop — lying that the display is 4K while the crop is still 1440p is what looked zoomed
// on the title screen (center of a wider virtual display). Prefer the live crop, then NS2_RESOLUTION, then docked.
void res_display_size(unsigned out[2]) {
    if (!out) return;
    if (game_profile_has(GAME_QUIRK_TOTK_PATCH_RES)) {
        res_wanted(out);
        if (!out[0] || !out[1]) {
            out[0] = game_profile()->docked_w;
            out[1] = game_profile()->docked_h;
        }
        return;
    }
    uint32_t tw = 0, th = 0;
    res_mtf_size(&tw, &th);
    if (tw && th) {
        out[0] = tw;
        out[1] = th;
        return;
    }
    const RtGameProfile *gp = game_profile();
    if (gp && gp->short_name && !strcmp(gp->short_name, "mtf")) {
        uint32_t cw = __atomic_load_n(&g_live_crop_w, __ATOMIC_RELAXED);
        uint32_t ch = __atomic_load_n(&g_live_crop_h, __ATOMIC_RELAXED);
        if (cw >= 640 && ch >= 360) {
            out[0] = cw;
            out[1] = ch;
            return;
        }
    }
    out[0] = gp->docked_w;
    out[1] = gp->docked_h;
}

void res_sizes(unsigned out[2], unsigned scene[2]) {
    decide();
    out[0] = R.ow ? R.ow : BASE_W;
    out[1] = R.oh ? R.oh : BASE_H;
    scene[0] = R.sw ? R.sw : SCENE_W;
    scene[1] = R.sh ? R.sh : SCENE_H;
}

void res_apply_live(void) {
    static int init = 0;
    static int prev_handheld = -1;
    static char prev_out[64] = {0};

    const char *op = cfg_value("NS2_OPERATION_MODE");
    int hh = (op && !strcmp(op, "handheld")) ? 1 : 0;
    const char *out_res = cfg_value("NS2_OUTPUT_RES");

    if (!init) {
        init = 1;
        prev_handheld = hh;
        if (out_res) snprintf(prev_out, sizeof prev_out, "%s", out_res);
        decide();
        // Synchronize window size on initial startup if set
        if (out_res && !cfg_bool("NS2_FULLSCREEN") && strcmp(cfg_value("NS2_WINDOW_SIZE"), out_res) != 0) {
            cfg_set("NS2_WINDOW_SIZE", out_res);
        }
        return;
    }

    int notify_mode = (hh != prev_handheld);
    if (notify_mode) prev_handheld = hh;

    int out_changed = out_res && strcmp(out_res, prev_out) != 0;
    if (out_changed) {
        snprintf(prev_out, sizeof prev_out, "%s", out_res);
        R.decided = 0;
        decide();
        // Keep host window swapchain synchronized with Output Resolution when windowed
        if (!cfg_bool("NS2_FULLSCREEN") && strcmp(cfg_value("NS2_WINDOW_SIZE"), out_res) != 0) {
            cfg_set("NS2_WINDOW_SIZE", out_res);
        }
        notify_mode = 1;
    }
    if (notify_mode) ov_notify_operation_mode_changed();
}

void res_live_snapshot(unsigned win_sz[2], unsigned crop_sz[2], unsigned out_tgt[2], int *handheld) {
    uint32_t ww = __atomic_load_n(&g_live_win_w, __ATOMIC_RELAXED);
    uint32_t wh = __atomic_load_n(&g_live_win_h, __ATOMIC_RELAXED);
    uint32_t cw = __atomic_load_n(&g_live_crop_w, __ATOMIC_RELAXED);
    uint32_t ch = __atomic_load_n(&g_live_crop_h, __ATOMIC_RELAXED);
    if (win_sz) {
        win_sz[0] = ww ? ww : game_profile()->docked_w;
        win_sz[1] = wh ? wh : game_profile()->docked_h;
    }
    if (crop_sz) {
        crop_sz[0] = cw ? cw : (ww ? ww : game_profile()->docked_w);
        crop_sz[1] = ch ? ch : (wh ? wh : game_profile()->docked_h);
    }
    if (out_tgt) {
        decide();
        out_tgt[0] = R.ow;
        out_tgt[1] = R.oh;
    }
    if (handheld) {
        const char *op = cfg_value("NS2_OPERATION_MODE");
        *handheld = (op && !strcmp(op, "handheld")) ? 1 : 0;
    }
}

// ---- MTF internal frame resolution (NS2_RESOLUTION), same idea as MKW's GParam line counts.
// Mario Tennis Fever picks a 16:9 frame in subsdk0 f_700205e8fc, then scale mode 1/2 at
// *(*(0x7002560000+0xef0)) shrinks it (mode 2 -> 2/3). Stock docked ends at 1706x960.
#define MTF_LINES_MAX 2160
#define UE5_LINES_MAX 4320   // 7680x4320; Unreal Engine 5 sizes its targets from r.SetRes, up to 16384 a side

static int g_mtf_boot_lines = -1;
static volatile uint32_t g_mtf_base_w, g_mtf_base_h, g_mtf_tgt_w, g_mtf_tgt_h;

static int parse_mtf_lines_cfg(void) {
    const char *v = cfg_value("NS2_RESOLUTION");
    if (!v || !strcmp(v, "original")) return 0;
    int lines = atoi(v);
    if (lines < 360) return 0;
    int max = game_profile_has(GAME_QUIRK_UE5_CVAR_RES) ? UE5_LINES_MAX : MTF_LINES_MAX;
    return lines > max ? max : lines & ~1;
}

static int mtf_latch_boot_lines(void) {
    int lines = parse_mtf_lines_cfg();
    __atomic_store_n(&g_mtf_boot_lines, lines, __ATOMIC_RELAXED);
    return lines;
}

int res_mtf_lines(void) {
    int b = __atomic_load_n(&g_mtf_boot_lines, __ATOMIC_RELAXED);
    return b >= 0 ? b : parse_mtf_lines_cfg();
}

void res_mtf_size(uint32_t *w, uint32_t *h) {
    int lines = res_mtf_lines();
    if (lines <= 0) {
        if (w) *w = 0;
        if (h) *h = 0;
        return;
    }
    uint32_t th = (uint32_t)lines & ~1u;
    uint32_t tw = ((uint32_t)lines * 16u / 9u) & ~1u;
    if (w) *w = tw;
    if (h) *h = th;
}

void res_mtf_target(uint32_t *w, uint32_t *h) {
    uint32_t tw = __atomic_load_n(&g_mtf_tgt_w, __ATOMIC_RELAXED);
    uint32_t th = __atomic_load_n(&g_mtf_tgt_h, __ATOMIC_RELAXED);
    if (w) *w = tw;
    if (h) *h = th;
}

void res_mtf_base(uint32_t *w, uint32_t *h) {
    uint32_t bw = __atomic_load_n(&g_mtf_base_w, __ATOMIC_RELAXED);
    uint32_t bh = __atomic_load_n(&g_mtf_base_h, __ATOMIC_RELAXED);
    if (w) *w = bw;
    if (h) *h = bh;
}

void res_mtf_scale(float *sx, float *sy) {
    uint32_t bw = __atomic_load_n(&g_mtf_base_w, __ATOMIC_RELAXED);
    uint32_t bh = __atomic_load_n(&g_mtf_base_h, __ATOMIC_RELAXED);
    uint32_t tw = __atomic_load_n(&g_mtf_tgt_w, __ATOMIC_RELAXED);
    uint32_t th = __atomic_load_n(&g_mtf_tgt_h, __ATOMIC_RELAXED);
    float x = 1.f, y = 1.f;
    if (bw >= 640 && bh >= 360 && tw > bw && th > bh) {
        x = (float)tw / (float)bw;
        y = (float)th / (float)bh;
    }
    if (sx) *sx = x;
    if (sy) *sy = y;
}

static int mtf_is_frame_dim(uint32_t w, uint32_t h) {
    static const uint32_t dims[][2] = {
        {1706, 960}, {1920, 1080}, {2560, 1440}, {3840, 2160}, {1600, 900}, {2134, 1200},
    };
    for (size_t i = 0; i < sizeof dims / sizeof dims[0]; i++)
        if (w == dims[i][0] && h == dims[i][1]) return 1;
    uint32_t bw = __atomic_load_n(&g_mtf_base_w, __ATOMIC_RELAXED);
    uint32_t bh = __atomic_load_n(&g_mtf_base_h, __ATOMIC_RELAXED);
    if (bw && bh && w == bw && h == bh) return 1;
    return 0;
}

extern void __real_f_700205e8fc(Cpu *c) __attribute__((weak));

static void mtf_disable_shrink(void) {
    if (!plat_mem_readable(0x7002560000ull + 0xef0ull, 8)) return;
    uint64_t scale_ptr = LD64(0x7002560000ull + 0xef0ull);
    if (scale_ptr && plat_mem_readable(scale_ptr, 4) && LD32(scale_ptr) != 0)
        ST32(scale_ptr, 0);
}

void res_mtf_bump_tex_size(uint32_t *w, uint32_t *h) {
    if (!w || !h) return;
    uint32_t tw = __atomic_load_n(&g_mtf_tgt_w, __ATOMIC_RELAXED);
    uint32_t th = __atomic_load_n(&g_mtf_tgt_h, __ATOMIC_RELAXED);
    if (!tw || !th) return;
    if (*w == tw && *h == th) return;
    if (*w > tw || *h > th) return;
    if (!mtf_is_frame_dim(*w, *h)) return;
    static int bumps;
    if (bumps < 8) {
        bumps++;
        rt_log("resolution: MTF host texture %ux%u -> %ux%u", *w, *h, tw, th);
    }
    *w = tw;
    *h = th;
}

void __wrap_f_700205e8fc(Cpu *c) {
    int lines = res_mtf_lines();
    uint64_t self = c->x[0];
    if (lines > 0) mtf_disable_shrink();
    if (__real_f_700205e8fc) __real_f_700205e8fc(c);
    else {
        GuestFn orig = rt_dispatch_lookup(0x700205e8fcull);
        if (orig) orig(c);
    }
    if (lines > 0) mtf_disable_shrink();
    if (lines <= 0 || !self) {
        __atomic_store_n(&g_mtf_base_w, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&g_mtf_base_h, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&g_mtf_tgt_w, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&g_mtf_tgt_h, 0, __ATOMIC_RELAXED);
        return;
    }
    uint32_t was_w = 0, was_h = 0;
    if (plat_mem_readable(self + 0x108ull, 12)) {
        was_w = LD32(self + 0x108ull);
        was_h = LD32(self + 0x10cull);
    }
    uint32_t h = (uint32_t)lines & ~1u;
    uint32_t w = ((uint32_t)lines * 16u / 9u) & ~1u;
    if (was_w < 640 || was_h < 360) {
        was_w = w;
        was_h = h;
    }
    __atomic_store_n(&g_mtf_base_w, was_w, __ATOMIC_RELAXED);
    __atomic_store_n(&g_mtf_base_h, was_h, __ATOMIC_RELAXED);
    __atomic_store_n(&g_mtf_tgt_w, w, __ATOMIC_RELAXED);
    __atomic_store_n(&g_mtf_tgt_h, h, __ATOMIC_RELAXED);
    static uint32_t logged_h;
    if (logged_h != h) {
        logged_h = h;
        rt_log("resolution: MTF frame %ux%u (NS2_RESOLUTION %d, self=%ux%u)", w, h, lines, was_w, was_h);
    }
}

void res_mtf_adjust_crop(int tex_w, int tex_h, int *x, int *y, int *w, int *h) {
    if (!x || !y || !w || !h) return;
    float sx = 1.f, sy = 1.f;
    res_mtf_scale(&sx, &sy);
    uint32_t bw = __atomic_load_n(&g_mtf_base_w, __ATOMIC_RELAXED);
    uint32_t bh = __atomic_load_n(&g_mtf_base_h, __ATOMIC_RELAXED);
    uint32_t tw = __atomic_load_n(&g_mtf_tgt_w, __ATOMIC_RELAXED);
    uint32_t th = __atomic_load_n(&g_mtf_tgt_h, __ATOMIC_RELAXED);
    if (!bw || !bh || !tw || !th) return;
    int cw = *w, ch = *h;
    int already = (cw >= (int)tw - 2 && ch >= (int)th - 2);
    if (already) return;
    if (sx <= 1.001f && sy <= 1.001f) return;
    int near_base = (cw >= (int)(bw * 9 / 10) && cw <= (int)bw + 2 && ch >= (int)(bh * 9 / 10) && ch <= (int)bh + 2);
    if (!near_base && !(*x == 0 && *y == 0 && cw > 0 && ch > 0)) return;
    (void)tex_w;
    (void)tex_h;
    *x = (int)lroundf((float)*x * sx);
    *y = (int)lroundf((float)*y * sy);
    *w = (int)lroundf((float)cw * sx);
    *h = (int)lroundf((float)ch * sy);
    if (*w < 1) *w = (int)tw;
    if (*h < 1) *h = (int)th;
}

void res_mtf_scale_crop(int crop[4]) {
    if (!crop) return;
    res_mtf_adjust_crop(0, 0, &crop[0], &crop[1], &crop[2], &crop[3]);
}

// ---- Fast Fusion Resolution Scaling Hooks
// Fast Fusion uses a Display/Configuration singleton at *(uint64_t*)0x700071beb8.
// - f_700011ff04 sets the Output Canvas resolution (shipped 3840x2160 docked, 1920x1080 handheld)
// - f_700011ff1c sets the Internal 3D scene rendering resolution (shipped 1920x1080 docked, 1280x720 handheld)
// - f_7000075cc0 sets the dynamic sub-viewport projection scale (1.0 = full render target)
extern void __real_f_700011ff04(Cpu *c) __attribute__((weak));
extern void __real_f_700011ff1c(Cpu *c) __attribute__((weak));
extern void __real_f_7000075cc0(Cpu *c) __attribute__((weak));

void ff_get_target_resolutions(uint32_t *canvas_w, uint32_t *canvas_h, uint32_t *scene_w, uint32_t *scene_h) {
    const char *o = cfg_value("TOTK_OUTPUT_RES");
    const char *s = cfg_value("TOTK_RENDER_SCALE");
    if (!o || !*o) o = "3840x2160";
    if (!s || !*s) s = "200";

    uint32_t cw = 3840, ch = 2160;
    unsigned w = 0, h = 0;
    char tail;
    if (sscanf(o, "%ux%u%c", &w, &h, &tail) == 2 && w >= 640 && h >= 360 && w <= 16384 && h <= 16384) {
        cw = w & ~1u;
        ch = h & ~1u;
    }

    // Determine scale multiplier:
    // Emulator-style: 1x = 1080p, 2x = 3840x2160 (Native 4K), 3x = 5760x3240, 4x = 7680x4320 (8K).
    // Percentage-style: 50 = 1080p, 100 = Native 4K (or 1080p if output 1080p), 200 = 2x Native 4K, etc.
    double mult = 2.0; // default to native 4K
    if (!strcmp(s, "game")) {
        mult = 1.0;
    } else if (!strcmp(s, "native") || !strcmp(s, "4k") || !strcmp(s, "4K")) {
        mult = 2.0; // 2x of 1080p = 3840x2160
    } else {
        char *end = NULL;
        double val = strtod(s, &end);
        if (end && (*end == 'x' || *end == 'X')) {
            mult = val;
        } else if (val >= 1.0 && val <= 8.0 && val == (int)val) {
            mult = val;
        } else if (val >= 25.0 && val <= 800.0) {
            if (cw >= 3840 && val == 100.0) mult = 2.0; // 100% of 4K canvas = 4K scene
            else if (val == 200.0) mult = 2.0;          // 200 = 2x = 4K scene
            else if (val == 300.0) mult = 3.0;          // 300 = 3x = 6K scene
            else if (val == 400.0) mult = 4.0;          // 400 = 4x = 8K scene
            else mult = (val / 100.0) * (cw >= 3840 ? 2.0 : 1.0);
        }
    }

    if (mult < 0.25) mult = 0.25;
    if (mult > 8.0) mult = 8.0;

    uint32_t sw = (uint32_t)(1920.0 * mult + 0.5) & ~1u;
    uint32_t sh = (uint32_t)(1080.0 * mult + 0.5) & ~1u;

    if (canvas_w) *canvas_w = cw;
    if (canvas_h) *canvas_h = ch;
    if (scene_w) *scene_w = sw;
    if (scene_h) *scene_h = sh;
}

void __wrap_f_700011ff04(Cpu *c) {
    uint64_t *disp_cfg_ptr = (uint64_t *)(uintptr_t)0x700071beb8;
    uint64_t disp_cfg = disp_cfg_ptr ? *disp_cfg_ptr : 0;
    int is_res_call = (disp_cfg && c->x[0] == disp_cfg) || (c->x[1] >= 640 && c->x[2] >= 360);

    if (is_res_call) {
        uint32_t cw = 0, ch = 0;
        ff_get_target_resolutions(&cw, &ch, NULL, NULL);
        rt_log("ff: resolution hook: canvas set to %ux%u (was %ux%u)", cw, ch, (unsigned)c->x[1], (unsigned)c->x[2]);
        c->x[1] = cw;
        c->x[2] = ch;
    }
    if (__real_f_700011ff04) __real_f_700011ff04(c);
    else {
        GuestFn orig = rt_dispatch_lookup(0x700011ff04ull);
        if (orig) orig(c);
    }
}

void __wrap_f_700011ff1c(Cpu *c) {
    uint64_t *disp_cfg_ptr = (uint64_t *)(uintptr_t)0x700071beb8;
    uint64_t disp_cfg = disp_cfg_ptr ? *disp_cfg_ptr : 0;
    int is_res_call = (disp_cfg && c->x[0] == disp_cfg) || (c->x[1] >= 640 && c->x[2] >= 360);

    if (is_res_call) {
        uint32_t sw = 0, sh = 0;
        ff_get_target_resolutions(NULL, NULL, &sw, &sh);
        rt_log("ff: resolution hook: internal 3D scene set to %ux%u (was %ux%u)", sw, sh, (unsigned)c->x[1], (unsigned)c->x[2]);
        c->x[1] = sw;
        c->x[2] = sh;
    }
    if (__real_f_700011ff1c) __real_f_700011ff1c(c);
    else {
        GuestFn orig = rt_dispatch_lookup(0x700011ff1cull);
        if (orig) orig(c);
    }
}

void __wrap_f_7000075cc0(Cpu *c) {
    uint64_t x21 = c->x[0];
    if (x21) {
        float *scale_x = (float *)(uintptr_t)(x21 + 0xb0);
        float *scale_y = (float *)(uintptr_t)(x21 + 0xb4);
        *scale_x = 1.0f;
        *scale_y = 1.0f;
        static int logged = 0;
        if (!logged) {
            logged = 1;
            rt_log("ff: resolution hook: 3D scene scale locked to 1.0x (full native resolution)");
        }
    }
    if (__real_f_7000075cc0) __real_f_7000075cc0(c);
    else {
        GuestFn orig = rt_dispatch_lookup(0x7000075cc0ull);
        if (orig) orig(c);
    }
}

// ---- UE5 Console-Variable Resolution Hooks (GAME_QUIRK_UE5_CVAR_RES)
// Drives NS2_RESOLUTION natively through UE5's IConsoleManager (r.SetRes, r.DynamicRes.OperationMode,
// r.ScreenPercentage, r.SecondaryScreenPercentage.GameViewport) right after the engine applies its
// docked/handheld DeviceProfile so backbuffers, RDG scene targets, TSR, and Slate UI all scale cleanly.
extern void __real_f_700049829c(Cpu *c) __attribute__((weak));
extern void __real_f_700582d83c(Cpu *c) __attribute__((weak));
extern void __real_f_7002d7a41c(Cpu *c) __attribute__((weak));

static void ue5_cvar_set_ascii(Cpu *c, uint64_t mgr, const char *name, const char *val) {
    if (!mgr || !name || !val) return;
    uint16_t name_u16[96], val_u16[64];
    size_t i = 0;
    for (; i + 1 < sizeof name_u16 / sizeof name_u16[0] && name[i]; i++) name_u16[i] = (uint8_t)name[i];
    name_u16[i] = 0;
    size_t j = 0;
    for (; j + 1 < sizeof val_u16 / sizeof val_u16[0] && val[j]; j++) val_u16[j] = (uint8_t)val[j];
    val_u16[j] = 0;

    uint64_t vt = LD64(mgr);
    if (!vt || !plat_mem_readable(vt + 0xb8ull, 8)) return;
    uint64_t find_fn = LD64(vt + 0xb8ull);
    if (!find_fn) return;
    c->x[0] = mgr;
    c->x[1] = (uint64_t)(uintptr_t)name_u16;
    c->x[2] = 1ull;
    c->pc = find_fn;
    rt_dispatch(c);
    uint64_t cvar = c->x[0];
    if (!cvar || !plat_mem_readable(cvar, 8)) return;
    uint64_t cvt = LD64(cvar);
    if (!cvt || !plat_mem_readable(cvt + 0x90ull, 8)) return;
    uint64_t set_fn = LD64(cvt + 0x90ull);
    if (!set_fn) return;
    c->x[0] = cvar;
    c->x[1] = (uint64_t)(uintptr_t)val_u16;
    c->x[2] = 0x0d000000ull;   // ECVF_SetByConsole (overrides DeviceProfile / Scalability)
    c->x[3] = 0ull;
    c->pc = set_fn;
    rt_dispatch(c);
}

void ue5_cvar_set(Cpu *c, const char *name, const char *val) {
    if (!plat_mem_readable(0x7009635d70ull, 8)) return;
    uint64_t saved_x[sizeof c->x / sizeof c->x[0]], saved_pc = c->pc;
    memcpy(saved_x, c->x, sizeof saved_x);
    ue5_cvar_set_ascii(c, LD64(0x7009635d70ull), name, val);
    memcpy(c->x, saved_x, sizeof saved_x);
    c->pc = saved_pc;
}

// NS2_ASPECT=window: the window's drawable in pixels (the settings' window size until the window exists).
static void ue5_window_shape(int *w, int *h) {
    wsys_client_size(w, h);
    if (*w <= 0 || *h <= 0) gfx_cfg_window_size(w, h);
}

static int ue5_aspect_window(void) {
    const char *asp = cfg_value("NS2_ASPECT");
    return asp && !strcmp(asp, "window");
}

// The frame's shape under NS2_ASPECT, as width over height. auto takes the monitor's shape in fullscreen and the
// window's otherwise; a shape between the ones below counts as the nearest smaller one, and bars fill the rest.
static double ue5_frame_aspect(void) {
    const char *asp = cfg_value("NS2_ASPECT");
    if (!asp) return 16.0 / 9.0;
    if (!strcmp(asp, "window")) {
        int ww = 0, wh = 0;
        ue5_window_shape(&ww, &wh);
        if (ww > 0 && wh > 0) return (double)ww / (double)wh;
    }
    if (!strcmp(asp, "32:9")) return 32.0 / 9.0;
    if (!strcmp(asp, "21:9")) return 64.0 / 27.0;
    if (!strcmp(asp, "16:10")) return 16.0 / 10.0;
    if (!strcmp(asp, "auto")) {
        int ww = 0, wh = 0;
        if (!gfx_cfg_fullscreen() || !gfx_window_monitor_size(&ww, &wh)) gfx_cfg_window_size(&ww, &wh);
        if (ww > 0 && wh > 0) {
            double r = (double)ww / (double)wh;
            if (r >= 3.5) return 32.0 / 9.0;
            if (r >= 2.15) return 64.0 / 27.0;
            if (r >= 1.55 && r <= 1.65) return 16.0 / 10.0;
        }
    }
    return 16.0 / 9.0;
}

static int ue5_non16x9_active(void) {
    if (ue5_aspect_window()) {
        int ww = 0, wh = 0;
        ue5_window_shape(&ww, &wh);
        return ww > 0 && wh > 0 && (int64_t)ww * 9 != (int64_t)wh * 16;
    }
    return fabs(ue5_frame_aspect() - 16.0 / 9.0) > 0.01;
}

// The frame NS2_RESOLUTION and NS2_ASPECT ask for: that many lines, as wide as the shape makes them. A wide frame has no
// more pixels than 7680x4320, the largest size the game's memory pool is made for; above that both sides shrink.
#define UE5_PIXELS_MAX (7680.0 * 4320.0)
static void ue5_frame_size(uint32_t lines, uint32_t *w, uint32_t *h) {
    double asp = ue5_frame_aspect();
    uint32_t th = lines & ~1u;
    if (th * asp * th > UE5_PIXELS_MAX + 1.0) th = (uint32_t)sqrt(UE5_PIXELS_MAX / asp) & ~1u;
    uint32_t tw = 0;
    if (ue5_aspect_window()) {
        int ww = 0, wh = 0;
        ue5_window_shape(&ww, &wh);
        if (ww > 0 && wh > 0)
            tw = (uint32_t)(((uint64_t)th * (uint32_t)ww + (uint32_t)wh / 2) / (uint32_t)wh) & ~1u;
    }
    if (!tw) {
        tw = (uint32_t)(th * asp + 0.01) & ~1u;
        if (asp > 2.3 && asp < 2.4) {   // the sizes 21:9 monitors have
            if (th == 1440) tw = 3440;
            else if (th == 1080) tw = 2560;
            else if (th == 2160) tw = 5120;
        }
    }
    *w = tw;
    *h = th;
}

void __wrap_f_700049829c(Cpu *c) {
    if (__real_f_700049829c) __real_f_700049829c(c);
    else {
        GuestFn orig = rt_dispatch_lookup(0x700049829cull);
        if (orig) orig(c);
    }
    if (game_profile_has(GAME_QUIRK_UE5_NO_HANG_DETECTOR) && plat_mem_readable(0x7009635d70ull, 8)) {
        uint64_t mgr = LD64(0x7009635d70ull);
        if (mgr) {
            uint64_t saved_x[31];
            uint64_t saved_pc = c->pc;
            memcpy(saved_x, c->x, sizeof saved_x);
            ue5_cvar_set_ascii(c, mgr, "gc.EnableTimeoutOnPendingDestroyedObjectInShipping", "0");
            memcpy(c->x, saved_x, sizeof saved_x);
            c->pc = saved_pc;
            uint8_t cur = plat_mem_readable(0x70091c55f0ull, 1) ? LD8(0x70091c55f0ull) : 0xff;
            if (cur != 0 && plat_mem_readable(0x70091c55f0ull, 1)) {
                ST8(0x70091c55f0ull, 0u);
                cur = LD8(0x70091c55f0ull);
            }
            static int gc_logged;
            if (!gc_logged) {
                gc_logged = 1;
                rt_log("ue5: GC pending-destroy timeout disabled (gc.EnableTimeoutOnPendingDestroyedObjectInShipping=%u)",
                       (unsigned)cur);
            }
        }
    }
    if (!game_profile_has(GAME_QUIRK_UE5_CVAR_RES)) return;
    int lines = res_mtf_lines();
    int non16x9 = ue5_non16x9_active();
    const char *rs = cfg_value("NS2_RENDER_SCALE");
    int custom_rs = rs && strcmp(rs, "game");
    const char *up = cfg_value("NS2_UPSCALER");
    int want_temporal_sr = up && (!strcmp(up, "dlss") || !strcmp(up, "fsr4") || !strcmp(up, "fsr3") || !strcmp(up, "xess"));
    int want_dlss = want_temporal_sr;
    if (!plat_mem_readable(0x7009635d70ull, 8)) return;
    uint64_t mgr = LD64(0x7009635d70ull);
    if (!mgr) return;
    if (lines <= 0 && !non16x9 && !custom_rs && !want_dlss) {
        // Stock original resolution: clamp UE5 DynamicRes minimum so a shader stall or level load on a 4 GB GPU
        // never collapses the 3D scene to blurry 640x360 (50%), while leaving stock resolution tiers intact.
        uint64_t saved_x[31];
        uint64_t saved_pc = c->pc;
        memcpy(saved_x, c->x, sizeof saved_x);
        ue5_cvar_set_ascii(c, mgr, "r.DynamicRes.MinScreenPercentage", "75");
        memcpy(c->x, saved_x, sizeof saved_x);
        c->pc = saved_pc;
        rt_log("resolution: UE5 original tier active (DynamicRes min clamped to 75%%)");
        return;
    }

    const char *asp = cfg_value("NS2_ASPECT");
    uint32_t req_lines = (lines > 0 ? (uint32_t)lines : 1080u) & ~1u;
    if (lines <= 0 && ue5_aspect_window()) {
        // The render height is the drawable's; the width follows the window's shape
        int ww = 0, wh = 0;
        ue5_window_shape(&ww, &wh);
        if (wh >= 360) req_lines = (uint32_t)wh & ~1u;
    }
    uint32_t tw, th;
    ue5_frame_size(req_lines, &tw, &th);
    int pct = 100;
    if (custom_rs) {
        int v = atoi(rs);
        if (v >= 25 && v <= 200) pct = v;
    } else if (want_temporal_sr) {
        const char *pre = cfg_value("NS2_UPSCALER_PRESET");
        if (pre && !strcmp(pre, "ultra_performance")) pct = 33;
        else if (pre && !strcmp(pre, "performance")) pct = 50;
        else if (pre && !strcmp(pre, "balanced")) pct = 58;
        else if (pre && !strcmp(pre, "quality")) pct = 67;
        else if (pre && !strcmp(pre, "ultra_quality")) pct = 77;
        else pct = 100;
    }
    char res_buf[32], pct_buf[16];
    snprintf(res_buf, sizeof res_buf, "%ux%uf", tw, th);
    snprintf(pct_buf, sizeof pct_buf, "%d", pct);

    uint64_t saved_x[31];
    uint64_t saved_pc = c->pc;
    memcpy(saved_x, c->x, sizeof saved_x);

    ue5_cvar_set_ascii(c, mgr, "r.SetRes", res_buf);
    ue5_cvar_set_ascii(c, mgr, "r.DynamicRes.OperationMode", "0");
    ue5_cvar_set_ascii(c, mgr, "r.DynamicRes.MinScreenPercentage", pct_buf);
    ue5_cvar_set_ascii(c, mgr, "r.DynamicRes.MaxScreenPercentage", pct_buf);
    ue5_cvar_set_ascii(c, mgr, "r.ScreenPercentage", pct_buf);
    ue5_cvar_set_ascii(c, mgr, "r.SecondaryScreenPercentage.GameViewport", "100");
    if (want_dlss) {
        ue5_cvar_set_ascii(c, mgr, "r.NGX.Enable", "1");
        ue5_cvar_set_ascii(c, mgr, "r.NGX.DLSS.Enable", "1");
        ue5_cvar_set_ascii(c, mgr, "r.AntiAliasingMethod", "2");
        ue5_cvar_set_ascii(c, mgr, "r.TemporalAA.Upscaler", "1");
        ue5_cvar_set_ascii(c, mgr, "r.TemporalAA.Upsampling", "1");
    }

    memcpy(c->x, saved_x, sizeof saved_x);
    c->pc = saved_pc;
    rt_log("resolution: UE5 CVar target %ux%u (NS2_RESOLUTION=%d, NS2_ASPECT=%s, ScreenPercentage=%d%%, DLSS=%d, DynamicRes=off)",
           tw, th, lines, asp ? asp : "fit", pct, want_dlss);
}

void __wrap_f_700582d83c(Cpu *c) {
    if (game_profile_has(GAME_QUIRK_UE5_CVAR_RES) &&
        (res_mtf_lines() > 0 || ue5_non16x9_active() || strcmp(cfg_value("NS2_RENDER_SCALE"), "game") ||
         !strcmp(cfg_value("NS2_UPSCALER"), "dlss") || vk_fsr4_wanted() || vk_xess_wanted())) {
        if (c->x[0] && plat_mem_readable(c->x[0] + 0x39ull, 1))
            ST8(c->x[0] + 0x39ull, (uint32_t)c->x[1]);
        static int logged;
        if (!logged) {
            logged = 1;
            rt_log("resolution: skipped internal UE5 r.SetRes preset %u (NS2_RESOLUTION=%d, NS2_ASPECT=%s active)",
                   (unsigned)(c->x[1] & 0xffu), res_mtf_lines(), cfg_value("NS2_ASPECT"));
        }
        return;
    }
    if (__real_f_700582d83c) __real_f_700582d83c(c);
    else {
        GuestFn orig = rt_dispatch_lookup(0x700582d83cull);
        if (orig) orig(c);
    }
}

void __wrap_f_7002d7a41c(Cpu *c) {
    if (game_profile_has(GAME_QUIRK_UE5_CVAR_RES) && (res_mtf_lines() > 1080 || ue5_non16x9_active())) {
        int32_t w = (int32_t)(c->x[1] & 0xffffffffull);
        int32_t h = (int32_t)((c->x[1] >> 32) & 0xffffffffull);
        // Non-16:9 shapes take the 1080p scale times min(w / 1920, h / 1080) (hud_plan.c ui_scale),
        // so the game's 16:9 layout fits narrow and wide windows cleanly (1240x1080 cut dialogs without this).
        int non16x9_shape = ue5_non16x9_active() && w > 0 && h > 0 && (int64_t)w * 9 != (int64_t)h * 16;
        if (w > 1920 || h > 1080 || non16x9_shape) {
            static float base_1080_dpi = 0.0f;
            if (base_1080_dpi <= 0.0f) {
                uint64_t saved_x0 = c->x[0], saved_x1 = c->x[1], saved_lr = c->x[30];
                c->x[1] = (1080ull << 32) | 1920ull;
                if (__real_f_7002d7a41c) __real_f_7002d7a41c(c);
                else {
                    GuestFn orig = rt_dispatch_lookup(0x7002d7a41cull);
                    if (orig) orig(c);
                }
                uint32_t b = (uint32_t)c->v[0];
                memcpy(&base_1080_dpi, &b, sizeof base_1080_dpi);
                if (base_1080_dpi < 0.25f || base_1080_dpi > 4.0f) base_1080_dpi = 1.0f;
                c->x[0] = saved_x0;
                c->x[1] = saved_x1;
                c->x[30] = saved_lr;
            }
            float dpi = base_1080_dpi * hud_plan(w, h, 0).ui_scale;
            uint32_t bits;
            memcpy(&bits, &dpi, sizeof bits);
            c->v[0] = (uint64_t)bits;
            static float logged_dpi;
            if (logged_dpi != dpi) {
                logged_dpi = dpi;
                rt_log("resolution: UE5 UI DPI scale %.3f for %dx%d (1080p baseline %.3f)", dpi, w, h, base_1080_dpi);
            }
            return;
        }
    }
    if (__real_f_7002d7a41c) __real_f_7002d7a41c(c);
    else {
        GuestFn orig = rt_dispatch_lookup(0x7002d7a41cull);
        if (orig) orig(c);
    }
}

// ---- UE5 field of view for non-16:9 shapes (NS2_ASPECT=window / 21:9 / 32:9 / 16:10 / auto)
// f_7002424940 is FMinimalViewInfo::CalculateProjectionMatrixGivenViewRectangle(ViewInfo x0, default
// AspectRatioAxisConstraint w1, ConstrainedViewRectangle x2, InOutProjectionData x3) of the 1.0.2 main module. It reads
// ViewInfo.FOV +0x30, AspectRatio +0x54, the AspectRatioAxisConstraint override (TOptional: value +0x58, set +0x5c),
// bConstrainAspectRatio (+0x60 bit 0) and ProjectionMode +0x61, and the view rectangle at InOutProjectionData +0x120.
// With AspectRatio_MaintainYFOV (0) and r.UseLegacyMaintainYFOVViewMatrix off (the byte behind 0x7009e13e48), it
// takes the vertical angle from FOV and the camera's AspectRatio, so a view wider than 16:9 keeps the 16:9 vertical
// view and widens (Hor+). AspectRatio_MaintainXFOV (1) keeps the horizontal angle, so a taller view grows upward and
// downward (Vert+). The wrap picks the axis by the view rectangle's shape against 16:9; at 16:9 it changes nothing.
// The game's cameras set bConstrainAspectRatio with a 16:9 AspectRatio, which pillarboxes or letterboxes the view
// inside a render target of another shape; the wrap clears the bit for the call so the view fills the rectangle, and
// restores it and the axis override after.
extern void __real_f_7002424940(Cpu *c) __attribute__((weak));

void __wrap_f_7002424940(Cpu *c) {
    uint64_t vi = c->x[0], pd = c->x[3];
    int forced = 0;
    uint8_t opt_set = 0, flags60 = 0;
    if (game_profile_has(GAME_QUIRK_UE5_CVAR_RES) && ue5_non16x9_active() && vi && pd &&
        plat_mem_readable(vi, 0x64) && plat_mem_readable(pd + 0x120ull, 16)) {
        int32_t sx = (int32_t)LD32(pd + 0x128ull) - (int32_t)LD32(pd + 0x120ull);
        int32_t sy = (int32_t)LD32(pd + 0x12cull) - (int32_t)LD32(pd + 0x124ull);
        int64_t wide = (int64_t)sx * 9 - (int64_t)sy * 16;
        if (sx > 0 && sy > 0 && wide != 0) {
            uint32_t axis = wide > 0 ? 0u : 1u;   // MaintainYFOV wider than 16:9, MaintainXFOV taller
            static int32_t logged_sx, logged_sy;
            if (logged_sx != sx || logged_sy != sy) {
                logged_sx = sx, logged_sy = sy;
                uint64_t legacy_p = plat_mem_readable(0x7009e13e48ull, 8) ? LD64(0x7009e13e48ull) : 0;
                uint32_t fov = LD32(vi + 0x30ull), ar = LD32(vi + 0x54ull);
                float fovf, arf;
                memcpy(&fovf, &fov, 4), memcpy(&arf, &ar, 4);
                rt_log("resolution: view %dx%d: axis %s (game's %u, override %u/%u, FOV %.2f, camera aspect %.4f, "
                       "constrain %u, projection %u, legacy YFOV %d)", sx, sy, axis ? "MaintainXFOV" : "MaintainYFOV",
                       (unsigned)(c->x[1] & 0xff), (unsigned)LD8(vi + 0x5cull), (unsigned)LD8(vi + 0x58ull), fovf, arf,
                       (unsigned)(LD8(vi + 0x60ull) & 1), (unsigned)LD8(vi + 0x61ull),
                       legacy_p && plat_mem_readable(legacy_p, 1) ? (int)LD8(legacy_p) : -1);
            }
            c->x[1] = axis;
            opt_set = (uint8_t)LD8(vi + 0x5cull);
            if (opt_set) ST8(vi + 0x5cull, 0u);   // a camera's own axis would win over the argument
            flags60 = (uint8_t)LD8(vi + 0x60ull);
            if (flags60 & 1) ST8(vi + 0x60ull, flags60 & ~1u);   // bConstrainAspectRatio off: no bars
            forced = 1;
        }
    }
    if (__real_f_7002424940) __real_f_7002424940(c);
    else {
        GuestFn orig = rt_dispatch_lookup(0x7002424940ull);
        if (orig) orig(c);
    }
    if (forced && opt_set) ST8(vi + 0x5cull, opt_set);
    if (forced && (flags60 & 1)) ST8(vi + 0x60ull, LD8(vi + 0x60ull) | 1u);
}

// ---- UE5 Thread Hang Detector Guard (GAME_QUIRK_UE5_NO_HANG_DETECTOR)
// UE5's console FThreadHeartBeat::Run() (f_70000a8f40) polls every 0.5 s and intentionally faults
// (*(uint32_t *)0x3 = 0xe0000001) if any monitored thread goes > HangDuration (25 s) without a
// heartbeat. On PC (especially AMD LLPC / iGPUs / handhelds), cold first-run shader translation and
// pipeline compilation can legitimately stall a single boot frame past 25 s. Returning 0 cleanly
// exits FHeartBeatThread (matching UE5's -nohangdetector behavior) without tripping false kills.
extern void __real_f_70000a8f40(Cpu *c) __attribute__((weak));

void __wrap_f_70000a8f40(Cpu *c) {
    if (game_profile_has(GAME_QUIRK_UE5_NO_HANG_DETECTOR)) {
        static int logged;
        if (!logged) {
            logged = 1;
            rt_log("ue5: thread hang detector disabled (PC shader compilation safety)");
        }
        c->x[0] = 0;
        return;
    }
    if (__real_f_70000a8f40) __real_f_70000a8f40(c);
    else {
        GuestFn orig = rt_dispatch_lookup(0x70000a8f40ull);
        if (orig) orig(c);
    }
}

// ---- Engine Render CVar Hooks (GAME_QUIRK_VGAME_CVAR_RES)
// Drives NS2_RESOLUTION and native anti-aliasing cleanly through Star Fox's central config getter
// (f_700b6ac800(mgr, name, hash, type, flags, out_ptr): type 1=bool, 2=int32, 3=float).
// Disables guest DLSS/NDSR (Switch 2 Tensor-Core paths) and locks render.resolution_scale / dynres
// to 1.0x at the user's NS2_RESOLUTION.
extern void __real_f_700b6ac800(Cpu *c) __attribute__((weak));

void __wrap_f_700b6ac800(Cpu *c) {
    uint64_t name_va = c->x[1];
    uint32_t type = (uint32_t)c->x[3];
    uint64_t out_va = c->x[5];
    if (__real_f_700b6ac800) __real_f_700b6ac800(c);
    else {
        GuestFn orig = rt_dispatch_lookup(0x700b6ac800ull);
        if (orig) orig(c);
    }
    if (!game_profile_has(GAME_QUIRK_VGAME_CVAR_RES) || type < 1u || type > 3u ||
        name_va < 0x10000ull || out_va < 0x10000ull) return;
    const char *name = (const char *)(uintptr_t)name_va;
    if (name[0] != 'r' || name[1] != 'e' || strncmp(name, "render.", 7) != 0) return;
    const char *sub = name + 7;
    int lines = res_mtf_lines();
    static uint32_t logged_mask;
    if (type == 1) {
        uint8_t was = LD8(out_va);
        if (!strcmp(sub, "dlss_allowed")) {
            ST8(out_va, 0u);
            if (!(logged_mask & 1u)) logged_mask |= 1u, rt_log("resolution: render.dlss_allowed %u -> 0 (native PC path)", was);
        } else if (!strcmp(sub, "dynres_enabled") && lines > 0) {
            ST8(out_va, 0u);
            if (!(logged_mask & 2u)) logged_mask |= 2u, rt_log("resolution: render.dynres_enabled %u -> 0 (NS2_RESOLUTION=%d)", was, lines);
        } else if (!strcmp(sub, "smaa_allowed")) {
            static unsigned smaa_ver = ~0u;
            static int smaa_cached = 0;
            unsigned v = cfg_version();
            if (__atomic_load_n(&smaa_ver, __ATOMIC_ACQUIRE) != v) {
                __atomic_store_n(&smaa_cached, cfg_bool("NS2_SMAA"), __ATOMIC_RELAXED);
                __atomic_store_n(&smaa_ver, v, __ATOMIC_RELEASE);
            }
            if (!(logged_mask & 4u)) logged_mask |= 4u, rt_log("resolution: render.smaa_allowed=%u", was);
            if (__atomic_load_n(&smaa_cached, __ATOMIC_RELAXED)) ST8(out_va, 1u);
        } else if (!strcmp(sub, "taa_allowed")) {
            if (!(logged_mask & 8u)) logged_mask |= 8u, rt_log("resolution: render.taa_allowed=%u", was);
        } else if (!strcmp(sub, "fxaa_allowed")) {
            if (!(logged_mask & 16u)) logged_mask |= 16u, rt_log("resolution: render.fxaa_allowed=%u", was);
        } else if (!strcmp(sub, "ndsr_allowed")) {
            if (!(logged_mask & 32u)) logged_mask |= 32u, rt_log("resolution: render.ndsr_allowed=%u", was);
            if (lines > 0) ST8(out_va, 0u);
        } else if (!strcmp(sub, "aa_allowed")) {
            if (!(logged_mask & 64u)) logged_mask |= 64u, rt_log("resolution: render.aa_allowed=%u", was);
        }
    } else if (type == 2) {
        if (!strcmp(sub, "present_resolution_override") && lines > 0) {
            uint32_t was = LD32(out_va);
            uint32_t ov = lines >= 2160 ? 3u : lines >= 1440 ? 2u : lines >= 1080 ? 1u : 0u;
            if (ov) ST32(out_va, ov);
            if (!(logged_mask & 128u))
                logged_mask |= 128u, rt_log("resolution: render.present_resolution_override %u -> %u (NS2_RESOLUTION=%d)",
                                            was, ov ? ov : was, lines);
        }
    } else if (type == 3) {
        if (!strcmp(sub, "resolution_scale") || !strcmp(sub, "resolution_scale_console") ||
            !strcmp(sub, "resolution_scale_handheld") || !strcmp(sub, "dynres_min_scale_x") ||
            !strcmp(sub, "dynres_min_scale_y") || !strcmp(sub, "dynres_max_scale_x") ||
            !strcmp(sub, "dynres_max_scale_y") || !strcmp(sub, "dynres_min_scale_x_handheld") ||
            !strcmp(sub, "dynres_min_scale_y_handheld") || !strcmp(sub, "dynres_max_scale_x_handheld") ||
            !strcmp(sub, "dynres_max_scale_y_handheld")) {
            const char *up = cfg_value("NS2_UPSCALER");
            int is_temporal = up && (!strcmp(up, "dlss") || !strcmp(up, "fsr4") || !strcmp(up, "fsr3") || !strcmp(up, "xess"));
            if (lines > 0 || is_temporal) {
                float target_scale = 1.0f;
                if (is_temporal) {
                    const char *pre = cfg_value("NS2_UPSCALER_PRESET");
                    if (pre && !strcmp(pre, "ultra_performance")) target_scale = 0.33333334f;
                    else if (pre && !strcmp(pre, "performance")) target_scale = 0.50f;
                    else if (pre && !strcmp(pre, "balanced")) target_scale = 0.58f;
                    else if (pre && !strcmp(pre, "quality")) target_scale = 0.6666667f;
                    else if (pre && !strcmp(pre, "ultra_quality")) target_scale = 0.77f;
                    else target_scale = 1.0f;
                }
                uint32_t was_bits = LD32(out_va), new_bits = 0;
                float was_f = 0.0f;
                memcpy(&was_f, &was_bits, 4);
                memcpy(&new_bits, &target_scale, 4);
                ST32(out_va, new_bits);
                if (!strcmp(sub, "resolution_scale_console") && !(logged_mask & 256u))
                    logged_mask |= 256u, rt_log("resolution: render.%s %.4f -> %.4f (NS2_RESOLUTION=%d, upscaler=%s)",
                                                sub, was_f, target_scale, lines, up ? up : "fsr");
                else if (!strcmp(sub, "resolution_scale") && !(logged_mask & 512u))
                    logged_mask |= 512u, rt_log("resolution: render.%s %.4f -> %.4f (NS2_RESOLUTION=%d, upscaler=%s)",
                                                sub, was_f, target_scale, lines, up ? up : "fsr");
            }
        }
    }
}

int res_is_wrap_fn(uintptr_t addr) {
    return addr == (uintptr_t)__wrap_f_700205e8fc ||
           addr == (uintptr_t)__wrap_f_700011ff04 ||
           addr == (uintptr_t)__wrap_f_700011ff1c ||
           addr == (uintptr_t)__wrap_f_7000075cc0 ||
           addr == (uintptr_t)__wrap_f_700049829c ||
           addr == (uintptr_t)__wrap_f_700582d83c ||
           addr == (uintptr_t)__wrap_f_7002d7a41c ||
           addr == (uintptr_t)__wrap_f_70000a8f40 ||
           addr == (uintptr_t)__wrap_f_700b6ac800;
}
