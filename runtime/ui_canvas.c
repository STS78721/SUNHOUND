// UMG canvas layout for NS2_ASPECT=window (baseline A5), at paint time. Two rules, both off at 16:9:
//
// 1. HUD docking (NS2_HUD_POSITION=edges). The game (UE5 UMG, 1.0.2 main module) builds each HUD and menu screen as a
//    full-window SYsCanvasPanel that holds one 1280x720 canvas at its centre (slot anchors 0.5/0.5, alignment
//    0.5/0.5, size 1280x720: the 16:9 design area), and anchors its pieces to the corners and edges of that inner
//    canvas. In a window of another shape the inner canvas is the centred 16:9 area, so the habitat portrait (anchor
//    bottom-left) and the top-right pieces stay inside it. When the canvas being painted is exactly the plan's 16:9
//    area, each child anchored to a point on an axis gets the plan's dock offset for that anchor (hud_plan.c
//    hud_dock_offset). Children that stretch on an axis stay in the 16:9 area on it; centre-anchored ones do not move.
//    The game hides some pieces outside the 16:9 area, where a wide window with the 16:9 setting shows them in the
//    margin: by a render translation (the star and medal counters on the book page, -200 units, anchor left: they move
//    left with their anchor) or by the slot offset (the pause menu's Y prompt, anchor right, placed left of the area).
//    A piece parked wholly outside the area on an axis docks by that side instead of its anchor (hud_dock_anchor), so
//    it stays off the window.
//
// 2. Full-window movies keep their shape. The title backdrop is a movie: the MovieScreen_Title widget's Image fills its
//    full-window canvas (anchors 0..1, zero offsets) with the brush resource MM_TitleDemo_MediaMaterial, so the 16:9
//    video stretched with the window. Hor+ is not possible for a pre-rendered video. A canvas child that fills the
//    whole window and is an SImage whose brush resource is a media material (object name containing "MediaMaterial")
//    is laid out in the window's 16:9 area instead; the window shows black outside it (pillarbox or letterbox).
//
// Both change the slot for this paint only and restore it after: the game's own data never changes.
//
// f_7000793340 is SConstraintCanvas::OnPaint (vtable 0x70076d7160 slot +0x240; SYsCanvasPanel::OnPaint f_70058a4fd4
// tints and calls it). It arranges the children (ArrangeLayeredChildren f_7000792b20) and paints them. Children:
// TArray<FSlot *> data +0x218, count +0x220. FSlot: widget +0x10, Offset FMargin floats +0x20 (left, top, right,
// bottom), Anchors doubles +0x48 (min x, min y, max x, max y), Alignment doubles +0x80, AutoSize byte +0xa8.
// AllottedGeometry (x2): Size floats +0, Scale +8, AbsolutePosition floats +0xc (window pixels). SWidget render
// translation floats +0x1a8, set +0x1b0 (read by ArrangeLayeredChildren). SImage: vtable 0x70076c24d0, brush pointer
// +0x200 (ComputeDesiredSize f_70005c8c90); FSlateBrush ResourceObject +0x80. UObject NamePrivate FName +0x18.
// FNamePool Blocks[] at 0x7009676478 (block 0 begins "None", "ByteProperty"; entry = 2-byte header, length =
// header >> 6, bit 0 wide; index = block << 16 | byte offset / 2).
// Probe and runs: proof/2026-12-14-hud2/README.md.
#include <stdint.h>
#include <string.h>

#include "cfg.h"
#include "cpu.h"
#include "dispatch.h"
#include "game_profile.h"
#include "gfx_wsys.h"
#include "host.h"
#include "hud_plan.h"
#include "platform/platform.h"

#define CANVAS_SLOTS 0x218ull
#define CANVAS_SLOT_COUNT 0x220ull
#define SLOT_WIDGET 0x10ull
#define SLOT_OFFSET 0x20ull
#define SLOT_ANCHORS 0x48ull
#define SLOT_ALIGNMENT 0x80ull
#define SLOT_AUTO_SIZE 0xa8ull
#define SIMAGE_VTABLE 0x70076c24d0ull
#define SIMAGE_BRUSH 0x200ull
#define BRUSH_RESOURCE 0x80ull
#define UOBJECT_NAME 0x18ull
#define FNAME_POOL_BLOCKS 0x7009676478ull
#define MAX_CHANGED_SLOTS 64

extern void __real_f_7000793340(Cpu *c) __attribute__((weak));

// A slot's layout fields as the game set them, kept to restore after the paint.
typedef struct {
    uint64_t slot;
    uint8_t offset[16], anchors[32], alignment[16], auto_size;
} SavedSlot;

static float ldf(uint64_t a) { uint32_t b = LD32(a); float f; memcpy(&f, &b, 4); return f; }
static double ldd(uint64_t a) { uint64_t b = LD64(a); double d; memcpy(&d, &b, 8); return d; }
static void stf(uint64_t a, float f) { uint32_t b; memcpy(&b, &f, 4); ST32(a, b); }
static void std_(uint64_t a, double d) { uint64_t b; memcpy(&b, &d, 8); ST64(a, b); }
static float absf(float v) { return v < 0 ? -v : v; }

static void call_real(Cpu *c) {
    if (__real_f_7000793340) __real_f_7000793340(c);
    else {
        GuestFn orig = rt_dispatch_lookup(0x7000793340ull);
        if (orig) orig(c);
    }
}

static void save_slot(SavedSlot *saved, int *count, uint64_t s) {
    SavedSlot *v = &saved[(*count)++];
    v->slot = s;
    memcpy(v->offset, (const void *)(uintptr_t)(s + SLOT_OFFSET), sizeof v->offset);
    memcpy(v->anchors, (const void *)(uintptr_t)(s + SLOT_ANCHORS), sizeof v->anchors);
    memcpy(v->alignment, (const void *)(uintptr_t)(s + SLOT_ALIGNMENT), sizeof v->alignment);
    v->auto_size = (uint8_t)LD8(s + SLOT_AUTO_SIZE);
}

static void restore_slot(const SavedSlot *v) {
    memcpy((void *)(uintptr_t)(v->slot + SLOT_OFFSET), v->offset, sizeof v->offset);
    memcpy((void *)(uintptr_t)(v->slot + SLOT_ANCHORS), v->anchors, sizeof v->anchors);
    memcpy((void *)(uintptr_t)(v->slot + SLOT_ALIGNMENT), v->alignment, sizeof v->alignment);
    ST8(v->slot + SLOT_AUTO_SIZE, v->auto_size);
}

// The anchor a point-anchored slot docks by on one axis of a canvas of length len (hud_plan.c hud_dock_anchor). An
// autosized slot's size is not known here: it counts as a point at its anchor plus offset.
static float slot_dock_anchor(uint64_t s, int axis, float len) {
    float anchor = (float)ldd(s + SLOT_ANCHORS + 8 * axis), start = anchor * len + ldf(s + SLOT_OFFSET + 4 * axis);
    float size = LD8(s + SLOT_AUTO_SIZE) ? 0 : ldf(s + SLOT_OFFSET + 8 + 4 * axis);
    start -= (float)ldd(s + SLOT_ALIGNMENT + 8 * axis) * size;
    return hud_dock_anchor(anchor, start, start + size, len);
}

// Rule 1: the children of the centred 16:9 design canvas (w x h in its own units) move by their anchor's dock offset.
static void dock_children(const HudPlan *plan, uint64_t slots, uint32_t n, float scale, float w, float h,
                          SavedSlot *saved, int *count) {
    for (uint32_t i = 0; i < n && *count < MAX_CHANGED_SLOTS; i++) {
        uint64_t s = LD64(slots + i * 8ull);
        if (!s) continue;
        double ax0 = ldd(s + SLOT_ANCHORS), ay0 = ldd(s + SLOT_ANCHORS + 8);
        double ax1 = ldd(s + SLOT_ANCHORS + 16), ay1 = ldd(s + SLOT_ANCHORS + 24);
        float dx, dy;
        hud_dock_offset(plan, slot_dock_anchor(s, 0, w), slot_dock_anchor(s, 1, h), &dx, &dy);
        if (ax0 != ax1) dx = 0;   // stretched on this axis: it stays the width of the 16:9 area
        if (ay0 != ay1) dy = 0;
        if (dx == 0 && dy == 0) continue;
        save_slot(saved, count, s);
        stf(s + SLOT_OFFSET, ldf(s + SLOT_OFFSET) + dx / scale);   // window pixels to the canvas's own units
        stf(s + SLOT_OFFSET + 4, ldf(s + SLOT_OFFSET + 4) + dy / scale);
    }
}

// The name of FName comparison index idx contains needle (ANSI names only).
static int fname_contains(uint32_t idx, const char *needle) {
    static int pool_ok = -1;
    if (pool_ok < 0) {
        uint64_t b0 = plat_mem_readable(FNAME_POOL_BLOCKS, 8) ? LD64(FNAME_POOL_BLOCKS) : 0;
        pool_ok = b0 && plat_mem_readable(b0, 8) && !memcmp((const void *)(uintptr_t)(b0 + 2), "None", 4);
        if (!pool_ok) rt_log("ui: FNamePool not at 0x%llx; full-window movies stay stretched", FNAME_POOL_BLOCKS);
    }
    if (!pool_ok || (idx >> 16) >= 8192) return 0;
    uint64_t block = LD64(FNAME_POOL_BLOCKS + (idx >> 16) * 8ull), e = block + (idx & 0xffffu) * 2ull;
    if (!block || !plat_mem_readable(e, 2)) return 0;
    uint16_t header = (uint16_t)LD16(e);
    unsigned len = header >> 6;
    char name[256];
    if ((header & 1) || len == 0 || len >= sizeof name || !plat_mem_readable(e + 2, len)) return 0;
    memcpy(name, (const void *)(uintptr_t)(e + 2), len);
    name[len] = 0;
    return strstr(name, needle) != NULL;
}

// An SImage showing a media material: a movie made for the 16:9 screen.
static int is_movie_image(uint64_t widget) {
    if (!widget || LD64(widget) != SIMAGE_VTABLE) return 0;
    uint64_t brush = LD64(widget + SIMAGE_BRUSH);
    uint64_t res = brush && plat_mem_readable(brush + BRUSH_RESOURCE, 8) ? LD64(brush + BRUSH_RESOURCE) : 0;
    if (!res || (res & 7) || !plat_mem_readable(res + UOBJECT_NAME, 4)) return 0;
    return fname_contains(LD32(res + UOBJECT_NAME), "MediaMaterial");
}

// Rule 2: a movie stretched over the whole window is laid out in the window's 16:9 area instead.
static void keep_movie_shape(const HudPlan *plan, uint64_t slots, uint32_t n, float scale, SavedSlot *saved,
                               int *count) {
    for (uint32_t i = 0; i < n && *count < MAX_CHANGED_SLOTS; i++) {
        uint64_t s = LD64(slots + i * 8ull);
        if (!s) continue;
        if (ldd(s + SLOT_ANCHORS) != 0 || ldd(s + SLOT_ANCHORS + 8) != 0 || ldd(s + SLOT_ANCHORS + 16) != 1 ||
            ldd(s + SLOT_ANCHORS + 24) != 1)
            continue;
        int flush = 1;
        for (int k = 0; k < 4; k++) flush &= absf(ldf(s + SLOT_OFFSET + 4 * k)) < 0.5f;
        if (!flush || !is_movie_image(LD64(s + SLOT_WIDGET))) continue;
        save_slot(saved, count, s);
        for (int k = 0; k < 4; k++) std_(s + SLOT_ANCHORS + 8 * k, 0.5);
        std_(s + SLOT_ALIGNMENT, 0.5), std_(s + SLOT_ALIGNMENT + 8, 0.5);
        stf(s + SLOT_OFFSET, 0), stf(s + SLOT_OFFSET + 4, 0);
        stf(s + SLOT_OFFSET + 8, plan->area_16x9.w / scale), stf(s + SLOT_OFFSET + 12, plan->area_16x9.h / scale);
        ST8(s + SLOT_AUTO_SIZE, 0);
        static int logged;
        if (!logged++) rt_log("ui: full-window movie kept in the 16:9 area of %dx%d", plan->window_w, plan->window_h);
    }
}

static int aspect_supports_canvas_layout(const char *asp) {
    return asp && (!strcmp(asp, "window") || !strcmp(asp, "21:9") || !strcmp(asp, "32:9") ||
                   !strcmp(asp, "16:10") || !strcmp(asp, "auto"));
}

void __wrap_f_7000793340(Cpu *c) {
    uint64_t canvas = c->x[0], geo = c->x[2];
    const char *asp = cfg_value("NS2_ASPECT");
    if (!canvas || !geo || !game_profile_has(GAME_QUIRK_UE5_CVAR_RES) || !aspect_supports_canvas_layout(asp)) {
        call_real(c);
        return;
    }
    int ww = 0, wh = 0;
    wsys_client_size(&ww, &wh);
    const char *pos = cfg_value("NS2_HUD_POSITION");
    HudPlan plan = hud_plan(ww, wh, pos && !strcmp(pos, "edges"));
    float scale = ldf(geo + 8);
    HudRect r = {ldf(geo + 0xc), ldf(geo + 0x10), ldf(geo) * scale, ldf(geo + 4) * scale};
    uint32_t n = LD32(canvas + CANVAS_SLOT_COUNT);
    if (plan.is_16x9 || ww <= 0 || wh <= 0 || scale <= 0 || n == 0) { call_real(c); return; }

    uint64_t slots = LD64(canvas + CANVAS_SLOTS);
    SavedSlot saved[MAX_CHANGED_SLOTS];
    int count = 0;
    if (plan.full_window_hud && hud_is_area_16x9(&plan, r))
        dock_children(&plan, slots, n, scale, ldf(geo), ldf(geo + 4), saved, &count);
    if (absf(r.x) < 1.5f && absf(r.y) < 1.5f && absf(r.w - ww) < 1.5f && absf(r.h - wh) < 1.5f)
        keep_movie_shape(&plan, slots, n, scale, saved, &count);
    call_real(c);
    for (int i = 0; i < count; i++) restore_slot(&saved[i]);
}
