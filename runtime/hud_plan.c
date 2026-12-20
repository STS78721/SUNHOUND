// HUD placement for NS2_ASPECT=window (hud_plan.h). Pure: no runtime state, no game memory.
#include "hud_plan.h"

// The game lays out its UI for 1920x1080; the runtime's DPI hook (resolution.c __wrap_f_7002d7a41c) scales it by
// the smaller of the two axis ratios so the 16:9 layout always fits inside the window.
#define HUD_DESIGN_W 1920.0f
#define HUD_DESIGN_H 1080.0f

static int is_16x9(int w, int h) { return (long long)w * 9 == (long long)h * 16; }

HudPlan hud_plan(int window_w, int window_h, int edges) {
    HudPlan p = {0};
    p.window_w = window_w, p.window_h = window_h;
    p.is_16x9 = window_w > 0 && window_h > 0 && is_16x9(window_w, window_h);
    float sx = window_w / HUD_DESIGN_W, sy = window_h / HUD_DESIGN_H;
    p.ui_scale = sx < sy ? sx : sy;
    float aw = HUD_DESIGN_W * p.ui_scale, ah = HUD_DESIGN_H * p.ui_scale;
    p.area_16x9 = (HudRect){(window_w - aw) / 2, (window_h - ah) / 2, aw, ah};
    p.full_window_hud = edges && !p.is_16x9 && window_w > 0 && window_h > 0;
    p.hud_area = p.full_window_hud ? (HudRect){0, 0, (float)window_w, (float)window_h} : p.area_16x9;
    return p;
}

void hud_dock_offset(const HudPlan *plan, float anchor_x, float anchor_y, float *dx, float *dy) {
    const HudRect *a = &plan->area_16x9, *h = &plan->hud_area;
    *dx = h->x - a->x + anchor_x * (h->w - a->w);
    *dy = h->y - a->y + anchor_y * (h->h - a->h);
}

float hud_dock_anchor(float anchor, float start, float end, float len) {
    if (end <= 0) return 0;
    if (start >= len) return 1;
    return anchor;
}

static float absf(float v) { return v < 0 ? -v : v; }

int hud_is_area_16x9(const HudPlan *plan, HudRect r) {
    const HudRect *a = &plan->area_16x9;
    return absf(r.x - a->x) < 1.5f && absf(r.y - a->y) < 1.5f && absf(r.w - a->w) < 1.5f && absf(r.h - a->h) < 1.5f;
}

HudRect hud_place(const HudPlan *plan, const HudPiece *p, float *dx, float *dy) {
    // the game lays the piece out in the 16:9 area by its anchor; edges then moves it by that anchor's offset
    float s = plan->ui_scale, fx = (p->anchor % 3) / 2.0f, fy = (p->anchor / 3) / 2.0f;
    const HudRect *r = &p->rect_1080p, *a = &plan->area_16x9;
    HudRect out = {a->x + fx * a->w + (r->x - fx * HUD_DESIGN_W) * s, a->y + fy * a->h + (r->y - fy * HUD_DESIGN_H) * s,
                   r->w * s, r->h * s};
    float ox = 0, oy = 0;
    if (p->game_docks_window) {
        // one move per piece: the game already anchors it to the window, not to the 16:9 area
        HudPlan whole = *plan;
        whole.hud_area = (HudRect){0, 0, (float)plan->window_w, (float)plan->window_h};
        hud_dock_offset(&whole, fx, fy, &ox, &oy);
        out.x += ox, out.y += oy, ox = oy = 0;
    } else {
        hud_dock_offset(plan, fx, fy, &ox, &oy);
        out.x += ox, out.y += oy;
    }
    if (dx) *dx = ox;
    if (dy) *dy = oy;
    return out;
}

// Probed from 1920x1080 shots of the 1.0.2 build (proof/2026-12-14-hud/README.md has the table and the shots). In game
// the anchors come from the game's own canvas slots (ui_canvas.c); this table is the test and render input.
const HudPiece hud_pieces[] = {
// The habitat portrait hides while a dialog shows (walk clip, 2026-12-14), so "play" and "dialog" are separate layers.
    {"portrait (L + Mr. Book)", "portrait", "play", HUD_BOTTOM_LEFT, {28, 880, 162, 135}, 0},
// Not a HUD piece: the habitat's capture frame (top right at 1920x1080) is world-attached. It is no UMG widget: it
// still shows with every user widget unpainted, no Slate widget paints at its place, and its place shifts by up to
// 90 px between shots while the scenery stays (proof/2026-12-14-hud3/README.md). The canvas hook leaves it alone.
    {"dialog band", "dialog", "dialog", HUD_BOTTOM_CENTRE, {100, 880, 1720, 170}, 0},
// The star and medal counters show with the pause menu. On the book page the game hides them with a render translation
// of -200 units (ui_canvas.c); in a wide window with the 16:9 setting the hidden counters show in the left margin,
// which the first probe took for the game docking them to the window.
    {"star counter", "counters", "pause", HUD_TOP_LEFT, {75, 60, 115, 115}, 0},
    {"medal counter", "counters", "pause", HUD_TOP_LEFT, {80, 240, 110, 100}, 0},
};
const int hud_piece_count = sizeof hud_pieces / sizeof hud_pieces[0];
