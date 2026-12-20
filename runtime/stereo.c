// Native stereoscopic 3D (stereo.h): settings and the Unreal Engine 5 side.
//
// The engine can render a frame from several cameras for a headset, and it ships its own test device for that
// (FFakeStereoRendering, what -emulatestereo creates): two full-detail views in one frame, each with its own history,
// and shadow maps and other camera-independent work shared. These of its functions are wrapped:
//   UEngine::InitializeHMDDevice (f_7002d4db40): creates the test device, which is then kept aside.
//   UGameViewportClient::Draw (f_70026e5580): before each frame, gives the engine the device or takes it away.
//   ULocalPlayer::GetProjectionData (f_7002869b10): the test device has a fixed headset lens and no idea of the game's
//   camera. Each eye asks for the game's own flat view instead, which is then moved sideways and sheared so that both
//   eyes meet at the convergence distance.
#include <math.h>
#include <string.h>

#include "cfg.h"
#include "game_profile.h"
#include "host.h"
#include "nvn_obj.h"
#include "platform/platform.h"
#include "stereo.h"
#include "stereo_leia.h"

// ---- settings
static int clamped(const char *key, int lo, int hi) {
    int v = cfg_int(key);
    return v < lo ? lo : v > hi ? hi : v;
}

void stereo_settings(StereoSettings *s) {
    const char *m = cfg_value("NS2_STEREO");
    s->mode = !m ? STEREO_OFF : !strcmp(m, "sbs") ? STEREO_SBS : !strcmp(m, "ou") ? STEREO_OU
            : !strcmp(m, "leia") && leia_state() == LEIA_READY ? STEREO_LEIA : STEREO_OFF;
    s->depth = clamped("NS2_STEREO_DEPTH", 0, 100) * 0.0005f;   // 100: 5 % of the width
    s->convergence = clamped("NS2_STEREO_CONVERGENCE", 25, 400) * 0.01f;
    s->ui_depth = clamped("NS2_STEREO_UI_DEPTH", -50, 50) * 0.0005f;
    s->swap = cfg_bool("NS2_STEREO_SWAP");
}

static int g_active, g_over_under;
int stereo_supported(void) { return game_profile_has(GAME_QUIRK_UE5_STEREO); }
int stereo_leia_chosen(void) {
    const char *m = cfg_value("NS2_STEREO");
    return stereo_supported() && m && !strcmp(m, "leia");
}
int stereo_active(void) { return __atomic_load_n(&g_active, __ATOMIC_ACQUIRE); }
int stereo_over_under(void) { return __atomic_load_n(&g_over_under, __ATOMIC_ACQUIRE); }

// ---- the interface's render targets
static uint8_t *_Atomic g_window_mem[4];
static _Atomic uint32_t g_window_w, g_window_h, g_window_format;

void stereo_window_textures(int n, const void *const *tex) {
    for (int i = 0; i < 4; i++) {
        const tex_t *t = i < n ? tex[i] : NULL;
        g_window_mem[i] = t ? t->mem : NULL;
        if (t && !i) g_window_w = t->d.width, g_window_h = t->d.height, g_window_format = (uint32_t)t->d.format;
    }
}

int stereo_interface_target(const void *tex) {
    const tex_t *t = tex;
    for (int i = 0; i < 4; i++)
        if (t->mem && t->mem == g_window_mem[i]) return 1;
    // With an HDR window the interface goes into a layer of the window's size and plain 8-bit colour, which is laid over
    // the picture afterwards. Widgets prepared in textures of that size use the sRGB format.
    return g_window_format == NVN_FORMAT_RGB10A2 && (uint32_t)t->d.format == NVN_FORMAT_BGRA8 &&
           (uint32_t)t->d.width == g_window_w && (uint32_t)t->d.height == g_window_h;
}

// ---- Unreal Engine 5 (addresses: Yoshi and the Mysterious Book 1.0.2, like the hooks in resolution.c)
#define UE5_ENGINE_PTR       0x70091ade20ull   // UEngine ***: the global offset table's entry for GEngine
#define UE5_CVAR_EMULATE     0x7009e562c8ull   // int *: the value of r.EnableStereoEmulation
#define UE5_ENGINE_STEREO    0xe30             // UEngine::StereoRenderingDevice, a shared pointer (object, counter)

#define CALL_REAL(fn, addr) do { if (fn) fn(c); else { GuestFn orig = rt_dispatch_lookup(addr); if (orig) orig(c); } } while (0)

extern void __real_f_7002d4db40(Cpu *c) __attribute__((weak));
extern void __real_f_70026e5580(Cpu *c) __attribute__((weak));
extern void __real_f_7002869b10(Cpu *c) __attribute__((weak));
extern void __real_f_70018b7020(Cpu *c) __attribute__((weak));

static uint64_t g_device, g_device_ref;
static uint32_t g_frame;   // UGameViewportClient::Draw calls

static double ld_f64(Cpu *c, uint64_t a) { (void)c; uint64_t b = LD64(a); double d; memcpy(&d, &b, 8); return d; }
static void st_f64(Cpu *c, uint64_t a, double d) { (void)c; uint64_t b; memcpy(&b, &d, 8); ST64(a, b); }

// bool UEngine::InitializeHMDDevice(): its first run only registers the console variable that asks for the test device.
void __wrap_f_7002d4db40(Cpu *c) {
    uint64_t engine = c->x[0];
    CALL_REAL(__real_f_7002d4db40, 0x7002d4db40ull);
    if (!stereo_supported() || g_device || LD64(engine + UE5_ENGINE_STEREO)) return;
    uint64_t val = LD64(UE5_CVAR_EMULATE);
    if (!val || !plat_mem_readable(val, 8)) return;
    uint64_t ret = c->x[0];
    ST32(val, 1); ST32(val + 4, 1);
    c->x[0] = engine;
    CALL_REAL(__real_f_7002d4db40, 0x7002d4db40ull);
    ST32(val, 0); ST32(val + 4, 0);
    g_device = LD64(engine + UE5_ENGINE_STEREO);
    g_device_ref = LD64(engine + UE5_ENGINE_STEREO + 8);
    ST64(engine + UE5_ENGINE_STEREO, 0);      // the engine's count of one stays with us
    ST64(engine + UE5_ENGINE_STEREO + 8, 0);
    c->x[0] = ret;
    rt_log("stereo: engine device %s", g_device ? "ready" : "not created: 3D is not available");
}

// void UGameViewportClient::Draw(FViewport *, FCanvas *), game thread
void __wrap_f_70026e5580(Cpu *c) {
    g_frame++;
    if (g_device) {
        StereoSettings s;
        stereo_settings(&s);
        uint64_t engine = LD64(LD64(UE5_ENGINE_PTR));
        int on = s.mode != STEREO_OFF;
        if (on != g_active) {
            ST64(engine + UE5_ENGINE_STEREO, on ? g_device : 0);
            ST64(engine + UE5_ENGINE_STEREO + 8, on ? g_device_ref : 0);
            rt_log("stereo: %s", on ? "the engine renders two eyes" : "off");
        }
        __atomic_store_n(&g_over_under, s.mode == STEREO_OU, __ATOMIC_RELEASE);
        __atomic_store_n(&g_active, on, __ATOMIC_RELEASE);
    }
    CALL_REAL(__real_f_70026e5580, 0x70026e5580ull);
}

// The distance along the view at which the two eyes meet when the convergence setting is 100: the player character's, so
// that Yoshi stands in the screen. Without a character in view (the book, cutscenes), the plane the game's worlds are
// built around, y = 0, where the camera looks at it. Small changes are followed smoothly; a cut takes effect at once.
static double focus_distance(Cpu *c, uint64_t player, uint64_t origin, uint64_t rotation, double m00) {
    enum { CONTROLLER = 0x30, PAWN = 0x338, ROOT = 0x1a0, LOCATION = 0x1d0 };
    static double focus = 3000.0;
    static uint32_t frame;
    if (frame == g_frame) return focus;   // once per frame: both eyes share it
    frame = g_frame;
    double at[3], right[3], ahead[3], found = 0.0;
    for (int i = 0; i < 3; i++) {
        at[i] = ld_f64(c, origin + 8 * (uint64_t)i);
        right[i] = ld_f64(c, rotation + 32 * (uint64_t)i);
        ahead[i] = ld_f64(c, rotation + 32 * (uint64_t)i + 16);
    }
    uint64_t controller = LD64(player + CONTROLLER), pawn = controller ? LD64(controller + PAWN) : 0;
    uint64_t root = pawn ? LD64(pawn + ROOT) : 0;
    if (root && plat_mem_readable(root + LOCATION, 24)) {
        double side = 0.0, dist = 0.0;
        for (int i = 0; i < 3; i++) {
            double d = ld_f64(c, root + LOCATION + 8 * (uint64_t)i) - at[i];
            side += d * right[i];
            dist += d * ahead[i];
        }
        if (dist > 50.0 && fabs(side * m00) < dist * 1.2) found = dist;
    }
    if (found == 0.0 && at[1] * ahead[1] < 0.0) found = -at[1] / ahead[1];
    if (!(found > 50.0 && found < 100000.0)) return focus;
    double change = found / focus;
    focus = change > 1.4 || change < 1.0 / 1.4 ? found : focus + (found - focus) * 0.1;
    return focus;
}

// bool ULocalPlayer::GetProjectionData(FViewport *, FSceneViewProjectionData &, int32 StereoViewIndex) const
void __wrap_f_7002869b10(Cpu *c) {
    enum { ORIGIN = 0, ROTATION = 0x20, PROJECTION = 0xa0, RECT = 0x120, CONSTRAINED = 0x148 };
    uint64_t player = c->x[0], data = c->x[2];
    int eye = (int32_t)c->x[3];   // 0: left
    if (eye < 0 || !stereo_active()) { CALL_REAL(__real_f_7002869b10, 0x7002869b10ull); return; }
    c->x[3] = 0xffffffffu;
    CALL_REAL(__real_f_7002869b10, 0x7002869b10ull);
    if (!(c->x[0] & 1)) return;
    StereoSettings s;
    stereo_settings(&s);
    int half = s.swap ? !eye : eye, axis = stereo_over_under();
    for (int i = 0; i < 2; i++) {   // FIntRect: x0, y0, x1, y1. The picture is centred: its two edges add up to the frame's size
        uint64_t lo = data + (i ? CONSTRAINED : RECT) + 4 * (uint64_t)axis, hi = lo + 8;
        int32_t a = (int32_t)LD32(lo), b = (int32_t)LD32(hi), start = half * ((a + b) / 2);
        ST32(lo, (uint32_t)(start + a / 2));
        ST32(hi, (uint32_t)(start + b / 2));
    }
    double m00 = ld_f64(c, data + PROJECTION);
    if (ld_f64(c, data + PROJECTION + 0x58) == 0.0 || m00 <= 0.0) return;   // an orthographic view has no depth to show
    // Eyes e apart that meet at distance C see a point at infinity e / C * m00 / 2 of the picture's width apart. The eye
    // moves along the view's right axis, the rotation's first column.
    double distance = focus_distance(c, player, data + ORIGIN, data + ROTATION, m00) * s.convergence;
    double shear = eye ? s.depth : -s.depth, off = shear * distance / m00;
    for (int i = 0; i < 3; i++)
        st_f64(c, data + ORIGIN + 8 * (uint64_t)i,
               ld_f64(c, data + ORIGIN + 8 * (uint64_t)i) + off * ld_f64(c, data + ROTATION + 32 * (uint64_t)i));
    st_f64(c, data + PROJECTION + 0x40, ld_f64(c, data + PROJECTION + 0x40) + shear);
}

// void FSceneRenderer::InitProjectedShadowVisibility(): decides for every eye which shadows it can see. The sun's
// shadows belong to the first eye, and the second eye takes them over only while they are at full strength (fade
// exactly 1), so it loses them in every scene that fades them a little. The second eye's fade reads as 1 during the
// decision; the shadow is then drawn with its real fade.
void __wrap_f_70018b7020(Cpu *c) {
    enum { VIEWS = 0x598, VIEW_SIZE = 0xc8a0, VIEW_PASS = 0x14d0, LIGHTS = 0x688, LIGHT_SIZE = 0x68,
           SHADOW_VIEW = 0x38, SHADOW_FADE_INLINE = 0x978, SHADOW_FADE = 0x980, SHADOW_FADES = 0x988, MAX_SAVED = 256 };
    struct { uint64_t at; uint32_t fade; } saved[MAX_SAVED];
    int n = 0;
    uint64_t renderer = c->x[0], views = LD64(renderer + VIEWS);
    int nviews = stereo_active() ? (int)LD32(renderer + VIEWS + 8) : 0;
    int nlights = nviews > 1 ? (int)LD32(renderer + LIGHTS + 8) : 0;
    for (int l = 0; l < nlights; l++) {
        uint64_t light = LD64(renderer + LIGHTS) + (uint64_t)l * LIGHT_SIZE, list = LD64(light);
        for (int i = 0, count = (int)LD32(light + 8); i < count; i++) {
            uint64_t shadow = LD64(list + 8 * (uint64_t)i), owner = shadow ? LD64(shadow + SHADOW_VIEW) : 0;
            if (!owner) continue;
            uint64_t fade = LD64(shadow + SHADOW_FADE);
            if (!fade) fade = shadow + SHADOW_FADE_INLINE;
            int fades = (int)LD32(shadow + SHADOW_FADES);
            for (int v = 0; v < nviews && v < fades && n < MAX_SAVED; v++) {
                uint64_t view = views + (uint64_t)v * VIEW_SIZE, at = fade + 4 * (uint64_t)v;
                float f;
                uint32_t bits = LD32(at);
                memcpy(&f, &bits, 4);
                if (view == owner || LD32(view + VIEW_PASS) != 2 || !(f > 1.0f / 256) || f == 1.0f) continue;
                saved[n].at = at;
                saved[n++].fade = bits;
                ST32(at, 0x3f800000u);
            }
        }
    }
    CALL_REAL(__real_f_70018b7020, 0x70018b7020ull);
    while (n > 0) { n--; ST32(saved[n].at, saved[n].fade); }
}
