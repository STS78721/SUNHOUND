// The in-game menu core: Dear ImGui state, the event queue the window adapter fills, gamepad navigation, the Vulkan back
// end on our device and the menu's pages. Free of any window system (menu.h). ImGui runs on the present path only,
// under gfx_present.c's present lock; the event functions only queue.
//
// The Vulkan set-up follows LAS Recomp's runtime/nvn/vulkan/imgui_glue.cpp (https://github.com/peiikai/LASRecomp @
// da35b83a9611d046a9a681aae668d7085954d37f, MIT, Copyright (c) 2026 Peiikai): dynamic rendering into the swapchain
// image, an internal descriptor pool, vertex buffers rotated over more frames than are in flight.
//
// The look (colours, rounding, the tab bar with L / R and Q / E, the window over a dimmed game) follows
// SavageWindRecomp's runtime/ui/menu.mm (https://github.com/Revivedx/SavageWindRecomp @
// 575ad88e02f9a89a9a885d90039d48af33c982f4, MIT, Copyright (c) 2026 Revivedx and the Savage Wind Recomp contributors,
// Copyright (c) 2026 Peiikai); the pages are rows of option_rows.cpp.
#include <algorithm>
#include <atomic>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "imgui.h"
#include "imgui_internal.h"   // SetFocusID, NavCursorVisible
#include "backends/imgui_impl_vulkan.h"
// A private copy of stb_truetype, the parser Dear ImGui builds its font atlas with, to check a system font before the
// atlas gets it (font_usable). Its asserts only mark the font bad here.
static int g_font_bad;
#define STBTT_STATIC
#define STB_TRUETYPE_IMPLEMENTATION
#define STBTT_assert(x) ((x) ? (void)0 : (void)(g_font_bad = 1))
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "imstb_truetype.h"
#pragma clang diagnostic pop
#include "ui/binds_page.h"
#include "ui/option_rows.h"
#include "game_profile.h"
#include "ui/theme.h"

extern "C" {
#include "cfg.h"
#include "game_profile.h"
#include "hdr.h"
#include "stereo.h"
#include "stereo_leia.h"
#include "input.h"
#include "input_map.h"
#include "perfmon.h"
#include "platform/platform.h"
#include "sysinfo.h"
#include "ui/menu.h"
#include "ui_text.h"
#include "vk_dlss.h"
#include "vk_dlssnr.h"
#include "vk_fg.h"
#include "vk_framewarp.h"
#include "vk_fsr4.h"
#include "vk_fsr_fg.h"
#include "vk_xefg.h"
#include "vk_xess.h"
void rt_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void vk_queue_lock(void);
void vk_queue_unlock(void);
void res_sizes(unsigned out[2], unsigned scene[2]);
void res_live_snapshot(unsigned win_sz[2], unsigned crop_sz[2], unsigned out_tgt[2], int *handheld);
void res_apply_live(void);
void ov_notify_operation_mode_changed(void);
// Vulkan & GPU capabilities
int vk_gpu_is_nvidia(void);
int vk_gpu_is_rtx40_plus(void);
int vk_gpu_is_rtx50(void);
int vk_gpu_is_rx9000(void);
int vk_gpu_is_intel(void);
int vk_gpu_is_intel_arc(void);
int vk_has_amd_antilag(void);
int vk_has_reflex(void);
int vk_fg_active_multiplier(void);

double frame_step_limit_hz(void);
extern const int rt_game_version;
// fs.h (romfs.c): romfs-patches-xbox was next to romfs-index.bin at start, and was loaded.
int romfs_xbox_prompts_ready(void);
int romfs_xbox_prompts_active(void);
extern const char rt_port_version[];
extern const char rt_game_display_version[] __attribute__((weak));
}

// Roboto Medium (Apache-2.0, ui/fonts/LICENSE-Roboto.txt) with Latin and Cyrillic glyphs.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"   // #embed in C++
static const unsigned char roboto_ttf[] = {
#embed "fonts/Roboto-Medium.ttf"
};
#pragma clang diagnostic pop

// ---- open state, any thread
static std::atomic<int> g_open;     // the menu is open
static std::atomic<int> g_reset;    // opened or closed since the last laid-out frame: drop stale input

// g_open, the input block and the log line change together under open_lock, so they cannot disagree when the window thread
// (F1, Esc), the polling thread (combo) and the present path (Continue, B) race.
static PlatMutex open_lock = PLAT_MUTEX_INIT;

// want 0 or 1 sets the state; -1 flips it. Returns the new state.
static int change_open(int want) {
    plat_mutex_lock(&open_lock);
    int open = want < 0 ? !g_open.load() : want;
    if (g_open.load() != open) {
        g_open.store(open);
        g_reset.store(1);
        input_menu(open);
        rt_log("menu: %s", open ? "open" : "closed");
    }
    plat_mutex_unlock(&open_lock);
    return open;
}

static void set_open(int open) { change_open(open); }

static int g_failed_flag();
extern "C" int menu_is_open(void) { return g_open.load(std::memory_order_relaxed); }
extern "C" void menu_toggle(void) {
    if (!g_failed_flag()) change_open(-1);
}

// ---- events from the window adapter, queued while the menu is open; the present path hands them to ImGui
enum { EV_KEY, EV_POS, EV_BUTTON, EV_WHEEL, EV_FOCUS, EV_MAX = 256 };
struct Ev { int type, a, b; float x, y; };
static PlatMutex ev_lock = PLAT_MUTEX_INIT;
static Ev ev_q[EV_MAX];
static int ev_n;

static void push(Ev e) {
    if (!menu_is_open()) return;
    plat_mutex_lock(&ev_lock);
    if (e.type == EV_POS && ev_n && ev_q[ev_n - 1].type == EV_POS) ev_q[ev_n - 1] = e;   // only the newest position
    else if (ev_n < EV_MAX) ev_q[ev_n++] = e;
    plat_mutex_unlock(&ev_lock);
}

extern "C" void menu_event_key(int key, int down) { push({EV_KEY, key, down, 0, 0}); }
extern "C" void menu_event_mouse_pos(float x, float y) { push({EV_POS, 0, 0, x, y}); }
extern "C" void menu_event_mouse_button(int button, int down) { push({EV_BUTTON, button, down, 0, 0}); }
extern "C" void menu_event_wheel(float dx, float dy) { push({EV_WHEEL, 0, 0, dx, dy}); }
extern "C" void menu_event_focus(int focused) { push({EV_FOCUS, focused, 0, 0, 0}); }

// In 3D the menu is drawn once for each eye, squeezed like the game's picture. 0: not in 3D, 1: side by side, 2: over/under
static int eyes_split() { return !stereo_active() ? 0 : stereo_over_under() ? 2 : 1; }

// The coordinate that is halved; null where the mouse already points at the whole picture (2D, a LeiaSR display)
static float *eyes_axis(float &x, float &y) {
    if (!eyes_split() || stereo_leia_chosen()) return nullptr;
    return eyes_split() == 2 ? &y : &x;
}

static void drain_events(ImGuiIO &io) {
    Ev q[EV_MAX];
    plat_mutex_lock(&ev_lock);
    int n = ev_n;
    for (int i = 0; i < n; i++) q[i] = ev_q[i];
    ev_n = 0;
    plat_mutex_unlock(&ev_lock);
    for (int i = 0; i < n; i++) {
        const Ev &e = q[i];
        switch (e.type) {
        case EV_KEY: io.AddKeyEvent((ImGuiKey)e.a, e.b != 0); break;
        case EV_POS: {
            float x = e.x, y = e.y;
            if (float *v = eyes_axis(x, y)) {   // either eye's copy of the menu can be pointed at
                const float size = eyes_split() == 2 ? io.DisplaySize.y : io.DisplaySize.x;
                *v = (*v >= size / 2 ? *v - size / 2 : *v) * 2;
            }
            io.AddMousePosEvent(x, y);
            break;
        }
        case EV_BUTTON: io.AddMouseButtonEvent(e.a, e.b != 0); break;
        case EV_WHEEL: io.AddMouseWheelEvent(e.x, e.y); break;
        case EV_FOCUS: io.AddFocusEvent(e.a != 0); break;
        }
    }
}

// ---- gamepad navigation: the Switch buttons of our SDL3 gamepad to ImGui's gamepad keys. Nintendo layout: A (east)
// activates, B (south) cancels.
static const struct { int bit; ImGuiKey key; } pad_keys[] = {
    {B_A, ImGuiKey_GamepadFaceDown}, {B_B, ImGuiKey_GamepadFaceRight}, {B_X, ImGuiKey_GamepadFaceUp},
    {B_Y, ImGuiKey_GamepadFaceLeft}, {B_L, ImGuiKey_GamepadL1}, {B_R, ImGuiKey_GamepadR1},
    {B_ZL, ImGuiKey_GamepadL2}, {B_ZR, ImGuiKey_GamepadR2}, {B_LEFT, ImGuiKey_GamepadDpadLeft},
    {B_UP, ImGuiKey_GamepadDpadUp}, {B_RIGHT, ImGuiKey_GamepadDpadRight}, {B_DOWN, ImGuiKey_GamepadDpadDown},
};
static uint64_t pad_prev;   // buttons at the last frame; a button held when the menu opened counts once released
static int stick_dir = -1;  // the D-pad button the left stick holds, -1 none

// The left stick moves the cursor as the D-pad does (ImGui's own stick handling only scrolls the page): past half way
// it holds the D-pad direction of its larger axis, kept until that axis falls under 0.35; ImGui repeats a held one.
static int stick_to_dpad(int32_t lx, int32_t ly) {
    float x = lx / 32767.0f, y = ly / 32767.0f;   // y up
    float along = stick_dir == B_LEFT ? -x : stick_dir == B_RIGHT ? x : stick_dir == B_UP ? y : stick_dir == B_DOWN ? -y : 0;
    if (stick_dir >= 0 && along > 0.35f) return stick_dir;
    if (fmaxf(fabsf(x), fabsf(y)) < 0.5f) return -1;
    return fabsf(x) > fabsf(y) ? (x < 0 ? B_LEFT : B_RIGHT) : (y > 0 ? B_UP : B_DOWN);
}

static void pad_events(ImGuiIO &io, int reset) {
    uint64_t b;
    int32_t lx, ly;
    int have = input_pad_read(&b, &lx, &ly);
    if (have) io.BackendFlags |= ImGuiBackendFlags_HasGamepad;
    else io.BackendFlags &= ~ImGuiBackendFlags_HasGamepad;
    stick_dir = stick_to_dpad(lx, ly);
    if (stick_dir >= 0) b |= 1ull << stick_dir;
    if (reset) {
        pad_prev = b;
        return;
    }
    for (const auto &k : pad_keys) {
        uint64_t m = 1ull << k.bit;
        if ((b ^ pad_prev) & m) io.AddKeyEvent(k.key, (b & m) != 0);
    }
    pad_prev = b;
}

// ---- ImGui and its Vulkan back end (present path)
static int g_ctx_ok;              // context made
static std::atomic<int> g_failed; // set-up failed for good (the menu stays closed)
static int g_failed_flag() { return g_failed.load(std::memory_order_relaxed); }
static int g_vk_ok;               // back end initialised for g_vk_fmt
static VkFormat g_vk_fmt;
static float g_font_scale;        // the scale of the uploaded font atlas; 0 when none is uploaded
static float g_style_scale;       // the scale the style was last sized for
static ImGuiStyle g_base_style;   // the menu's style at 1080 lines
static uint64_t g_last_ns;
static uint64_t g_cost_ns, g_cost_frames;   // CPU time of layout and recording while open, logged per 600 frames

// Sizes are tuned for 1080 lines and follow the window's height. Under 720 lines at 100% display scale they stay at the
// 720 size; that floor grows with the window's DPI, so a small window on a 150% or 200% display (sizes are physical
// pixels) still gets text as large as the display scale asks for.
static float menu_scale(uint32_t h) {
    float least = 720.0f * (float)gfx_window_dpi() / 96.0f;
    return ((float)h >= least ? (float)h : least) / 1080.0f;
}

static int menu_theme_kind(void) {
    const char *v = cfg_value("NS2_MENU_THEME");
    if (!v || !*v) v = game_profile()->default_menu_theme;
    if (v && !strcmp(v, "starfox")) return mkw_theme::THEME_STARFOX;
    if (v && !strcmp(v, "storybook")) return mkw_theme::THEME_STORYBOOK;
    if (v && !strcmp(v, "tennis")) return mkw_theme::THEME_TENNIS;
    if (v && !strcmp(v, "light")) return mkw_theme::THEME_LIGHT;
    return mkw_theme::THEME_DARK;
}

// Switch 2 System Settings style (ui/theme.h): Tennis Court (default), Light, or Dark.
static void style_init(ImGuiStyle &s) {
    using namespace mkw_theme;
    int theme = menu_theme_kind();
    apply(theme);
    if (theme == THEME_LIGHT) ImGui::StyleColorsLight(&s);
    else ImGui::StyleColorsDark(&s);
    s.WindowRounding = 18; s.FrameRounding = 20; s.GrabRounding = 8; s.ChildRounding = 10; s.PopupRounding = 14;
    s.WindowPadding = ImVec2(28, 22); s.FramePadding = ImVec2(18, 9); s.ItemSpacing = ImVec2(14, 12);
    s.WindowBorderSize = 0; s.PopupBorderSize = 1; s.FrameBorderSize = 1; s.ScrollbarSize = 14; s.ScrollbarRounding = 7;
    ImVec4 *c = s.Colors;
    c[ImGuiCol_WindowBg] = v4(kPanel);
    c[ImGuiCol_ChildBg] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_PopupBg] = v4(kHeader);
    c[ImGuiCol_Border] = v4(kDivider);
    c[ImGuiCol_Text] = v4(kText);
    c[ImGuiCol_TextDisabled] = v4(kTextDim);
    c[ImGuiCol_FrameBg] = v4(kRowSel);
    c[ImGuiCol_Button] = v4(kRowSel);
    c[ImGuiCol_ButtonHovered] = v4(kButtonHover);
    c[ImGuiCol_ButtonActive] = v4(kButtonActive);
    c[ImGuiCol_NavCursor] = v4(kAccent);
    c[ImGuiCol_Separator] = v4(kDivider);
    c[ImGuiCol_ScrollbarBg] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_ScrollbarGrab] = v4(kScroll);
    c[ImGuiCol_ScrollbarGrabHovered] = v4(kTextDim);
    c[ImGuiCol_ScrollbarGrabActive] = v4(kAccent);
    c[ImGuiCol_ModalWindowDimBg] = ImVec4(0, 0, 0, 0.30f);
}

static void make_context(void) {
    ImGui::CreateContext();
    ImGuiIO &io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.LogFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad;
    io.BackendPlatformName = "ns2_menu";
    style_init(g_base_style);
    ImGui::GetStyle() = g_base_style;
    g_ctx_ok = 1;
}

static void vk_down(void) {
    if (!g_vk_ok) return;
    ImGui_ImplVulkan_Shutdown();
    g_vk_ok = 0;
    g_font_scale = 0;
}

static int vk_up(const MenuTarget *t) {
    if (g_vk_ok && g_vk_fmt == t->format) return 1;
    if (g_vk_ok) {   // the swapchain changed format: pipelines for the new one
        vk_queue_lock();
        vkQueueWaitIdle(t->queue);
        vk_queue_unlock();
        vk_down();
    }
    ImGui_ImplVulkan_InitInfo ii = {};
    ii.ApiVersion = VK_API_VERSION_1_3;
    ii.Instance = t->instance;
    ii.PhysicalDevice = t->phys;
    ii.Device = t->device;
    ii.QueueFamily = t->queue_family;
    ii.Queue = t->queue;
    ii.DescriptorPoolSize = 16;
    ii.MinImageCount = 2;
    ii.ImageCount = 8;   // vertex buffers rotate per recorded frame: headroom for 4x FrameGen + 4 frames in flight
    ii.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    ii.UseDynamicRendering = true;
    g_vk_fmt = t->format;
    ii.PipelineRenderingCreateInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    ii.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    ii.PipelineRenderingCreateInfo.pColorAttachmentFormats = &g_vk_fmt;
    if (!ImGui_ImplVulkan_Init(&ii)) return 0;
    g_vk_ok = 1;
    return 1;
}

// Roboto Medium (Latin, Cyrillic, dashes and quotes) at 26 px per 1080 lines, with the glyphs of the Japanese, Korean
// and Chinese language names merged in from a system font when there is one (each language is named in its own script).
// Made again when the window height changes; the old texture goes after the queue is idle (CreateFontsTexture).
static const ImWchar kRanges[] = {0x0020, 0x00FF, 0x0400, 0x052F, 0x2010, 0x2027, 0};
static const struct { const char *lang; UiTextId name; } kCjk[] = {
    {"ja", UI_MENU_LANGNAME_JA}, {"ko", UI_MENU_LANGNAME_KO}, {"zh-Hans", UI_MENU_LANGNAME_ZH_HANS},
    {"zh-Hant", UI_MENU_LANGNAME_ZH_HANT},
};

static uint32_t be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }

// 1 when Dear ImGui can take this font file: more than the 100 bytes AddFontFromMemoryTTF asserts on, every table of its
// directory inside the file (stb_truetype reads tables without bounds checks, so a cut-off file faults when the glyphs
// are made), and stb_truetype parses it. ImGui asserts on a font it cannot parse, and an assert ends the process with
// 0xc0000409 and no line in the log.
static int font_usable(const uint8_t *d, uint64_t n) {
    if (!d || n <= 100 || n > INT_MAX) return 0;
    int off = stbtt_GetFontOffsetForIndex(d, 0);
    if (off < 0 || (uint64_t)off + 12 > n) return 0;
    uint32_t tables = (uint32_t)d[off + 4] << 8 | d[off + 5];
    if ((uint64_t)off + 12 + 16ull * tables > n) return 0;
    for (uint32_t i = 0; i < tables; i++) {
        const uint8_t *r = d + off + 12 + 16 * i;
        if ((uint64_t)be32(r + 8) + be32(r + 12) > n) return 0;
    }
    stbtt_fontinfo fi;
    g_font_bad = 0;
    return stbtt_InitFont(&fi, d, off) && !g_font_bad;
}

extern "C" int menu_font_check(void) {
    uint64_t n = sizeof roboto_ttf;
    uint8_t *bad = (uint8_t *)malloc(n);
    if (!bad) return 0;
    memcpy(bad, roboto_ttf, n);
    uint32_t tables = (uint32_t)bad[4] << 8 | bad[5];
    for (uint32_t i = 0; i < tables; i++)
        if (!memcmp(bad + 12 + 16 * i, "cmap", 4)) memset(bad + 12 + 16 * i, 0, 4);   // no character map
    int ok = font_usable(roboto_ttf, n) && !font_usable(roboto_ttf, 4096) && !font_usable(roboto_ttf, 100) &&
             !font_usable(bad, n);
    memset(bad, 0, 4);             // an unknown font tag
    ok = ok && !font_usable(bad, n);
    free(bad);
    return ok;
}

static int fonts_up(float scale) {
    enum { N = sizeof kCjk / sizeof *kCjk };
    ImFontAtlas *fa = ImGui::GetIO().Fonts;
    fa->Clear();
    ImFontConfig fc;
    fc.FontDataOwnedByAtlas = false;
    fa->AddFontFromMemoryTTF((void *)roboto_ttf, (int)sizeof roboto_ttf, 26.0f * scale, &fc, kRanges);
    uint8_t *data[N] = {};
    ImVector<ImWchar> ranges[N];
    int merged = 0;
    for (int i = 0; i < N; i++) {
        char path[512];
        uint64_t size = 0;
        if (!plat_font_path(kCjk[i].lang, path, sizeof path) || !(data[i] = plat_file_read(path, &size))) continue;
        if (!font_usable(data[i], size)) {
            rt_log("menu: system font %s left out: the font parser cannot read it (%llu bytes)", path,
                   (unsigned long long)size);
            free(data[i]);
            data[i] = NULL;
            continue;
        }
        merged++;
        ImFontGlyphRangesBuilder b;
        b.AddText(ui_text_in("en", kCjk[i].name));
        b.BuildRanges(&ranges[i]);
        ImFontConfig mc;
        mc.MergeMode = true;
        mc.FontDataOwnedByAtlas = false;
        fa->AddFontFromMemoryTTF(data[i], (int)size, 26.0f * scale, &mc, ranges[i].Data);
    }
    vk_queue_lock();   // the upload submits on the queue and waits for it
    int ok = ImGui_ImplVulkan_CreateFontsTexture();
    vk_queue_unlock();
    fa->ClearInputData();   // the glyphs are in the texture: the font files and the pixels are not needed again
    fa->ClearTexData();
    for (uint8_t *d : data) free(d);
    rt_log("menu: font atlas at %.1f px, language names from %d of %d system fonts", 26.0f * scale, merged, (int)N);
    g_font_scale = ok ? scale : 0;
    return ok;
}

extern "C" void menu_vk_release(void) {
    if (g_ctx_ok) vk_down();
}

// ---- test hooks
// DKB_MENU_TEST=<frame>[:<frames per page>]: at that presented frame the menu opens on its first tab; each tab stays
// <frames per page> frames (default 30) and its last frame's swapchain image goes to DKB_MENU_TEST_DIR (default: the
// working directory) as menu-test-<frame>-<page>.png; after the last tab the menu closes.
// DKB_MENU_TEST_SET=<frame>:<key>=<value>[,<key>=<value>...][;<frame>:...]: cfg_set of each key (TOTK_ prefix
// optional) at that presented frame; changes live settings with no input, menu open or not. dkb.ini is written only by
// the pseudo-key SAVE=1 (cfg_save, as a row change does; a failed write shows the menu's save note).
enum { TAB_DISPLAY, TAB_GRAPHICS, TAB_SOUND, TAB_CONTROLS, TAB_SYSTEM, TAB_ADVANCED, TAB_COUNT };
enum { TEST_PAGE_FRAMES = 30, TEST_SETS = 16 };
struct TestSet { uint64_t frame; char key[64], value[64]; };
static struct {
    int parsed;
    uint64_t at;          // DKB_MENU_TEST frame; 0 none
    uint64_t per_page;
    uint64_t opened;      // the frame the hook opened the menu; 0 not yet
    int page;             // the tab being shot; -1 none
    TestSet sets[TEST_SETS];
    int n_sets, next_set; // DKB_MENU_TEST_SET, in frame order
} g_test = {0, 0, 0, 0, -1, {}, 0, 0};

static void test_parse(void) {
    g_test.parsed = 1;
    if (const char *e = cfg_get("NS2_MENU_TEST")) {
        long long at = atoll(e), per = 0;
        if (const char *c = strchr(e, ':')) per = atoll(c + 1);
        g_test.at = at > 0 ? (uint64_t)at : 0;
        g_test.per_page = per > 0 ? (uint64_t)per : TEST_PAGE_FRAMES;
    }
    const char *s = cfg_get("NS2_MENU_TEST_SET");
    while (s && *s) {   // groups "<frame>:<key>=<value>,..." separated by ';'
        char *end;
        unsigned long long f = strtoull(s, &end, 10);
        if (*end != ':') break;
        s = end + 1;
        while (*s && *s != ';' && g_test.n_sets < TEST_SETS) {
            size_t n = strcspn(s, ",;");
            const char *eq = (const char *)memchr(s, '=', n);
            if (eq) {
                TestSet &t = g_test.sets[g_test.n_sets++];
                t.frame = f;
                int kn = (int)(eq - s), vn = (int)(s + n - eq - 1);
                bool has_pfx = !strncmp(s, "NS2_", 4) || !strncmp(s, "YATMB_", 6) || !strncmp(s, "TOTK_", 5) ||
                               !strncmp(s, "DKB_", 4) || !strncmp(s, "MKW_", 4) || !strncmp(s, "MTF_", 4);
                snprintf(t.key, sizeof t.key, "%s%.*s", has_pfx ? "" : "NS2_", kn, s);
                snprintf(t.value, sizeof t.value, "%.*s", vn, eq + 1);
            }
            s += n;
            if (*s == ',') s++;
        }
        while (*s && *s != ';') s++;
        if (*s == ';') s++;
    }
    if (g_test.at || g_test.n_sets)
        rt_log("menu: test hook: open at frame %llu, %llu frames per page, %d settings changes",
               (unsigned long long)g_test.at, (unsigned long long)g_test.per_page, g_test.n_sets);
}

static void test_apply_sets(uint64_t frame) {
    for (; g_test.next_set < g_test.n_sets && g_test.sets[g_test.next_set].frame <= frame; g_test.next_set++) {
        const TestSet &t = g_test.sets[g_test.next_set];
        rt_log("menu: test hook: frame %llu: %s=%s", (unsigned long long)frame, t.key, t.value);
        if (!strcmp(t.key, "NS2_SAVE")) rt_log("menu: test hook: cfg_save %s", cfg_save() ? "wrote" : "failed");
        else cfg_set(t.key, t.value);
    }
}

// ---- the lists the Screen and Game tabs build
enum { MAX_GPUS = 8 };
static char g_gpu_names[MAX_GPUS][VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
static int g_gpu_n = -1;   // -1: not listed yet

// The Vulkan devices in vkEnumeratePhysicalDevices order, which TOTK_GPU_INDEX counts in (vk_device.c pick_device).
static void list_gpus(VkInstance inst) {
    if (g_gpu_n >= 0) return;
    VkPhysicalDevice pd[MAX_GPUS];
    uint32_t n = MAX_GPUS;
    if (vkEnumeratePhysicalDevices(inst, &n, pd) < 0) n = 0;   // VK_INCOMPLETE keeps the first MAX_GPUS
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pd[i], &p);
        snprintf(g_gpu_names[i], sizeof g_gpu_names[i], "%s", p.deviceName);
    }
    g_gpu_n = (int)n;
}

// Window sizes, by area: the common 16:9 and ultrawide sizes that fit the monitor, the 1920x1080 default and the current size.
static const int kSizes[][2] = {{1280, 720}, {1366, 768}, {1600, 900}, {1920, 1080}, {2560, 1080}, {2560, 1440},
                                {3840, 1080}, {3440, 1440}, {3200, 1800}, {5120, 1440}, {3840, 2160}, {5120, 2160},
                                {7680, 2160}, {6144, 3456}, {7680, 4320}};
enum { MAX_SIZES = sizeof kSizes / sizeof *kSizes + 1 };

static void row_window_size(void) {
    if (strcmp(cfg_value("NS2_FULLSCREEN"), "0") != 0) opt_disable_next(UI_MENU_WINDOWED_ONLY);
    int sz[MAX_SIZES][2], n = 0, mw = 0, mh = 0, cw = 0, ch = 0;
    int have = gfx_window_monitor_size(&mw, &mh);
    int cur_ok = sscanf(cfg_value("NS2_WINDOW_SIZE"), "%dx%d", &cw, &ch) == 2;
    bool listed = false;
    for (size_t i = 0; i < sizeof kSizes / sizeof *kSizes; i++) {
        int w = kSizes[i][0], h = kSizes[i][1];
        bool cur = cur_ok && w == cw && h == ch;
        if (have && (w > mw || h > mh) && !cur && !(w == 1920 && h == 1080)) continue;
        listed |= cur;
        sz[n][0] = w, sz[n][1] = h, n++;
    }
    if (cur_ok && !listed) {   // the current size where its area puts it
        int at = n;
        while (at > 0 && (long)sz[at - 1][0] * sz[at - 1][1] > (long)cw * ch) at--;
        memmove(sz[at + 1], sz[at], sizeof sz[0] * (n - at));
        sz[at][0] = cw, sz[at][1] = ch, n++;
    }
    char vals[MAX_SIZES][24], shown[MAX_SIZES][32];
    const char *pv[MAX_SIZES], *pn[MAX_SIZES];
    for (int i = 0; i < n; i++) {
        snprintf(vals[i], sizeof vals[i], "%dx%d", sz[i][0], sz[i][1]);
        snprintf(shown[i], sizeof shown[i], "%d × %d", sz[i][0], sz[i][1]);   // U+00D7, the multiplication sign
        pv[i] = vals[i];
        pn[i] = shown[i];
    }
    opt_choice_list("NS2_WINDOW_SIZE", UI_MENU_WINDOW_SIZE, pv, pn, n, UI_MENU_WINDOW_SIZE_DESC);
}

static void row_gpu(void) {
    const char *vals[MAX_GPUS + 1], *names[MAX_GPUS + 1];
    vals[0] = "";
    names[0] = menu_text(UI_MENU_GPU_AUTO);
    for (int i = 0; i < g_gpu_n; i++) {
        vals[i + 1] = g_gpu_names[i];
        names[i + 1] = g_gpu_names[i];
    }
    int cur = -1;
    const char *gn = cfg_get("NS2_GPU_NAME");
    if (!gn || !*gn) {
        const char *gi = cfg_get("NS2_GPU_INDEX");
        if (gi && *gi) {
            int idx = atoi(gi);
            if (idx >= 0 && idx < g_gpu_n) cur = idx + 1;
        }
    }
    opt_choice_list("NS2_GPU_NAME", UI_MENU_GPU, vals, names, g_gpu_n + 1, UI_MENU_GPU_DESC, cur);
}

// The game language: one entry per language TotK ships (a Switch code that names it), each under its own name. The
// Switch's Portuguese is not among them.
static void row_game_lang(void) {
    static const struct { const char *code; UiTextId name; } langs[] = {
        {"en-US", UI_MENU_LANGNAME_EN}, {"ja", UI_MENU_LANGNAME_JA}, {"fr", UI_MENU_LANGNAME_FR},
        {"de", UI_MENU_LANGNAME_DE}, {"it", UI_MENU_LANGNAME_IT}, {"es", UI_MENU_LANGNAME_ES},
        {"nl", UI_MENU_LANGNAME_NL}, {"pt-BR", UI_MENU_LANGNAME_PT_BR}, {"ru", UI_MENU_LANGNAME_RU},
        {"zh-Hans", UI_MENU_LANGNAME_ZH_HANS}, {"zh-Hant", UI_MENU_LANGNAME_ZH_HANT}, {"ko", UI_MENU_LANGNAME_KO},
    };
    enum { N = sizeof langs / sizeof *langs + 1 };
    const char *vals[N], *names[N];
    int n = 0;
    vals[n] = "";
    names[n] = menu_text(UI_MENU_GAME_LANG_AUTO);
    n++;
    const char *now = cfg_value("NS2_LANG");
    int cur = *now ? -1 : 0;
    int skip_ru = game_profile_has(GAME_QUIRK_NO_RU);
    int show_pt_br = game_profile_has(GAME_QUIRK_PT_BR);
    for (int i = 0; i < (int)(sizeof langs / sizeof *langs); i++) {
        if (skip_ru && !strcmp(langs[i].code, "ru")) continue;
        if (!show_pt_br && !strcmp(langs[i].code, "pt-BR")) continue;
        vals[n] = langs[i].code;
        names[n] = menu_text(langs[i].name);
        if (*now && !strcmp(ui_text_lang(now), ui_text_lang(vals[n]))) cur = n;   // en-GB is English too
        n++;
    }
    opt_choice_list("NS2_LANG", UI_MENU_GAME_LANG, vals, names, n, UI_MENU_GAME_LANG_DESC, cur);
}

// The frame limit (frame_rate.c): full unlocked Switch 2 PC rates up to 240 Hz or Monitor Match.
static void row_fps_limit() {
    static const char *const vals[] = {"30", "60", "90", "120", "144", "165", "240", "display"};
    static char disp_lbl[48];
    double hz = gfx_window_refresh_hz();
    if (hz > 1.0) snprintf(disp_lbl, sizeof disp_lbl, "Match Display (%.0f Hz)", hz);
    else snprintf(disp_lbl, sizeof disp_lbl, "Match Display Refresh");
    const char *names[] = {"30 FPS", "60 FPS", "90 FPS", "120 FPS", "144 FPS", "165 FPS", "240 FPS", disp_lbl};
    enum { N = sizeof vals / sizeof *vals };
    const char *set = cfg_get("NS2_FPS_LIMIT"), *old = cfg_get("NS2_FPS60");
    int cur = -1;
    if (!set || !*set) {
        cur = (old && !strcmp(old, "0")) ? 0 : 1;
    } else {
        for (int i = 0; i < N; i++)
            if (!strcasecmp(vals[i], set)) cur = i;
    }
    opt_choice_list("NS2_FPS_LIMIT", UI_MENU_FPS_LIMIT, vals, names, N, UI_MENU_FPS_LIMIT_DESC, cur);
}

// The menu's name of a TOTK_VK_PRESENT mode (gfx_window_present_mode); NULL for another.
static const char *present_name(const char *mode) {
    static const struct { const char *mode; UiTextId name; } names[] = {
        {"mailbox", UI_MENU_PRESENT_MAILBOX}, {"fifo", UI_MENU_PRESENT_VSYNC}, {"immediate", UI_MENU_PRESENT_IMMEDIATE},
    };
    for (const auto &n : names)
        if (!strcmp(n.mode, mode)) return menu_text(n.name);
    return nullptr;
}

// "in use: VSync" under the Presentation value when the swapchain got another mode than the setting (a driver without
// mailbox gets fifo); NULL when they agree or before the first swapchain.
static const char *present_note(void) {
    const char *got = gfx_window_present_mode(), *name = present_name(got);
    if (!*got || !strcmp(got, cfg_value("NS2_VK_PRESENT")) || !name) return nullptr;
    static char note[96];
    snprintf(note, sizeof note, menu_text(UI_MENU_PRESENT_IN_USE), name);
    return note;
}

// ---- the tabs
// Colour adjustment (vk_color.c): a profile writes the four values (STS78721's presets, issue #136); moving one of them
// makes the profile Custom.
static void rows_color(void) {
    static const struct { const char *name, *b, *c, *s, *g; } presets[] = {
        {"default", "0", "100", "100", "1"}, {"vivid", "0", "115", "135", "0.95"}, {"clarity", "2", "110", "115", "1"}};
    static const UiTextId names[] = {UI_MENU_COLOR_DEFAULT, UI_MENU_COLOR_VIVID, UI_MENU_COLOR_CLARITY,
                                     UI_MENU_COLOR_CUSTOM};
    opt_group(UI_MENU_COLOR);
    if (opt_choice("NS2_COLOR_PRESET", UI_MENU_COLOR_PRESET, names, 4, UI_MENU_COLOR_PRESET_DESC)) {
        const char *p = cfg_value("NS2_COLOR_PRESET");
        for (const auto &e : presets)
            if (!strcmp(p, e.name)) {
                cfg_set("NS2_COLOR_BRIGHTNESS", e.b), cfg_set("NS2_COLOR_CONTRAST", e.c);
                cfg_set("NS2_COLOR_SATURATION", e.s), cfg_set("NS2_COLOR_GAMMA", e.g);
                cfg_save();
            }
    }
    bool moved = opt_slider("NS2_COLOR_BRIGHTNESS", UI_MENU_COLOR_BRIGHTNESS, -30, 30, UI_MENU_COLOR_BRIGHTNESS_DESC, 1,
                            "%+.0f %%");
    moved |= opt_slider("NS2_COLOR_CONTRAST", UI_MENU_COLOR_CONTRAST, 70, 150, UI_MENU_COLOR_CONTRAST_DESC, 5, "%.0f %%");
    moved |= opt_slider("NS2_COLOR_SATURATION", UI_MENU_COLOR_SATURATION, 50, 200, UI_MENU_COLOR_SATURATION_DESC, 5,
                        "%.0f %%");
    moved |= opt_slider("NS2_COLOR_GAMMA", UI_MENU_COLOR_GAMMA, 0.8f, 1.2f, UI_MENU_COLOR_GAMMA_DESC, 0.02f, "%.2f");
    if (moved && strcmp(cfg_value("NS2_COLOR_PRESET"), "custom")) {
        cfg_set("NS2_COLOR_PRESET", "custom");
        cfg_save();
    }
}

static void row_rumble(void) {
    static const char *const vals[] = {"0", "70", "130", "200"};
    const char *names[] = {menu_text(UI_MENU_OFF), menu_text(UI_MENU_RUMBLE_LOW),
                           menu_text(UI_MENU_RUMBLE_NORMAL), menu_text(UI_MENU_RUMBLE_STRONG)};
    int cur = 2;
    int v = cfg_int("NS2_RUMBLE_STRENGTH");
    if (v <= 0) cur = 0;
    else if (v <= 90) cur = 1;
    else if (v <= 160) cur = 2;
    else cur = 3;
    opt_choice_list("NS2_RUMBLE_STRENGTH", UI_MENU_RUMBLE, vals, names, 4, UI_MENU_RUMBLE_DESC, cur);
}

// HDR10 output (hdr.h): the engine tone maps the scene for the display's peak itself.
static void rows_hdr(void) {
    if (!hdr_supported()) return;
    opt_group(UI_MENU_HDR_GROUP);
    static const UiTextId onoff[] = {UI_MENU_OFF, UI_MENU_ON};
    opt_choice("NS2_HDR", UI_MENU_HDR, onoff, 2, UI_MENU_HDR_DESC,
               hdr_display() == 0 && !strcmp(cfg_value("NS2_HDR"), "on") ? menu_text(UI_MENU_HDR_NO_DISPLAY) : nullptr);
    opt_slider("NS2_HDR_PEAK", UI_MENU_HDR_PEAK, 400, 4000, UI_MENU_HDR_PEAK_DESC, 50, "%.0f nits");
    opt_slider("NS2_HDR_PAPER_WHITE", UI_MENU_HDR_PAPER, 80, 500, UI_MENU_HDR_PAPER_DESC, 5, "%.0f nits");
    opt_slider("NS2_HDR_UI_BRIGHTNESS", UI_MENU_HDR_UI, 80, 500, UI_MENU_HDR_UI_DESC, 5, "%.0f nits");
}

// Native stereoscopic 3D (stereo.h), all of it live
static void rows_stereo(void) {
    if (!stereo_supported()) return;
    opt_group(UI_MENU_STEREO_GROUP);
    static const char *const vals[] = {"off", "sbs", "ou", "leia"};
    const char *names[] = {menu_text(UI_MENU_OFF), menu_text(UI_MENU_STEREO_SBS), menu_text(UI_MENU_STEREO_OU),
                           menu_text(UI_MENU_STEREO_LEIA)};
    const char *note = nullptr;
    if (stereo_leia_chosen()) {
        const LeiaState st = leia_state();
        if (st == LEIA_NO_DISPLAY || leia_flat()) note = menu_text(UI_MENU_STEREO_NO_DISPLAY);
        else if (st == LEIA_NO_INTEROP) note = menu_text(UI_MENU_STEREO_NO_INTEROP);
        else if (st == LEIA_NO_RUNTIME || st == LEIA_NO_SERVICE) note = menu_text(UI_MENU_STEREO_NO_RUNTIME);
    }
    opt_choice_list("NS2_STEREO", UI_MENU_STEREO, vals, names, 4, UI_MENU_STEREO_DESC, -1, note);
    opt_slider("NS2_STEREO_DEPTH", UI_MENU_STEREO_DEPTH, 0, 100, UI_MENU_STEREO_DEPTH_DESC, 5, "%.0f");
    opt_slider("NS2_STEREO_CONVERGENCE", UI_MENU_STEREO_CONV, 25, 400, UI_MENU_STEREO_CONV_DESC, 5, "%.0f %%");
    opt_slider("NS2_STEREO_UI_DEPTH", UI_MENU_STEREO_UI, -50, 50, UI_MENU_STEREO_UI_DESC, 5, "%.0f");
    opt_toggle("NS2_STEREO_SWAP", UI_MENU_STEREO_SWAP, UI_MENU_STEREO_SWAP_DESC);
}

static void tab_display(float scale) {
    opt_begin("##display", scale);
    static const UiTextId mode[] = {UI_MENU_MODE_DOCKED, UI_MENU_MODE_HANDHELD};
    if (opt_choice("NS2_OPERATION_MODE", UI_MENU_OPERATION_MODE, mode, 2, UI_MENU_CONSOLE_MODE_DESC)) {
        res_apply_live();
        cfg_save();
    }
    static const char *const fs_vals[] = {"0", "1", "2"};
    static const char *const fs_names[] = {"Windowed", "Fullscreen", "Borderless (DWM-Safe)"};
    opt_choice_list("NS2_FULLSCREEN", UI_MENU_FULLSCREEN, fs_vals, fs_names, 3, UI_MENU_FULLSCREEN_DESC);
    row_window_size();
    static const UiTextId present[] = {UI_MENU_PRESENT_MAILBOX, UI_MENU_PRESENT_VSYNC, UI_MENU_PRESENT_IMMEDIATE};
    opt_choice("NS2_VK_PRESENT", UI_MENU_PRESENT, present, 3, UI_MENU_PRESENT_DESC, present_note());
    row_fps_limit();
    static const UiTextId perf[] = {UI_MENU_PERF_OFF, UI_MENU_PERF_FPS, UI_MENU_PERF_FULL};
    opt_choice("NS2_PERF_OVERLAY", UI_MENU_PERF_OVERLAY, perf, 3, UI_MENU_PERF_OVERLAY_DESC);
    rows_hdr();
    rows_stereo();
    rows_color();
    opt_end();
}

static double g_perf_base_fps = 0.0;
static double g_perf_fg_out_fps = 0.0;
static int g_perf_fg_mult_active = 1;
static uint64_t g_perf_fsr_fg_last = 0;
static uint64_t g_perf_xefg_last = 0;

static const char *fg_status_note(void) {
    static char note[128];
    if (stereo_active()) return strcmp(cfg_value("NS2_FG_MODE"), "off") ? "Off while 3D is on" : nullptr;
    if (vk_fsr_fg_active()) {
        const char *fv = vk_fsr_fg_version_str();
        uint64_t gf = vk_fsr_fg_generated_frames();
        if (g_perf_fg_mult_active > 1 && g_perf_fg_out_fps > 1.0)
            snprintf(note, sizeof note, "AMD FSR FG %s · %.0f FPS (2x · %.0f base · %llu gen)",
                     fv && fv[0] ? fv : "Vulkan", g_perf_fg_out_fps, g_perf_base_fps, (unsigned long long)gf);
        else
            snprintf(note, sizeof note, "AMD FSR FG %s · active (2x · %llu gen)",
                     fv && fv[0] ? fv : "Vulkan", (unsigned long long)gf);
        return note;
    }
    if (vk_xefg_active()) {
        const char *xv = vk_xefg_version_str();
        int xm = vk_xefg_active_multiplier();
        uint64_t xgen = vk_xefg_generated_frames();
        if (g_perf_fg_mult_active > 1 && g_perf_fg_out_fps > 1.0)
            snprintf(note, sizeof note, "Intel XeSS-FG%s%s · %.0f FPS (%dx · %.0f base · %llu gen)",
                     xv && xv[0] ? " v" : "", xv && xv[0] ? xv : "", g_perf_fg_out_fps, xm, g_perf_base_fps,
                     (unsigned long long)xgen);
        else
            snprintf(note, sizeof note, "Intel XeSS-FG%s%s %dx active (%llu gen)",
                     xv && xv[0] ? " v" : "", xv && xv[0] ? xv : "", xm, (unsigned long long)xgen);
        return note;
    }
    if (vk_dlss_interposing() && (vk_fsr_fg_wanted() || vk_xefg_wanted())) {
        snprintf(note, sizeof note, "Restart required to switch from Streamline DLSS (or use Optical Flow)");
        return note;
    }
    return nullptr;
}

static void rows_dlss5(void) {
#ifdef _WIN32
    if (!vk_gpu_is_nvidia()) return;
    opt_group(UI_MENU_DLSS5_GROUP);
    const DlssNrState st = vk_dlssnr_state();
    const bool sr = vk_fsr4_wanted() ? vk_fsr4_available() : vk_xess_wanted() ? vk_xess_available() : vk_dlss_available();
    const bool on = !strcmp(cfg_value("NS2_DLSS5"), "on");
    if (st == DLSSNR_NO_FILE) opt_disable_next(UI_MENU_DLSS5_NO_FILE);
    else if (st == DLSSNR_NO_GPU) opt_disable_next(UI_MENU_DLSS5_NO_GPU);
    static const UiTextId onoff[] = {UI_MENU_OFF, UI_MENU_ON};
    opt_choice("NS2_DLSS5", UI_MENU_DLSS5, onoff, 2, UI_MENU_DLSS5_DESC,
               st == DLSSNR_FAILED ? menu_text(UI_MENU_DLSS5_FAILED) : on && !sr ? menu_text(UI_MENU_DLSS5_NO_SR) : nullptr);
    if (!on || st == DLSSNR_NO_FILE || st == DLSSNR_NO_GPU) return;
    static const char *const sv[] = {"default", "natural", "cinematic"}, *const sn[] = {"Default", "Natural", "Cinematic"};
    opt_choice_list("NS2_DLSS5_STYLE", UI_MENU_DLSS5_STYLE, sv, sn, 3, UI_MENU_DLSS5_STYLE_DESC);
    static const char *const pv[] = {"auto", "1", "2", "3"}, *const pn[] = {"Auto", "1", "2", "3"};
    opt_choice_list("NS2_DLSS5_PRESET", UI_MENU_DLSS5_PRESET, pv, pn, 4, UI_MENU_DLSS5_PRESET_DESC);
    opt_slider("NS2_DLSS5_INTENSITY", UI_MENU_DLSS5_INTENSITY, 0, 200, UI_MENU_DLSS5_INTENSITY_DESC, 5, "%.0f %%");
    opt_slider("NS2_DLSS5_STRUCTURE", UI_MENU_DLSS5_STRUCTURE, 0, 200, UI_MENU_DLSS5_STRUCTURE_DESC, 5, "%.0f %%");
    opt_slider("NS2_DLSS5_TONE", UI_MENU_DLSS5_TONE, 0, 200, UI_MENU_DLSS5_TONE_DESC, 5, "%.0f %%");
#endif
}

static void tab_graphics(float scale) {
    opt_begin("##graphics", scale);
    {
        static const char *const vals[] = {"original", "720", "900", "1080", "1440", "2160", "3456", "4320"};
        const char *names[] = {menu_text(UI_MENU_RESOLUTION_ORIGINAL), "720p", "900p", "1080p", "1440p", "2160p (4K)",
                               "3456p (6K)", "4320p (8K)"};
        int n = game_profile_has(GAME_QUIRK_UE5_CVAR_RES) ? 8 : 6;   // the other engines' hooks end at 2160 lines
        opt_choice_list("NS2_RESOLUTION", UI_MENU_RESOLUTION, vals, names, n, UI_MENU_RESOLUTION_DESC);
    }
    if (game_profile_has(GAME_QUIRK_UE5_CVAR_RES)) {
        static const char *const asp_vals[] = {"fit", "auto", "window", "16:9", "21:9", "32:9", "16:10", "stretch"};
        static const char *const asp_names[] = {"16:9 (Fit)", "Auto (Display)", "Window", "16:9", "21:9 Ultrawide",
                                                "32:9 Super Ultrawide", "16:10", "Stretch"};
        opt_choice_list("NS2_ASPECT", UI_MENU_ASPECT, asp_vals, asp_names, 8, UI_MENU_ASPECT_DESC);
        static const char *const hud_vals[] = {"16:9", "edges"};
        static const char *const hud_names[] = {"16:9 area", "Screen edges"};
        opt_choice_list("NS2_HUD_POSITION", UI_MENU_HUD_POSITION, hud_vals, hud_names, 2, UI_MENU_HUD_POSITION_DESC);
    } else {
        static const char *const asp_vals[] = {"fit", "stretch"};
        static const char *const asp_names[] = {"16:9 (Fit)", "Stretch"};
        opt_choice_list("NS2_ASPECT", UI_MENU_ASPECT, asp_vals, asp_names, 2, UI_MENU_ASPECT_DESC);
    }
    if (!game_profile_has(GAME_QUIRK_VGAME_CVAR_RES)) {
        static const char *const rs_vals[] = {"game", "33", "50", "58", "67", "75", "85", "100", "125", "150"};
        static const char *const rs_names[] = {"Game Default", "33% (Ultra Perf)", "50% (Performance)", "58% (Balanced)",
                                               "67% (Quality)", "75% (Ultra Quality)", "85%", "100% (Native)", "125% (SSAA)", "150% (SSAA)"};
        opt_choice_list("NS2_RENDER_SCALE", UI_MENU_RENDER_SCALE, rs_vals, rs_names, 10, UI_MENU_RENDER_SCALE_DESC);
    }
    {
        static const char *const vals[] = {"game", "2", "4", "8", "16"};
        const char *names[] = {menu_text(UI_MENU_ANISO_GAME), "2x", "4x", "8x", "16x"};
        opt_choice_list("NS2_ANISO", UI_MENU_ANISO, vals, names, 5, UI_MENU_ANISO_DESC);
    }
    {
        const char *u = cfg_value("NS2_UPSCALER");
#ifdef _WIN32
        bool show_dlss = vk_gpu_is_nvidia() || !strcmp(u, "dlss");
        bool show_xess = true;
#else
        bool show_dlss = !strcmp(u, "dlss");
        bool show_xess = !strcmp(u, "xess");
#endif
        const char *up_vals[10], *up_names[10];
        int up_n = 0;
        up_vals[up_n] = "fsr";      up_names[up_n++] = "AMD FSR 1.0";
        up_vals[up_n] = "fsr4";     up_names[up_n++] = "AMD FSR 4 (4.1.2)";
        up_vals[up_n] = "fsr3";     up_names[up_n++] = "AMD FSR 3.1";
        if (show_dlss) {
            up_vals[up_n] = "dlss"; up_names[up_n++] = "NVIDIA DLSS (Streamline)";
        }
        if (show_xess) {
            up_vals[up_n] = "xess"; up_names[up_n++] = "Intel XeSS 2";
        }
        up_vals[up_n] = "nis";      up_names[up_n++] = "NVIDIA NIS";
        up_vals[up_n] = "mako";     up_names[up_n++] = "MAKO Scaler";
        up_vals[up_n] = "bilinear"; up_names[up_n++] = "Bilinear";
        up_vals[up_n] = "off";      up_names[up_n++] = "Off";
        opt_choice_list("NS2_UPSCALER", UI_MENU_UPSCALER, up_vals, up_names, up_n, UI_MENU_UPSCALER_DESC);
        bool is_temporal = !strcmp(u, "dlss") || !strcmp(u, "fsr4") || !strcmp(u, "fsr3") || !strcmp(u, "xess");
        if (is_temporal) {
            static const char *const dp_vals[] = {"native", "ultra_quality", "quality", "balanced", "performance", "ultra_performance"};
            static const char *const dp_names[] = {"Native AA / DLAA (100%)", "Ultra Quality (77%)", "Quality (67%)",
                                                   "Balanced (58%)", "Performance (50%)", "Ultra Performance (33%)"};
            opt_choice_list("NS2_UPSCALER_PRESET", UI_MENU_UPSCALE_PRESET, dp_vals, dp_names, 6, UI_MENU_UPSCALE_PRESET_DESC);
        }
        if (!strcmp(u, "dlss")) {
            static const char *const dm_vals[] = {"auto", "transformer2", "transformer", "cnn"};
            static const char *const dm_names[] = {"Auto", "Transformer 2 (DLSS 4.5 M/L)", "Transformer (DLSS 4 K)", "CNN (Preset F)"};
            opt_choice_list("NS2_DLSS_MODEL", UI_MENU_DLSS_MODEL, dm_vals, dm_names, 4, UI_MENU_DLSS_MODEL_DESC);
        } else if (!strcmp(u, "fsr4")) {
            static const char *const fm_vals[] = {"auto", "lite"};
            static const char *const fm_names[] = {"Auto (GPU Optimal)", "INT8 Lite (Handheld / Fast)"};
            opt_choice_list("NS2_FSR4_MODEL", UI_MENU_FSR4_MODEL, fm_vals, fm_names, 2, UI_MENU_FSR4_MODEL_DESC);
        }
        if (!strcmp(u, "fsr4") || !strcmp(u, "fsr3") || !strcmp(u, "fsr") || !strcmp(u, "nis") || !strcmp(u, "mako")) {
            opt_slider("NS2_SHARPNESS", UI_MENU_SHARPNESS, 0, 100, UI_MENU_SHARPNESS_DESC, 5, "%.0f %%");
        }
    }
    {
        const char *cur_fg = cfg_value("NS2_FG_MODE");
#ifdef _WIN32
        bool show_dlss_fg = vk_gpu_is_rtx40_plus() || vk_dlssg_available() || !strcmp(cur_fg, "dlss_fg");
        bool show_fsr_fg = true;
        bool show_xefg = true;
#else
        bool show_dlss_fg = !strcmp(cur_fg, "dlss_fg");
        bool show_fsr_fg = vk_fsr_fg_available() || !strcmp(cur_fg, "fsr3_fg");
        bool show_xefg = vk_xefg_available() || !strcmp(cur_fg, "xefg");
#endif
        const char *fg_vals[5], *fg_names[5];
        int fg_n = 0;
        fg_vals[fg_n] = "off";          fg_names[fg_n++] = "Off";
        if (show_dlss_fg) {
            fg_vals[fg_n] = "dlss_fg";  fg_names[fg_n++] = "NVIDIA DLSS FG (Streamline)";
        }
        if (show_fsr_fg) {
            fg_vals[fg_n] = "fsr3_fg";  fg_names[fg_n++] = "AMD FSR FG (4.0/3.1 Vulkan)";
        }
        if (show_xefg) {
            fg_vals[fg_n] = "xefg";     fg_names[fg_n++] = "Intel XeSS-FG (DX12 Interop)";
        }
        fg_vals[fg_n] = "optical_flow"; fg_names[fg_n++] = "Optical Flow (GPU)";
        int cur_idx = 0;
        if (cur_fg && strcmp(cur_fg, "off") != 0) {
            bool matched = false;
            for (int i = 1; i < fg_n; i++) {
                if (!strcmp(cur_fg, fg_vals[i])) { cur_idx = i; matched = true; break; }
            }
            if (!matched) {
                if (!strcmp(cur_fg, "fsr4_fg") || !strcmp(cur_fg, "fsr_fg")) {
                    for (int i = 1; i < fg_n; i++)
                        if (!strcmp(fg_vals[i], "fsr3_fg")) { cur_idx = i; matched = true; break; }
                } else if (!strcmp(cur_fg, "xess_fg")) {
                    for (int i = 1; i < fg_n; i++)
                        if (!strcmp(fg_vals[i], "xefg")) { cur_idx = i; matched = true; break; }
                }
                if (!matched) cur_idx = fg_n - 1;
            }
        }
        opt_choice_list("NS2_FG_MODE", UI_MENU_FG_MODE, fg_vals, fg_names, fg_n, UI_MENU_FG_MODE_DESC, cur_idx,
                        fg_status_note());
        cur_fg = cfg_value("NS2_FG_MODE");
        if (cur_idx > 0) {
            bool is_dlss_fg = !strcmp(fg_vals[cur_idx], "dlss_fg");
            bool is_fsr_fg = !strcmp(fg_vals[cur_idx], "fsr3_fg");
            bool is_xefg = !strcmp(fg_vals[cur_idx], "xefg");
            if (!is_fsr_fg && !vk_fsr_fg_active()) {
                if (is_dlss_fg && (vk_gpu_is_rtx50() || vk_dlssg_max_mult() >= 6)) {
                    static const char *const mult_vals[] = {"2x", "3x", "4x", "6x"};
                    static const char *const mult_names[] = {"2x (2x FPS)", "3x (3x FPS)", "4x (4x FPS)", "6x (RTX 50 MFG)"};
                    opt_choice_list("NS2_FG_MULT", UI_MENU_FG_MULT, mult_vals, mult_names, 4, UI_MENU_FG_MULT_DESC);
                } else {
                    static const char *const mult_vals[] = {"2x", "3x", "4x"};
                    static const char *const mult_names[] = {"2x (2x FPS)", "3x (3x FPS)", "4x (4x FPS)"};
                    opt_choice_list("NS2_FG_MULT", UI_MENU_FG_MULT, mult_vals, mult_names, 3, UI_MENU_FG_MULT_DESC);
                }
            }
            if (!is_dlss_fg && !is_fsr_fg && !is_xefg)
                opt_slider("NS2_FG_FLOW", UI_MENU_FG_FLOW, 10, 100, UI_MENU_FG_FLOW_DESC, 5, "%.0f %%");
        }
        if (vk_has_reflex()) {
            const bool fg_forces_reflex = !strcmp(cur_fg, "dlss_fg") && !strcmp(cfg_value("NS2_REFLEX"), "off");
            static const char *const ref_vals[] = {"off", "on", "boost"};
            static const char *const ref_names[] = {"Off", "On", "On + Boost"};
            opt_choice_list("NS2_REFLEX", UI_MENU_REFLEX, ref_vals, ref_names, 3, UI_MENU_REFLEX_DESC,
                            fg_forces_reflex ? 1 : -1,
                            fg_forces_reflex ? "auto-engaged with DLSS Frame Gen" : nullptr);
        }
        if (vk_has_amd_antilag()) {
            static const char *const al_vals[] = {"off", "on"};
            static const char *const al_names[] = {"Off", "On"};
            opt_choice_list("NS2_ANTILAG2", UI_MENU_ANTILAG2, al_vals, al_names, 2, UI_MENU_ANTILAG2_DESC);
        }
        if (vk_xell_available() || vk_gpu_is_intel() || !strcmp(cur_fg, "xefg") || !strcmp(cur_fg, "xess_fg")) {
            const bool fg_forces_xell = (!strcmp(cur_fg, "xefg") || !strcmp(cur_fg, "xess_fg")) && !strcmp(cfg_value("NS2_XELL"), "off");
            static const char *const xl_vals[] = {"off", "on"};
            static const char *const xl_names[] = {"Off", "On"};
            opt_choice_list("NS2_XELL", UI_MENU_XELL, xl_vals, xl_names, 2, UI_MENU_XELL_DESC,
                            fg_forces_xell ? 1 : -1,
                            fg_forces_xell ? "auto-engaged with Intel XeSS Frame Gen" : nullptr);
        }
    }
    opt_toggle("NS2_FRAMEWARP", UI_MENU_FRAMEWARP, UI_MENU_FRAMEWARP_DESC);
    if (cfg_bool("NS2_FRAMEWARP")) {
        static const char *const fw_vals[] = {"auto", "rstick", "steer", "demo"};
        static const char *const fw_names[] = {"Auto", "Camera stick", "Left stick", "Demo sweep"};
        opt_choice_list("NS2_FRAMEWARP_MODE", UI_MENU_FRAMEWARP_MODE, fw_vals, fw_names, 4, UI_MENU_FRAMEWARP_MODE_DESC);
    }
    rows_dlss5();
    opt_end();
}

static void tab_sound(float scale) {
    opt_begin("##sound", scale);
    opt_slider("NS2_VOLUME", UI_MENU_VOLUME, 0, 100, UI_MENU_VOLUME_DESC, 5, "%.0f %%");
    static const UiTextId channels[] = {UI_MENU_CHANNELS_AUTO, UI_MENU_CHANNELS_STEREO, UI_MENU_CHANNELS_51};
    opt_choice("NS2_AUDIO_CHANNELS", UI_MENU_AUDIO_CHANNELS, channels, 3, UI_MENU_AUDIO_CHANNELS_DESC);
    opt_end();
}

static const char *pad_layout_note(void) {
    bool want = !strcasecmp(cfg_value("NS2_PAD_LAYOUT"), "xbox_prompts");
    if (want && !romfs_xbox_prompts_ready()) return menu_text(UI_MENU_PAD_LAYOUT_PROMPTS_MISSING);
    if (want != (romfs_xbox_prompts_active() != 0)) return menu_text(UI_MENU_PAD_LAYOUT_PROMPTS_RESTART);
    int got = input_pad_layout();
    if (got < 0 || strcmp(cfg_value("NS2_PAD_LAYOUT"), "auto")) return nullptr;
    static char note[96];
    snprintf(note, sizeof note, menu_text(UI_MENU_PAD_LAYOUT_IN_USE),
             menu_text(got == PAD_LAYOUT_XBOX ? UI_MENU_PAD_LAYOUT_XBOX : UI_MENU_PAD_LAYOUT_NINTENDO));
    return note;
}

static void tab_controls(float scale) {
    opt_begin("##controls", scale);
    static const UiTextId layout[] = {UI_MENU_PAD_LAYOUT_AUTO, UI_MENU_PAD_LAYOUT_NINTENDO, UI_MENU_PAD_LAYOUT_XBOX,
                                      UI_MENU_PAD_LAYOUT_XBOX_PROMPTS};
    opt_choice("NS2_PAD_LAYOUT", UI_MENU_PAD_LAYOUT, layout, 4, UI_MENU_PAD_LAYOUT_DESC, pad_layout_note());
    static const UiTextId backend[] = {UI_MENU_PAD_BACKEND_AUTO, UI_MENU_PAD_BACKEND_XINPUT, UI_MENU_PAD_BACKEND_ALL};
    opt_choice("NS2_PAD_BACKEND", UI_MENU_PAD_BACKEND, backend, 3, UI_MENU_PAD_BACKEND_DESC);
    row_rumble();
    opt_toggle("NS2_MOTION", UI_MENU_MOTION, UI_MENU_MOTION_DESC);
    opt_slider("NS2_STICK_DEADZONE", UI_MENU_STICK_DEADZONE, 0, 50, UI_MENU_STICK_DEADZONE_DESC, 1, "%.0f %%");
    opt_toggle("NS2_DUALSENSE", UI_MENU_DUALSENSE, UI_MENU_DUALSENSE_DESC);
    if (cfg_bool("NS2_DUALSENSE")) {
        opt_toggle("NS2_DUALSENSE_HAPTICS", UI_MENU_DUALSENSE_HAPTICS, UI_MENU_DUALSENSE_HAPTICS_DESC);
        opt_toggle("NS2_DUALSENSE_TRIGGERS", UI_MENU_DUALSENSE_TRIGGERS, UI_MENU_DUALSENSE_TRIGGERS_DESC);
    }
    binds_rows(scale);
    opt_end();
    binds_after_page();
}

// ---- System: languages, theme, and the reset of every setting (with a confirmation)
static bool g_modal;   // the reset confirmation is open: B and Esc close it, not the menu; L / R stay on the page

static void reset_all(void) {
    const char *keys[160];
    int n = 0;
    for (const CfgMeta *m; n < 160 && (m = cfg_meta_at(n)); n++) keys[n] = m->key;
    int done = cfg_reset(keys, n);
    opt_save_soon();
    rt_log("menu: reset %d settings to their defaults", done);
}

static void row_menu_theme(void) {
    const char *def = game_profile()->default_menu_theme;
    if (!def || !*def) def = "dark";
    bool is_sf = !strcmp(def, "starfox");
    bool is_sb = !strcmp(def, "storybook");
    bool is_tn = !strcmp(def, "tennis");
    const char *vals[3], *names[3];
    int n = 0;
    if (is_sf) {
        vals[n] = "";      names[n++] = menu_text(UI_MENU_THEME_STARFOX);
        vals[n] = "light"; names[n++] = menu_text(UI_MENU_THEME_LIGHT);
        vals[n] = "dark";  names[n++] = menu_text(UI_MENU_THEME_DARK);
    } else if (is_sb) {
        vals[n] = "";      names[n++] = menu_text(UI_MENU_THEME_STORYBOOK);
        vals[n] = "light"; names[n++] = menu_text(UI_MENU_THEME_LIGHT);
        vals[n] = "dark";  names[n++] = menu_text(UI_MENU_THEME_DARK);
    } else if (is_tn) {
        vals[n] = "";      names[n++] = menu_text(UI_MENU_THEME_TENNIS);
        vals[n] = "light"; names[n++] = menu_text(UI_MENU_THEME_LIGHT);
        vals[n] = "dark";  names[n++] = menu_text(UI_MENU_THEME_DARK);
    } else {
        vals[n] = "";      names[n++] = menu_text(UI_MENU_THEME_DARK);
        vals[n] = "light"; names[n++] = menu_text(UI_MENU_THEME_LIGHT);
    }
    const char *now = cfg_value("NS2_MENU_THEME");
    int cur = 0;
    if (!strcmp(now, "light")) cur = 1;
    else if (!strcmp(now, "dark") && n > 2) cur = 2;
    else if (!*now || !strcmp(now, def)) cur = 0;
    opt_choice_list("NS2_MENU_THEME", UI_MENU_THEME, vals, names, n,
                    is_sf ? UI_MENU_THEME_DESC_STARFOX : (is_sb ? UI_MENU_THEME_DESC_STORYBOOK : UI_MENU_THEME_DESC), cur);
}

static void tab_system(float scale) {
    opt_begin("##system", scale);
    row_game_lang();
    static const UiTextId langs[] = {UI_MENU_MENU_LANG_AUTO, UI_MENU_LANGNAME_EN, UI_MENU_LANGNAME_RU};
    opt_choice("NS2_MENU_LANG", UI_MENU_MENU_LANG, langs, 3, UI_MENU_MENU_LANG_DESC);
    row_menu_theme();
    bool ask = opt_button("##reset", UI_MENU_RESET, UI_MENU_RESET_DESC);
    opt_end();
    if (ask) ImGui::OpenPopup("##reset_confirm");   // at the level BeginPopupModal looks it up

    g_modal = false;
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    if (ImGui::BeginPopupModal("##reset_confirm", nullptr,
                               ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize)) {
        g_modal = true;
        ImGui::TextUnformatted(menu_text(UI_MENU_RESET_CONFIRM));
        ImGui::Spacing();
        const char *yes = menu_text(UI_MENU_RESET_YES), *no = menu_text(UI_MENU_RESET_NO);
        const ImGuiStyle &st = ImGui::GetStyle();
        float bw = fmaxf(ImGui::CalcTextSize(yes).x, ImGui::CalcTextSize(no).x) + st.FramePadding.x * 4;
        bool close = false;
        if (ImGui::Button(no, ImVec2(bw, 0))) close = true;
        if (ImGui::IsWindowAppearing()) ImGui::SetItemDefaultFocus();
        ImGui::SameLine();
        if (ImGui::Button(yes, ImVec2(bw, 0))) {
            reset_all();
            close = true;
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Escape, false) || ImGui::IsKeyPressed(ImGuiKey_GamepadFaceRight, false))
            close = true;
        if (close) {
            ImGui::CloseCurrentPopup();
            opt_focus_key("##reset");
        }
        ImGui::EndPopup();
    }
}

// ---- Advanced: the graphics card, the memory mode and the bug report helpers
struct ActionNote { uint64_t until; int result; };

static const char *action_value(const ActionNote &a, UiTextId done_text) {
    if (!a.result || plat_now_ns() > a.until) return "";
    return menu_text(a.result > 0 ? done_text : UI_MENU_ACTION_FAILED);
}

static void action_done(ActionNote &a, bool ok) { a = {plat_now_ns() + 3000000000ull, ok ? 1 : -1}; }

static void tab_advanced(float scale) {
    static ActionNote copy_note, log_note;
    opt_begin("##advanced", scale);
    opt_text(UI_MENU_ADV_WARNING, true);
    row_gpu();
    static const char *const mem_vals[] = {"auto", "import", "mirror"};
    const char *mem_names[] = {menu_text(UI_MENU_AUTO), menu_text(UI_MENU_MEMORY_IMPORT_REC),
                               menu_text(UI_MENU_MEMORY_MIRROR)};
    opt_choice_list("NS2_MEMORY", UI_MENU_MEMORY, mem_vals, mem_names, 3, UI_MENU_MEMORY_MODE_DESC);
    if (opt_button("##open_log", UI_MENU_OPEN_LOG, UI_MENU_OPEN_LOG_DESC, action_value(log_note, UI_MENU_OPEN_LOG))) {
        char dir[512];
        bool ok = sysinfo_log_folder(dir, sizeof dir) && plat_open_folder(dir);
        if (!ok) action_done(log_note, false);
    }
    if (opt_button("##copy_info", UI_MENU_COPY_INFO, UI_MENU_COPY_INFO_DESC,
                   action_value(copy_note, UI_MENU_COPY_INFO_DONE))) {
        static char text[16384];
        action_done(copy_note, sysinfo_text(text, sizeof text) > 0 && plat_clipboard_set(text));
    }
    opt_end();
}

static const UiTextId kTabNames[TAB_COUNT] = {UI_MENU_TAB_DISPLAY, UI_MENU_TAB_GRAPHICS, UI_MENU_TAB_SOUND,
                                              UI_MENU_TAB_CONTROLS, UI_MENU_TAB_SYSTEM, UI_MENU_TAB_ADVANCED};
static int g_tab;               // the tab shown
static int g_tab_request = -1;  // select this tab at the next layout; -1 none
static int g_focus_page = -1;   // this tab's first row takes the cursor once it is shown; -1 none

// ---- the window (Switch 2 system settings look, ui/theme.h): a title bar, the category list on the left (L / R or
// Q / E step it, a click picks one), the page with its help box on the right, and a footer with the controller hints and
// "Continue" / "Quit game". B on the gamepad and Esc close it.

static void hint_glyph(ImDrawList *dl, ImVec2 c, float rad, const char *letter) {
    using namespace mkw_theme;
    dl->AddCircleFilled(c, rad, kText);
    ImFont *font = ImGui::GetFont();
    float fs = rad * 1.25f;
    ImVec2 ts = font->CalcTextSizeA(fs, FLT_MAX, 0, letter);
    dl->AddText(font, fs, ImVec2(c.x - ts.x * 0.5f, c.y - ts.y * 0.5f), kHeader, letter);
}

static float hint_pill(ImDrawList *dl, ImVec2 p, float h, const char *letter) {
    using namespace mkw_theme;
    ImFont *font = ImGui::GetFont();
    float fs = h * 0.62f;
    ImVec2 ts = font->CalcTextSizeA(fs, FLT_MAX, 0, letter);
    float w = ts.x + h * 0.9f;
    dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), kText, h * 0.5f);
    dl->AddText(font, fs, ImVec2(p.x + (w - ts.x) * 0.5f, p.y + (h - ts.y) * 0.5f), kHeader, letter);
    return w;
}

static void draw_tennis_ball(ImDrawList *dl, ImVec2 c, float r, float angle, ImU32 fill, ImU32 seam, float thick) {
    // 3D golden-yellow shaded tennis ball with horizon-clipped parametric spherical seam
    uint32_t alpha = (fill >> IM_COL32_A_SHIFT) & 0xFF;
    dl->AddCircleFilled(c, r, IM_COL32(204, 178, 12, alpha), 32);
    dl->AddCircleFilled(ImVec2(c.x - r * 0.14f, c.y - r * 0.14f), r * 0.80f, IM_COL32(246, 224, 34, alpha), 32);
    const float a = 0.58f, b = 0.42f, k = 2.0f * sqrtf(a * b);
    const float ry = 0.14f, rx = 0.28f, rz = -1.48f + angle * 0.25f;
    const float cy_ = cosf(ry), sy_ = sinf(ry), cx_ = cosf(rx), sx_ = sinf(rx), cz_ = cosf(rz), sz_ = sinf(rz);
    auto sample = [&](float u, float &ox, float &oy, float &oz) {
        float x = a * cosf(u) + b * cosf(3.0f * u);
        float y = a * sinf(u) - b * sinf(3.0f * u);
        float z = k * sinf(2.0f * u);
        float x1 = x * cy_ + z * sy_, z1 = -x * sy_ + z * cy_;
        float y2 = y * cx_ - z1 * sx_, z2 = y * sx_ + z1 * cx_;
        ox = c.x + (x1 * cz_ - y2 * sz_) * r * 0.96f;
        oy = c.y + (x1 * sz_ + y2 * cz_) * r * 0.96f;
        oz = z2;
    };
    const int N = 128;
    float px = 0, py = 0, pz = 0;
    bool open = false;
    dl->PathClear();
    for (int i = 0; i <= N; i++) {
        float u = (float)i * (6.2831853f / N), x, y, z;
        sample(u, x, y, z);
        if (i > 0) {
            if (!open && pz < 0.0f && z >= 0.0f) {
                float t = pz / (pz - z);
                dl->PathLineTo(ImVec2(px + (x - px) * t, py + (y - py) * t));
                open = true;
            }
            if (open && z >= 0.0f) dl->PathLineTo(ImVec2(x, y));
            if (open && z < 0.0f) {
                float t = pz / (pz - z);
                dl->PathLineTo(ImVec2(px + (x - px) * t, py + (y - py) * t));
                dl->PathStroke(seam, 0, thick);
                dl->PathClear();
                open = false;
            }
        } else if (z >= 0.0f) {
            dl->PathLineTo(ImVec2(x, y));
            open = true;
        }
        px = x; py = y; pz = z;
    }
    if (open) dl->PathStroke(seam, 0, thick);
}

static void draw_tennis_racket(ImDrawList *dl, ImVec2 c, float s, float angle, ImU32 frame_col, ImU32 string_col,
                               ImU32 grip_col, float thick) {
    float ca = cosf(angle), sa = sinf(angle);
    auto rot = [&](float x, float y) { return ImVec2(c.x + x * ca - y * sa, c.y + x * sa + y * ca); };
    float rx = s * 0.44f, ry = s * 0.58f, cy = -s * 0.34f;
    // Strings inside head
    for (int i = -2; i <= 2; i++) {
        float u = i * 0.30f;
        float h = sqrtf(fmaxf(0.0f, 1.0f - u * u));
        dl->AddLine(rot(u * rx, cy - ry * h * 0.92f), rot(u * rx, cy + ry * h * 0.92f), string_col, thick * 0.45f);
    }
    for (int i = -3; i <= 3; i++) {
        float v = i * 0.24f;
        float w = sqrtf(fmaxf(0.0f, 1.0f - v * v));
        dl->AddLine(rot(-rx * w * 0.92f, cy + v * ry), rot(rx * w * 0.92f, cy + v * ry), string_col, thick * 0.45f);
    }
    // Oval frame
    ImVec2 pts[24];
    for (int i = 0; i < 24; i++) {
        float a = (float)i * (6.2831853f / 24.0f);
        pts[i] = rot(cosf(a) * rx, cy + sinf(a) * ry);
    }
    dl->AddPolyline(pts, 24, frame_col, ImDrawFlags_Closed, thick);
    // V-throat & handle
    dl->AddLine(rot(-rx * 0.45f, cy + ry * 0.86f), rot(0, s * 0.42f), frame_col, thick * 0.9f);
    dl->AddLine(rot(rx * 0.45f, cy + ry * 0.86f), rot(0, s * 0.42f), frame_col, thick * 0.9f);
    dl->AddLine(rot(0, s * 0.42f), rot(0, s * 0.88f), grip_col, thick * 1.65f);
}

static void draw_shadow_racket_motif(ImDrawList *dl, ImVec2 o, float W, float H, float head_h, float foot_h,
                                     float side_w, float scale) {
    float body_y = o.y + head_h, body_h = H - head_h - foot_h;
    // 1. Diagonal racing/court stripes + mini tennis balls in the header bar
    dl->PushClipRect(o, ImVec2(o.x + W, o.y + head_h), true);
    ImU32 stripe = IM_COL32(204, 242, 42, 22), stripe2 = IM_COL32(246, 250, 244, 14);
    float sx = o.x + W * 0.46f;
    for (int i = 0; i < 4; i++) {
        float x0 = sx + i * 38 * scale;
        ImVec2 q[4] = {ImVec2(x0, o.y), ImVec2(x0 + 18 * scale, o.y),
                       ImVec2(x0 - 10 * scale, o.y + head_h), ImVec2(x0 - 28 * scale, o.y + head_h)};
        dl->AddConvexPolyFilled(q, 4, (i & 1) ? stripe2 : stripe);
    }
    draw_tennis_racket(dl, ImVec2(o.x + W * 0.57f, o.y + head_h * 0.52f), head_h * 0.44f, 0.55f,
                       IM_COL32(204, 242, 42, 70), IM_COL32(246, 250, 244, 38), IM_COL32(160, 180, 195, 75),
                       1.8f * scale);
    draw_tennis_ball(dl, ImVec2(o.x + W * 0.57f + 22 * scale, o.y + head_h * 0.48f), head_h * 0.17f, 0.35f,
                     IM_COL32(204, 242, 42, 165), IM_COL32(250, 252, 246, 200), 1.4f * scale);
    dl->PopClipRect();

    // 2. Sidebar lower court emblem: diagonal stripes + crossed rackets & tennis balls above L/R pills
    float em_y = body_y + body_h - 145 * scale;
    if (em_y > body_y + 290 * scale) {
        dl->PushClipRect(ImVec2(o.x, body_y), ImVec2(o.x + side_w, body_y + body_h), true);
        float cx = o.x + side_w * 0.5f, cy = em_y + 42 * scale;
        for (int i = -1; i <= 1; i++) {
            float x0 = cx + i * 26 * scale - 18 * scale;
            ImVec2 q[4] = {ImVec2(x0 + 26 * scale, cy - 36 * scale), ImVec2(x0 + 38 * scale, cy - 36 * scale),
                           ImVec2(x0 - 12 * scale, cy + 36 * scale), ImVec2(x0 - 24 * scale, cy + 36 * scale)};
            dl->AddConvexPolyFilled(q, 4, IM_COL32(204, 242, 42, 18));
        }
        draw_tennis_racket(dl, ImVec2(cx - 8 * scale, cy), 34 * scale, -0.62f,
                           IM_COL32(170, 194, 180, 95), IM_COL32(246, 250, 244, 48), IM_COL32(204, 242, 42, 100),
                           2.0f * scale);
        draw_tennis_racket(dl, ImVec2(cx + 8 * scale, cy), 34 * scale, 0.62f,
                           IM_COL32(204, 242, 42, 110), IM_COL32(246, 250, 244, 55), IM_COL32(160, 180, 195, 110),
                           2.0f * scale);
        draw_tennis_ball(dl, ImVec2(cx, cy - 18 * scale), 9.5f * scale, 0.4f,
                         IM_COL32(204, 242, 42, 190), IM_COL32(250, 252, 246, 220), 1.4f * scale);
        draw_tennis_ball(dl, ImVec2(cx - 32 * scale, cy + 16 * scale), 6.5f * scale, -0.5f,
                         IM_COL32(204, 242, 42, 120), IM_COL32(250, 252, 246, 150), 1.1f * scale);
        draw_tennis_ball(dl, ImVec2(cx + 34 * scale, cy + 14 * scale), 6.5f * scale, 0.9f,
                         IM_COL32(204, 242, 42, 120), IM_COL32(250, 252, 246, 150), 1.1f * scale);
        dl->PopClipRect();
    }
}

static void draw_star_5(ImDrawList *dl, ImVec2 c, float r_out, float r_in, ImU32 fill, ImU32 stroke, float thick) {
    ImVec2 pts[10];
    for (int i = 0; i < 10; i++) {
        float a = -1.5707963f + i * (3.14159265f / 5.0f);
        float r = (i & 1) ? r_in : r_out;
        pts[i] = ImVec2(c.x + cosf(a) * r, c.y + sinf(a) * r);
    }
    // Star is concave: draw 5 triangles from center to adjacent perimeter pairs
    for (int i = 0; i < 10; i++)
        dl->AddTriangleFilled(c, pts[i], pts[(i + 1) % 10], fill);
    if (thick > 0.0f) dl->AddPolyline(pts, 10, stroke, ImDrawFlags_Closed, thick);
}

static void draw_spotted_egg(ImDrawList *dl, ImVec2 c, float rx, float ry, float angle, float alpha_f, float outline_px) {
    int a_full = (int)lroundf(255.0f * alpha_f);
    if (a_full <= 0) return;
    float ca = cosf(angle), sa = sinf(angle);
    auto rot = [&](float x, float y) { return ImVec2(c.x + x * ca - y * sa, c.y + x * sa + y * ca); };
    // Smooth classic egg contour: narrower crown (y < 0), rounder base (y > 0)
    constexpr int N = 32;
    ImVec2 shell[N];
    for (int i = 0; i < N; i++) {
        float t = (float)i * (6.2831853f / N);
        float yn = sinf(t);
        float taper = 1.0f + 0.14f * yn - 0.05f * yn * yn;
        shell[i] = rot(cosf(t) * rx * taper, yn * ry);
    }
    // Soft shadow behind egg base
    dl->AddEllipseFilled(ImVec2(c.x + rx * 0.08f, c.y + ry * 0.94f), ImVec2(rx * 0.78f, ry * 0.16f),
                         IM_COL32(6, 18, 10, (int)(90 * alpha_f)), 0.0f, 20);
    // Creamy white shell fill + subtle lower-right shading layer
    dl->AddConvexPolyFilled(shell, N, IM_COL32(252, 253, 246, a_full));
    ImVec2 shade[N];
    for (int i = 0; i < N; i++) {
        float t = (float)i * (6.2831853f / N);
        float yn = sinf(t);
        float taper = 1.0f + 0.14f * yn - 0.05f * yn * yn;
        float x = cosf(t) * rx * taper, y = yn * ry;
        if (x < 0.0f) x *= 0.65f;
        if (y < 0.0f) y *= 0.68f;
        shade[i] = rot(x * 0.94f + rx * 0.06f, y * 0.94f + ry * 0.06f);
    }
    dl->AddConvexPolyFilled(shade, N, IM_COL32(224, 236, 224, (int)(75 * alpha_f)));
    // Classic vibrant green spots (positioned neatly inside the egg silhouette)
    struct Spot { float ux, uy, sx, sy, rot_a; };
    static const Spot kSpots[] = {
        {-0.30f,  0.04f, 0.30f, 0.27f, -0.20f},
        { 0.34f, -0.26f, 0.24f, 0.22f,  0.30f},
        { 0.30f,  0.40f, 0.28f, 0.24f, -0.25f},
        {-0.10f, -0.62f, 0.22f, 0.17f,  0.10f},
        {-0.46f,  0.52f, 0.20f, 0.18f,  0.35f},
    };
    ImU32 spot_col = IM_COL32(58, 206, 54, a_full);
    ImU32 spot_hi = IM_COL32(106, 232, 88, (int)(120 * alpha_f));
    for (const auto &s : kSpots) {
        ImVec2 sc = rot(s.ux * rx, s.uy * ry);
        dl->AddEllipseFilled(sc, ImVec2(s.sx * rx, s.sy * ry), spot_col, angle + s.rot_a, 18);
        dl->AddEllipseFilled(ImVec2(sc.x - s.sx * rx * 0.16f, sc.y - s.sy * ry * 0.16f),
                             ImVec2(s.sx * rx * 0.55f, s.sy * ry * 0.50f), spot_hi, angle + s.rot_a, 14);
    }
    // Glossy specular oval upper-left
    dl->AddEllipseFilled(rot(-0.32f * rx, -0.34f * ry), ImVec2(rx * 0.16f, ry * 0.22f),
                         IM_COL32(255, 255, 252, (int)(175 * alpha_f)), angle - 0.35f, 16);
    // Crisp dark forest-green outline
    dl->AddPolyline(shell, N, IM_COL32(24, 72, 32, a_full), ImDrawFlags_Closed, outline_px);
}

static void draw_open_storybook(ImDrawList *dl, ImVec2 c, float w, float h, float scale) {
    // Warm storybook leather cover behind open cream parchment pages + crimson ribbon bookmark
    float hw = w * 0.5f, hh = h * 0.5f;
    ImVec2 cover_l[4] = {ImVec2(c.x - hw - 4 * scale, c.y - hh * 0.85f), ImVec2(c.x, c.y - hh * 0.55f),
                         ImVec2(c.x, c.y + hh + 3 * scale), ImVec2(c.x - hw - 3 * scale, c.y + hh * 0.88f)};
    ImVec2 cover_r[4] = {ImVec2(c.x, c.y - hh * 0.55f), ImVec2(c.x + hw + 4 * scale, c.y - hh * 0.85f),
                         ImVec2(c.x + hw + 3 * scale, c.y + hh * 0.88f), ImVec2(c.x, c.y + hh + 3 * scale)};
    dl->AddConvexPolyFilled(cover_l, 4, IM_COL32(138, 82, 42, 220));
    dl->AddConvexPolyFilled(cover_r, 4, IM_COL32(118, 68, 34, 220));
    // Left and right cream parchment pages
    ImVec2 page_l[4] = {ImVec2(c.x - hw, c.y - hh), ImVec2(c.x, c.y - hh * 0.62f),
                        ImVec2(c.x, c.y + hh * 0.92f), ImVec2(c.x - hw + 2 * scale, c.y + hh * 0.68f)};
    ImVec2 page_r[4] = {ImVec2(c.x, c.y - hh * 0.62f), ImVec2(c.x + hw, c.y - hh),
                        ImVec2(c.x + hw - 2 * scale, c.y + hh * 0.68f), ImVec2(c.x, c.y + hh * 0.92f)};
    dl->AddConvexPolyFilled(page_l, 4, IM_COL32(248, 238, 212, 230));
    dl->AddConvexPolyFilled(page_r, 4, IM_COL32(236, 224, 194, 230));
    dl->AddPolyline(page_l, 4, IM_COL32(168, 128, 76, 180), ImDrawFlags_Closed, 1.2f * scale);
    dl->AddPolyline(page_r, 4, IM_COL32(168, 128, 76, 180), ImDrawFlags_Closed, 1.2f * scale);
    // Subtle story text lines on both pages
    for (int i = 0; i < 3; i++) {
        float y_off = (-0.28f + i * 0.28f) * hh;
        dl->AddLine(ImVec2(c.x - hw * 0.78f, c.y + y_off - 3 * scale),
                    ImVec2(c.x - hw * 0.18f, c.y + y_off + 2 * scale), IM_COL32(158, 134, 96, 125), 1.3f * scale);
        dl->AddLine(ImVec2(c.x + hw * 0.18f, c.y + y_off + 2 * scale),
                    ImVec2(c.x + hw * 0.78f, c.y + y_off - 3 * scale), IM_COL32(158, 134, 96, 125), 1.3f * scale);
    }
    // Center crease + iconic red ribbon bookmark below spine
    dl->AddLine(ImVec2(c.x, c.y - hh * 0.62f), ImVec2(c.x, c.y + hh * 0.92f), IM_COL32(126, 94, 56, 185), 1.6f * scale);
    ImVec2 rib[5] = {ImVec2(c.x - 3.5f * scale, c.y + hh * 0.75f), ImVec2(c.x + 3.5f * scale, c.y + hh * 0.75f),
                     ImVec2(c.x + 3.5f * scale, c.y + hh + 12 * scale), ImVec2(c.x, c.y + hh + 8 * scale),
                     ImVec2(c.x - 3.5f * scale, c.y + hh + 12 * scale)};
    dl->AddTriangleFilled(rib[0], rib[1], rib[3], IM_COL32(226, 68, 58, 235));
    dl->AddTriangleFilled(rib[0], rib[3], rib[4], IM_COL32(212, 54, 46, 235));
    dl->AddTriangleFilled(rib[1], rib[2], rib[3], IM_COL32(198, 48, 40, 235));
}

static void draw_arwing_vector(ImDrawList *dl, ImVec2 c, float s) {
    auto P = [&](float x, float y) { return ImVec2(c.x + x * s, c.y + y * s); };
    dl->AddCircleFilled(P(0.0f, 0.42f), 0.24f * s, IM_COL32(0, 229, 160, 42), 20);
    dl->AddTriangleFilled(P(-0.07f, 0.34f), P(0.07f, 0.34f), P(0.0f, 0.68f), IM_COL32(0, 229, 160, 210));
    dl->AddTriangleFilled(P(-0.04f, 0.36f), P(0.04f, 0.36f), P(0.0f, 0.56f), IM_COL32(210, 255, 240, 240));
    for (int side = -1; side <= 1; side += 2) {
        float sg = (float)side;
        ImU32 wing_col = side < 0 ? IM_COL32(216, 230, 246, 250) : IM_COL32(176, 196, 220, 250);
        ImU32 blue_col = side < 0 ? IM_COL32(34, 126, 242, 250) : IM_COL32(22, 96, 206, 250);
        ImVec2 wq[4] = {P(sg * 0.14f, -0.09f), P(sg * 0.86f, 0.31f), P(sg * 0.72f, 0.38f), P(sg * 0.16f, 0.18f)};
        dl->AddQuadFilled(wq[0], wq[1], wq[2], wq[3], wing_col);
        ImVec2 bq[4] = {P(sg * 0.26f, 0.00f), P(sg * 0.73f, 0.27f), P(sg * 0.62f, 0.32f), P(sg * 0.24f, 0.13f)};
        dl->AddQuadFilled(bq[0], bq[1], bq[2], bq[3], blue_col);
        ImVec2 fq[4] = {P(sg * 0.16f, 0.06f), P(sg * 0.42f, 0.46f), P(sg * 0.32f, 0.49f), P(sg * 0.14f, 0.25f)};
        dl->AddQuadFilled(fq[0], fq[1], fq[2], fq[3], side < 0 ? IM_COL32(158, 178, 206, 245) : IM_COL32(124, 146, 176, 245));
    }
    dl->AddQuadFilled(P(0.0f, -0.78f), P(-0.17f, 0.14f), P(-0.12f, 0.34f), P(0.0f, 0.37f), IM_COL32(238, 246, 255, 255));
    dl->AddQuadFilled(P(0.0f, -0.78f), P(0.17f, 0.14f), P(0.12f, 0.34f), P(0.0f, 0.37f), IM_COL32(174, 194, 218, 255));
    dl->AddQuadFilled(P(0.0f, -0.52f), P(-0.08f, -0.26f), P(0.0f, -0.32f), P(0.08f, -0.26f), IM_COL32(255, 200, 69, 255));
    dl->AddQuadFilled(P(0.0f, -0.24f), P(-0.07f, 0.02f), P(0.0f, 0.17f), P(0.07f, 0.02f), IM_COL32(8, 36, 56, 255));
    dl->AddTriangleFilled(P(0.0f, -0.20f), P(-0.05f, 0.02f), P(0.01f, 0.12f), IM_COL32(0, 229, 160, 220));
}

static void draw_hex_ring(ImDrawList *dl, ImVec2 c, float r, float rot, ImU32 col, float thick) {
    ImVec2 pts[6];
    for (int i = 0; i < 6; i++) {
        float a = rot + (float)i * 1.04719755f;
        pts[i] = ImVec2(c.x + cosf(a) * r, c.y + sinf(a) * r);
    }
    dl->AddPolyline(pts, 6, col, ImDrawFlags_Closed, thick);
}

static void draw_starfox_motif(ImDrawList *dl, ImVec2 o, float W, float H, float head_h, float foot_h,
                               float side_w, float gap_left, float gap_right, float tabs_bottom,
                               float pills_top, float pills_right, float scale) {
    float body_y = o.y + head_h, body_h = H - head_h - foot_h;
    dl->PushClipRect(o, ImVec2(o.x + W, o.y + head_h), true);
    dl->AddLine(ImVec2(o.x, o.y + head_h - 1.5f * scale), ImVec2(o.x + W, o.y + head_h - 1.5f * scale),
                IM_COL32(0, 229, 160, 145), 2.0f * scale);
    float gap_w = gap_right - gap_left;
    if (gap_w >= 88 * scale) {
        float gx = (gap_left + gap_right) * 0.5f, gy = o.y + head_h * 0.5f;
        float span = fminf(gap_w * 0.34f, 68 * scale);
        dl->AddLine(ImVec2(gx - span, gy), ImVec2(gx - 14 * scale, gy), IM_COL32(0, 229, 160, 65), 1.4f * scale);
        dl->AddLine(ImVec2(gx + 14 * scale, gy), ImVec2(gx + span, gy), IM_COL32(0, 229, 160, 65), 1.4f * scale);
        draw_hex_ring(dl, ImVec2(gx, gy), 9.0f * scale, 0.5235988f, IM_COL32(0, 229, 160, 145), 1.4f * scale);
        dl->AddCircleFilled(ImVec2(gx, gy), 2.4f * scale, IM_COL32(255, 200, 69, 210), 12);
    }
    dl->PopClipRect();
    dl->PushClipRect(ImVec2(o.x, body_y), ImVec2(o.x + side_w, body_y + body_h), true);
    float free_h = pills_top - tabs_bottom;
    if (free_h >= 110 * scale) {
        float cx = o.x + side_w * 0.5f, cy = tabs_bottom + free_h * 0.52f;
        float k = fminf(1.0f, free_h / (136.0f * scale));
        dl->AddCircleFilled(ImVec2(cx, cy), 52 * scale * k, IM_COL32(0, 229, 160, 16), 32);
        dl->AddCircleFilled(ImVec2(cx, cy), 32 * scale * k, IM_COL32(34, 126, 242, 20), 28);
        dl->AddCircle(ImVec2(cx, cy), 46 * scale * k, IM_COL32(0, 229, 160, 90), 36, 1.3f * scale * k);
        draw_hex_ring(dl, ImVec2(cx, cy), 38 * scale * k, 0.5235988f, IM_COL32(74, 247, 194, 150), 1.5f * scale * k);
        draw_hex_ring(dl, ImVec2(cx, cy), 31 * scale * k, 0.0f, IM_COL32(255, 200, 69, 95), 1.1f * scale * k);
        draw_arwing_vector(dl, ImVec2(cx, cy + 2 * scale * k), 44 * scale * k);
    } else {
        float avail_w = (o.x + side_w - 16 * scale) - (pills_right + 14 * scale);
        float avail_h = (body_y + body_h - 10 * scale) - (tabs_bottom + 4 * scale);
        if (avail_w >= 54 * scale && avail_h >= 40 * scale) {
            float k = fminf(0.56f, fminf(avail_w / (104.0f * scale), avail_h / (80.0f * scale)));
            float cx = pills_right + 14 * scale + avail_w * 0.56f;
            float cy = (tabs_bottom + 4 * scale + body_y + body_h - 10 * scale) * 0.5f;
            dl->AddCircleFilled(ImVec2(cx, cy), 42 * scale * k, IM_COL32(0, 229, 160, 18), 28);
            draw_hex_ring(dl, ImVec2(cx, cy), 36 * scale * k, 0.5235988f, IM_COL32(74, 247, 194, 150), 1.4f * scale * k);
            draw_arwing_vector(dl, ImVec2(cx, cy + 2 * scale * k), 42 * scale * k);
        }
    }
    dl->PopClipRect();
}

static void draw_storybook_motif(ImDrawList *dl, ImVec2 o, float W, float H, float head_h, float foot_h,
                                 float side_w, float gap_left, float gap_right, float tabs_bottom,
                                 float pills_top, float pills_right, float scale) {
    float body_y = o.y + head_h, body_h = H - head_h - foot_h;
    // 1. Header bar: golden storybook trim line + floating golden stars strictly inside open gap between title & version
    dl->PushClipRect(o, ImVec2(o.x + W, o.y + head_h), true);
    dl->AddLine(ImVec2(o.x, o.y + head_h - 1.5f * scale), ImVec2(o.x + W, o.y + head_h - 1.5f * scale),
                IM_COL32(246, 206, 92, 115), 2.0f * scale);
    float gap_w = gap_right - gap_left;
    if (gap_w >= 76 * scale) {
        float gx = (gap_left + gap_right) * 0.5f;
        dl->AddCircleFilled(ImVec2(gx, o.y + head_h * 0.5f), fminf(gap_w * 0.38f, head_h * 0.9f),
                            IM_COL32(96, 226, 68, 16), 28);
        draw_star_5(dl, ImVec2(gx, o.y + head_h * 0.44f), 8.0f * scale, 3.6f * scale,
                    IM_COL32(255, 220, 88, 195), IM_COL32(170, 118, 28, 160), 1.0f * scale);
        draw_star_5(dl, ImVec2(gx - 20 * scale, o.y + head_h * 0.58f), 5.2f * scale, 2.4f * scale,
                    IM_COL32(255, 228, 118, 160), IM_COL32(170, 118, 28, 130), 0.9f * scale);
        draw_star_5(dl, ImVec2(gx + 20 * scale, o.y + head_h * 0.56f), 5.2f * scale, 2.4f * scale,
                    IM_COL32(255, 228, 118, 160), IM_COL32(170, 118, 28, 130), 0.9f * scale);
    }
    dl->PopClipRect();

    // 2. Sidebar emblem: full open Mysterious Book + spotted egg when vertical gap permits; compact beside L/R otherwise
    dl->PushClipRect(ImVec2(o.x, body_y), ImVec2(o.x + side_w, body_y + body_h), true);
    float free_h = pills_top - tabs_bottom;
    if (free_h >= 110 * scale) {
        float cx = o.x + side_w * 0.5f, cy = tabs_bottom + free_h * 0.52f;
        float k = fminf(1.0f, free_h / (132.0f * scale));
        dl->AddCircleFilled(ImVec2(cx, cy - 4 * scale * k), 52 * scale * k, IM_COL32(96, 226, 68, 18), 32);
        dl->AddCircleFilled(ImVec2(cx, cy - 8 * scale * k), 34 * scale * k, IM_COL32(255, 224, 108, 18), 28);
        draw_open_storybook(dl, ImVec2(cx, cy + 14 * scale * k), 88 * scale * k, 32 * scale * k, scale * k);
        draw_spotted_egg(dl, ImVec2(cx, cy - 12 * scale * k), 17.5f * scale * k, 22.5f * scale * k, -0.08f, 0.98f,
                         2.0f * scale * k);
        draw_star_5(dl, ImVec2(cx - 36 * scale * k, cy - 18 * scale * k), 7.5f * scale * k, 3.4f * scale * k,
                    IM_COL32(255, 224, 88, 220), IM_COL32(168, 114, 24, 190), 1.1f * scale * k);
        draw_star_5(dl, ImVec2(cx + 36 * scale * k, cy - 20 * scale * k), 7.0f * scale * k, 3.2f * scale * k,
                    IM_COL32(255, 224, 88, 220), IM_COL32(168, 114, 24, 190), 1.1f * scale * k);
        draw_star_5(dl, ImVec2(cx + 24 * scale * k, cy - 38 * scale * k), 4.8f * scale * k, 2.2f * scale * k,
                    IM_COL32(255, 238, 148, 185), IM_COL32(168, 114, 24, 140), 0.9f * scale * k);
    } else {
        // Compact emblem cleanly positioned right of L/R pills, strictly below tabs_bottom
        float avail_w = (o.x + side_w - 16 * scale) - (pills_right + 14 * scale);
        float avail_h = (body_y + body_h - 10 * scale) - (tabs_bottom + 4 * scale);
        if (avail_w >= 58 * scale && avail_h >= 40 * scale) {
            float k = fminf(0.58f, fminf(avail_w / (108.0f * scale), avail_h / (78.0f * scale)));
            float cx = pills_right + 14 * scale + avail_w * 0.56f;
            float cy = (tabs_bottom + 4 * scale + body_y + body_h - 12 * scale) * 0.5f;
            dl->AddCircleFilled(ImVec2(cx, cy), 44 * scale * k, IM_COL32(96, 226, 68, 18), 28);
            draw_open_storybook(dl, ImVec2(cx, cy + 10 * scale * k), 84 * scale * k, 30 * scale * k, scale * k);
            draw_spotted_egg(dl, ImVec2(cx, cy - 10 * scale * k), 16.5f * scale * k, 21.0f * scale * k, -0.08f, 0.98f,
                             2.0f * scale * k);
            draw_star_5(dl, ImVec2(cx - 32 * scale * k, cy - 14 * scale * k), 7.0f * scale * k, 3.2f * scale * k,
                        IM_COL32(255, 224, 88, 215), IM_COL32(168, 114, 24, 180), 1.0f * scale * k);
            draw_star_5(dl, ImVec2(cx + 32 * scale * k, cy - 16 * scale * k), 6.5f * scale * k, 3.0f * scale * k,
                        IM_COL32(255, 224, 88, 215), IM_COL32(168, 114, 24, 180), 1.0f * scale * k);
        }
    }
    dl->PopClipRect();
}

static void layout_menu(uint32_t w, uint32_t h, float scale) {
    using namespace mkw_theme;
    const RtGameProfile *gp = game_profile();
    ImGui::GetBackgroundDrawList()->AddRectFilled(ImVec2(0, 0), ImVec2((float)w, (float)h), kBackdrop);
    float ww = fminf(w * 0.86f, 1500 * scale), wh = fminf(h * 0.88f, 880 * scale);
    ImGui::SetNextWindowPos(ImVec2(w * 0.5f, h * 0.5f), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(ww, wh), ImGuiCond_Always);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::Begin("##menu", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::PopStyleVar();
    ImDrawList *dl = ImGui::GetWindowDrawList();
    ImFont *font = ImGui::GetFont();
    const ImGuiStyle &st = ImGui::GetStyle();
    ImVec2 o = ImGui::GetWindowPos();
    float W = ImGui::GetWindowWidth(), H = ImGui::GetWindowHeight(), fs = ImGui::GetFontSize();
    float pad = 30 * scale, rounding = st.WindowRounding;
    float head_h = floorf(fs * 3.1f), foot_h = floorf(fs * 3.3f), side_w = floorf(fminf(W * 0.26f, 380 * scale));
    float body_y = o.y + head_h, body_h = H - head_h - foot_h;

    // title bar: an accent mark (spotted egg on storybook theme), the game title, the page title, and the version
    int cur_theme = menu_theme_kind();
    dl->AddRectFilled(o, ImVec2(o.x + W, o.y + head_h), kHeader, rounding, ImDrawFlags_RoundCornersTop);
    dl->AddLine(ImVec2(o.x, o.y + head_h - 0.5f), ImVec2(o.x + W, o.y + head_h - 0.5f), kDivider, 1.0f);
    float tfs = fs * 1.3f, ty = o.y + (head_h - tfs) * 0.5f;
    float tx = o.x + pad + 20 * scale;
    if (cur_theme == THEME_STARFOX) {
        draw_arwing_vector(dl, ImVec2(o.x + pad + 13 * scale, o.y + head_h * 0.50f), head_h * 0.34f);
        tx = o.x + pad + 36 * scale;
    } else if (cur_theme == THEME_STORYBOOK) {
        draw_spotted_egg(dl, ImVec2(o.x + pad + 11 * scale, o.y + head_h * 0.5f),
                         head_h * 0.22f, head_h * 0.28f, -0.07f, 1.0f, 1.8f * scale);
        tx = o.x + pad + 34 * scale;
    } else {
        dl->AddRectFilled(ImVec2(o.x + pad, o.y + head_h * 0.27f), ImVec2(o.x + pad + 6 * scale, o.y + head_h * 0.73f),
                          kAccent, 3 * scale);
    }
    const char *brand = gp->display_name;
    dl->AddText(font, tfs, ImVec2(tx, ty), kText, brand);
    tx += font->CalcTextSizeA(tfs, FLT_MAX, 0, brand).x + 14 * scale;
    const char *page_title = menu_text(UI_MENU_TITLE);
    dl->AddText(font, fs, ImVec2(tx, o.y + (head_h - fs) * 0.5f + fs * 0.08f), kTextSoft, page_title);
    float title_right = tx + font->CalcTextSizeA(fs, FLT_MAX, 0, page_title).x + 16 * scale;
    char version[96], gbuf[24];
    const char *game_ver = (rt_game_display_version && rt_game_display_version[0]) ? rt_game_display_version : nullptr;
    if (!game_ver) {
        if (rt_game_version)
            snprintf(gbuf, sizeof gbuf, "%d.%d.%d", rt_game_version / 100, rt_game_version / 10 % 10, rt_game_version % 10);
        else
            snprintf(gbuf, sizeof gbuf, "%016llX", (unsigned long long)gp->title_id);
        game_ver = gbuf;
    }
    snprintf(version, sizeof version, menu_text(UI_MENU_VERSION), rt_port_version, game_ver);
    float vw = font->CalcTextSizeA(fs * 0.85f, FLT_MAX, 0, version).x;
    float ver_left = o.x + W - pad - vw;
    dl->AddText(font, fs * 0.85f, ImVec2(ver_left, o.y + (head_h - fs * 0.85f) * 0.5f), kTextDim, version);

    // category list
    dl->AddRectFilled(ImVec2(o.x, body_y), ImVec2(o.x + side_w, body_y + body_h), kSidebar);
    dl->AddLine(ImVec2(o.x + side_w - 0.5f, body_y), ImVec2(o.x + side_w - 0.5f, body_y + body_h), kDivider, 1.0f);
    float ih = floorf(fs * 2.4f), ix = o.x + 14 * scale, iw = side_w - 28 * scale, iy = body_y + 18 * scale;
    float ph = fs * 1.1f, py = body_y + body_h - ph - 20 * scale;
    float pills_w = font->CalcTextSizeA(ph * 0.62f, FLT_MAX, 0, "L").x + ph * 0.9f + 8 * scale +
                    font->CalcTextSizeA(ph * 0.62f, FLT_MAX, 0, "R").x + ph * 0.9f;
    float tabs_bottom = iy + TAB_COUNT * (ih + 6 * scale);
    if (cur_theme == THEME_STARFOX)
        draw_starfox_motif(dl, o, W, H, head_h, foot_h, side_w, title_right, ver_left - 16 * scale,
                           tabs_bottom, py - 8 * scale, ix + 12 * scale + pills_w, scale);
    else if (cur_theme == THEME_STORYBOOK)
        draw_storybook_motif(dl, o, W, H, head_h, foot_h, side_w, title_right, ver_left - 16 * scale,
                             tabs_bottom, py - 8 * scale, ix + 12 * scale + pills_w, scale);
    else if (cur_theme == THEME_TENNIS)
        draw_shadow_racket_motif(dl, o, W, H, head_h, foot_h, side_w, scale);
    int step = g_modal || binds_modal()                                                                  ? 0
             : ImGui::IsKeyPressed(ImGuiKey_GamepadR1, false) || ImGui::IsKeyPressed(ImGuiKey_E, false) ? 1
             : ImGui::IsKeyPressed(ImGuiKey_GamepadL1, false) || ImGui::IsKeyPressed(ImGuiKey_Q, false) ? -1
                                                                                                          : 0;
    if (step) g_tab_request = (g_tab + step + TAB_COUNT) % TAB_COUNT;
    for (int k = 0; k < TAB_COUNT; k++) {
        ImVec2 a(ix, iy + k * (ih + 6 * scale)), b(ix + iw, a.y + ih);
        ImGui::SetCursorScreenPos(a);
        ImGui::PushID(k);
        if (ImGui::InvisibleButton("##cat", ImVec2(iw, ih)) && !g_modal && !binds_modal()) g_tab_request = k;
        bool hov = ImGui::IsItemHovered();
        ImGui::PopID();
        bool sel = k == (g_tab_request >= 0 ? g_tab_request : g_tab);
        if (sel) {
            dl->AddRectFilled(a, b, kRowSel, 8 * scale);
            dl->AddRectFilled(ImVec2(a.x + 8 * scale, a.y + ih * 0.22f), ImVec2(a.x + 13 * scale, b.y - ih * 0.22f),
                              kAccent, 3 * scale);
        } else if (hov) {
            dl->AddRectFilled(a, b, kRowHover, 8 * scale);
        }
        dl->AddText(ImVec2(a.x + 26 * scale, a.y + (ih - fs) * 0.5f), sel ? kAccentText : kText, menu_text(kTabNames[k]));
    }
    {
        float px = ix + 12 * scale;
        px += hint_pill(dl, ImVec2(px, py), ph, "L") + 8 * scale;
        hint_pill(dl, ImVec2(px, py), ph, "R");
    }
    if (g_tab_request >= 0) {
        g_tab = g_tab_request;
        g_focus_page = g_tab_request;
        g_tab_request = -1;
    }

    // the page
    ImGui::SetCursorScreenPos(ImVec2(o.x + side_w + pad, body_y + pad * 0.7f));
    if (g_focus_page == g_tab) {
        opt_focus_first();
        g_focus_page = -1;
    }
    opt_reserve_bottom(foot_h + pad * 0.5f);
    opt_reserve_right(pad);
    switch (g_tab) {
    case TAB_DISPLAY: tab_display(scale); break;
    case TAB_GRAPHICS: tab_graphics(scale); break;
    case TAB_SOUND: tab_sound(scale); break;
    case TAB_CONTROLS: tab_controls(scale); break;
    case TAB_SYSTEM: tab_system(scale); break;
    case TAB_ADVANCED: tab_advanced(scale); break;
    }

    // footer
    float fy = o.y + H - foot_h;
    dl->AddRectFilled(ImVec2(o.x, fy), ImVec2(o.x + W, o.y + H), kHeader, rounding, ImDrawFlags_RoundCornersBottom);
    dl->AddLine(ImVec2(o.x, fy + 0.5f), ImVec2(o.x + W, fy + 0.5f), kDivider, 1.0f);
    float cy = fy + foot_h * 0.5f, rad = fs * 0.62f, hx = o.x + pad;
    if (!cfg_last_save_ok()) {
        dl->AddText(ImVec2(hx, cy - fs * 0.5f), kWarn, menu_text(UI_MENU_SAVE_FAILED));
    } else {
        const struct { const char *glyph; UiTextId text; } hints[] = {
            {"A", UI_MENU_HINT_OK}, {"B", UI_MENU_HINT_BACK}};
        for (const auto &e : hints) {
            hint_glyph(dl, ImVec2(hx + rad, cy), rad, e.glyph);
            hx += rad * 2 + 8 * scale;
            dl->AddText(ImVec2(hx, cy - fs * 0.5f), kTextSoft, menu_text(e.text));
            hx += ImGui::CalcTextSize(menu_text(e.text)).x + 26 * scale;
        }
    }
    const char *cont = menu_text(UI_MENU_CONTINUE), *quit = menu_text(UI_MENU_QUIT);
    float bw = fmaxf(ImGui::CalcTextSize(cont).x, ImGui::CalcTextSize(quit).x) + st.FramePadding.x * 4;
    float bh = ImGui::GetFrameHeight();
    ImGui::SetCursorScreenPos(ImVec2(o.x + W - pad - bw * 2 - 14 * scale, cy - bh * 0.5f));
    if (ImGui::Button(cont, ImVec2(bw, 0))) set_open(0);
    ImGui::SameLine(0, 14 * scale);
    if (ImGui::Button(quit, ImVec2(bw, 0))) gfx_window_request_close();

    bool was_modal = g_modal || binds_modal();
    if (g_tab != TAB_SYSTEM) g_modal = false;
    if (!was_modal && (ImGui::IsKeyPressed(ImGuiKey_Escape, false) || ImGui::IsKeyPressed(ImGuiKey_GamepadFaceRight, false)))
        set_open(0);
    ImGui::End();
}

static int g_save_pending;   // a changed setting still waits for its write to dkb.ini (opt_save_tick)

// ---- the performance overlay (TOTK_PERF_OVERLAY), in the top right corner. "fps": the frame rate over the presents of
// the last half second. "full": a panel of perfmon.c's numbers, in the style of SavageWindRecomp's perf_overlay_draw
// (menu.mm): the machine's load and temperatures, the frame rate and frame times with a graph, the render thread's waits.
// Off, it costs a cfg_version load per present.
static unsigned g_perf_ver = ~0u;
static int g_perf_mode;                  // 0 off, 1 fps, 2 full
static std::atomic<int> g_perf_save;     // F10 changed the mode: dkb.ini is written on the present thread
static uint64_t g_perf_last_ns, g_perf_win_ns, g_perf_max_ns;
static int g_perf_frames;
static char g_perf_text[96];
static char g_perf_fps_num[64];
static char g_perf_fg_tag[64];
static double g_perf_out_fps;
static char g_perf_ms_num[32];
static uint32_t g_dt_ring[1000];
static int g_dt_count = 0;
static int g_dt_head = 0;
static char g_perf_1pct_num[32];
static char g_perf_01pct_num[32];

static int perf_mode_of(const char *s) { return !strcmp(s, "full") ? 2 : !strcmp(s, "fps") ? 1 : 0; }

extern "C" void menu_perf_cycle(void) {
    static const char *const modes[] = {"off", "fps", "full"};
    cfg_set("NS2_PERF_OVERLAY", modes[(perf_mode_of(cfg_value("NS2_PERF_OVERLAY")) + 1) % 3]);
    g_perf_save.store(1);
}

// The device the game renders on, for perfmon's GPU counters (by LUID), NVML (by name) and ADL (by PCI bus, else
// name); once, before full mode.
static void perf_gpu_once(const MenuTarget *t) {
    static bool done;
    if (done) return;
    done = true;
    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(t->phys, NULL, &ne, NULL);
    VkExtensionProperties *ep = (VkExtensionProperties *)calloc(ne ? ne : 1, sizeof *ep);
    bool has_bus = false;
    if (ep && vkEnumerateDeviceExtensionProperties(t->phys, NULL, &ne, ep) >= 0)
        for (uint32_t i = 0; i < ne && !has_bus; i++) has_bus = !strcmp(ep[i].extensionName, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);
    free(ep);
    VkPhysicalDevicePCIBusInfoPropertiesEXT bus = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
    VkPhysicalDeviceIDProperties id = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES, has_bus ? &bus : nullptr};
    VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
    vkGetPhysicalDeviceProperties2(t->phys, &p2);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(t->phys, &mp);
    uint64_t vram = 0;
    for (uint32_t h = 0; h < mp.memoryHeapCount; h++)
        if (mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) vram += mp.memoryHeaps[h].size;
    perfmon_set_gpu(p2.properties.deviceName, id.deviceLUIDValid ? id.deviceLUID : NULL, has_bus ? (int)bus.pciBus : -1,
                    (float)(vram >> 20));
}

static void perf_tick(uint64_t now, const MenuTarget *t) {
    if (cfg_version() != g_perf_ver) {
        g_perf_ver = cfg_version();
        int m = perf_mode_of(cfg_value("NS2_PERF_OVERLAY"));
        if (m != g_perf_mode) {
            g_perf_last_ns = 0, g_perf_text[0] = 0;
            g_perf_fps_num[0] = 0;
            g_perf_fg_tag[0] = 0;
            g_perf_out_fps = 0.0;
            g_perf_base_fps = 0.0;
            g_perf_fg_out_fps = 0.0;
            g_perf_fg_mult_active = 1;
            g_perf_fsr_fg_last = vk_fsr_fg_generated_frames();
            g_perf_xefg_last = vk_xefg_generated_frames();
            g_perf_1pct_num[0] = 0;
            g_perf_01pct_num[0] = 0;
            if (m == 2) perf_gpu_once(t);
            perfmon_mode(m);
        }
        g_perf_mode = m;
    }
    if (!g_perf_mode) return;
    uint64_t d = now - g_perf_last_ns;
    if (!g_perf_last_ns || d > 2000000000ull) {   // first frame, or a stall the window should not average in
        g_perf_win_ns = g_perf_max_ns = 0;
        g_perf_frames = 0;
        (void)vk_dlssg_take_presented();
        (void)vk_fg_take_generated();
        g_perf_fsr_fg_last = vk_fsr_fg_generated_frames();
        g_perf_xefg_last = vk_xefg_generated_frames();
    } else {
        g_perf_win_ns += d;
        g_perf_frames++;
        if (d > g_perf_max_ns) g_perf_max_ns = d;

        // Record into rolling 1000-frame ring buffer for 1% and 0.1% low calculation
        g_dt_ring[g_dt_head] = (uint32_t)(d > 2000000000ull ? 2000000000ull : d);
        g_dt_head = (g_dt_head + 1) % 1000;
        if (g_dt_count < 1000) g_dt_count++;

        if (g_perf_win_ns >= 500000000ull) {
            double base_fps = (g_perf_frames * 1e9) / (double)g_perf_win_ns;
            double base_ms = ((double)g_perf_win_ns / (double)g_perf_frames) / 1e6;
            uint32_t dlssg_pres = vk_dlssg_take_presented();
            uint32_t of_gen = vk_fg_take_generated();
            uint32_t dlssg_cfg = vk_dlssg_frames();
            uint32_t dlssg_run = vk_dlssg_running();
            uint64_t fsr_now = vk_fsr_fg_generated_frames();
            uint64_t fsr_delta = fsr_now >= g_perf_fsr_fg_last ? (fsr_now - g_perf_fsr_fg_last) : 0;
            g_perf_fsr_fg_last = fsr_now;
            uint64_t xe_now = vk_xefg_generated_frames();
            uint64_t xe_delta = xe_now >= g_perf_xefg_last ? (xe_now - g_perf_xefg_last) : 0;
            g_perf_xefg_last = xe_now;
            int of_m = vk_fg_active_multiplier();
            double shown_fps = base_fps;
            int active_mult = 1;
            g_perf_fg_tag[0] = 0;

            if (dlssg_cfg > 0) {
                if (dlssg_pres > (uint32_t)g_perf_frames) {
                    shown_fps = (dlssg_pres * 1e9) / (double)g_perf_win_ns;
                    uint32_t mult = dlssg_run ? dlssg_run : (dlssg_cfg + 1);
                    active_mult = (int)mult;
                    snprintf(g_perf_fg_tag, sizeof g_perf_fg_tag, "Base %.0f · DLSS FG %ux", base_fps, mult);
                } else {
                    snprintf(g_perf_fg_tag, sizeof g_perf_fg_tag, "Base %.0f · DLSS FG %s", base_fps,
                             g_open.load(std::memory_order_relaxed) ? "paused" : "idle");
                }
            } else if (vk_fsr_fg_active()) {
                if (fsr_delta > 0) {
                    shown_fps = ((double)((uint64_t)g_perf_frames + fsr_delta) * 1e9) / (double)g_perf_win_ns;
                    active_mult = 2;
                    snprintf(g_perf_fg_tag, sizeof g_perf_fg_tag, "Base %.0f · FSR FG 2x", base_fps);
                } else {
                    snprintf(g_perf_fg_tag, sizeof g_perf_fg_tag, "Base %.0f · FSR FG idle", base_fps);
                }
            } else if (vk_xefg_active()) {
                int xm = vk_xefg_active_multiplier();
                if (xe_delta > 0) {
                    shown_fps = ((double)((uint64_t)g_perf_frames + xe_delta) * 1e9) / (double)g_perf_win_ns;
                    active_mult = xm > 1 ? xm : 2;
                    snprintf(g_perf_fg_tag, sizeof g_perf_fg_tag, "Base %.0f · XeSS-FG %dx", base_fps, active_mult);
                } else {
                    snprintf(g_perf_fg_tag, sizeof g_perf_fg_tag, "Base %.0f · XeSS-FG idle", base_fps);
                }
            } else if (of_m > 1) {
                if (of_gen > 0) {
                    shown_fps = ((double)(g_perf_frames + (int)of_gen) * 1e9) / (double)g_perf_win_ns;
                    active_mult = of_m;
                    snprintf(g_perf_fg_tag, sizeof g_perf_fg_tag, "Base %.0f · Optical Flow %dx", base_fps, of_m);
                } else {
                    snprintf(g_perf_fg_tag, sizeof g_perf_fg_tag, "Base %.0f · Optical Flow idle", base_fps);
                }
            }
            g_perf_base_fps = base_fps;
            g_perf_fg_out_fps = shown_fps;
            g_perf_fg_mult_active = active_mult;
            g_perf_out_fps = shown_fps;

            if (shown_fps >= 100.0 || g_perf_fg_tag[0])
                snprintf(g_perf_fps_num, sizeof g_perf_fps_num, "%.0f FPS", shown_fps);
            else
                snprintf(g_perf_fps_num, sizeof g_perf_fps_num, "%.1f FPS", shown_fps);
            snprintf(g_perf_ms_num, sizeof g_perf_ms_num, "%.1f ms", base_ms);
            if (g_dt_count >= 10) {
                uint32_t sorted_dt[1000];
                int n_samples = g_dt_count;
                memcpy(sorted_dt, g_dt_ring, n_samples * sizeof(uint32_t));
                std::sort(sorted_dt, sorted_dt + n_samples);
                int idx_1p = (int)(n_samples * 0.99f), idx_01p = (int)(n_samples * 0.999f);
                if (idx_1p >= n_samples) idx_1p = n_samples - 1;
                if (idx_01p >= n_samples) idx_01p = n_samples - 1;
                double low_1p = sorted_dt[idx_1p] ? 1e9 / (double)sorted_dt[idx_1p] : base_fps;
                double low_01p = sorted_dt[idx_01p] ? 1e9 / (double)sorted_dt[idx_01p] : base_fps;
                snprintf(g_perf_1pct_num, sizeof g_perf_1pct_num, "1%% %.0f", low_1p);
                snprintf(g_perf_01pct_num, sizeof g_perf_01pct_num, "0.1%% %.0f", low_01p);
            } else {
                g_perf_1pct_num[0] = g_perf_01pct_num[0] = 0;
            }
            snprintf(g_perf_text, sizeof g_perf_text, "%s", g_perf_fps_num);
            g_perf_win_ns = g_perf_max_ns = 0;
            g_perf_frames = 0;
        }
    }
    g_perf_last_ns = now;
}

// The panel keeps its width while the numbers change: every column is as wide as the widest text it can show, measured
// on samples of 8s (Roboto's digits share one width), and the numbers are right-aligned in it.
struct PerfCol { UiTextId fmt; float sample; };

static float perf_text_w(UiTextId fmt, float v) {
    char b[64];
    snprintf(b, sizeof b, menu_text(fmt), v);
    return ImGui::CalcTextSize(b).x;
}

// A fixed column as wide as the widest of the formats (with their samples) and labels given.
static void perf_column(const char *id, const PerfCol *cols, int n, const UiTextId *labels = nullptr, int nl = 0) {
    float w = ImGui::CalcTextSize(menu_text(UI_MENU_OV_NONE)).x;
    for (int i = 0; i < n; i++) w = fmaxf(w, perf_text_w(cols[i].fmt, cols[i].sample));
    for (int i = 0; i < nl; i++) w = fmaxf(w, ImGui::CalcTextSize(menu_text(labels[i])).x);
    ImGui::TableSetupColumn(id, ImGuiTableColumnFlags_WidthFixed, w);
}

static void perf_right(const char *s, bool dim) {
    float pad = ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(s).x;
    if (pad > 0) ImGui::SetCursorPosX(ImGui::GetCursorPosX() + pad);
    if (dim) ImGui::TextDisabled("%s", s);
    else ImGui::TextUnformatted(s);
}

// One cell of the full panel's table: fmt (a catalog format, one number) with v, or "-" when the machine gives none.
static void perf_cell(UiTextId fmt, float v) {
    ImGui::TableNextColumn();
    if (v < 0) return perf_right(menu_text(UI_MENU_OV_NONE), true);
    char b[64];
    snprintf(b, sizeof b, menu_text(fmt), v);
    perf_right(b, false);
}

static void perf_label(UiTextId label, const ImVec4 &c) {
    ImGui::TableNextColumn();
    ImGui::TextColored(c, "%s", menu_text(label));
}

static float perf_gb(float mb) { return mb < 0 ? -1 : mb / 1024; }

// The picture lines: the window, the game image the present shows and the 3D scene it holds (resolution.c), how the
// present scales the image to the window (gfx_present.c, the last present), the frame limit and the presentation mode
// in use.
static void perf_picture(const MenuTarget *t, const ImVec4 &c) {
    unsigned out[2], scene[2];
    res_sizes(out, scene);
    char v[7][64];
    snprintf(v[0], sizeof v[0], menu_text(UI_MENU_OV_FMT_SIZE), t->width, t->height);
    snprintf(v[1], sizeof v[1], menu_text(UI_MENU_OV_FMT_SIZE), (unsigned)t->image_w, (unsigned)t->image_h);
    snprintf(v[2], sizeof v[2], menu_text(UI_MENU_OV_FMT_SCENE), scene[0], scene[1], scene[0] * 100.0 / out[0]);
    const char *u_now = cfg_value("NS2_UPSCALER");
    const char *p_now = cfg_value("NS2_UPSCALER_PRESET");
    uint32_t dg_now = vk_dlssg_frames();
    int fgm_now = stereo_active() ? 1 : vk_fg_active_multiplier();   // no generated frames in 3D
    char fg_suf[32] = "";
    if (dg_now > 0) snprintf(fg_suf, sizeof fg_suf, " + DLSS-G %ux", dg_now + 1);
    else if (vk_fsr_fg_active()) snprintf(fg_suf, sizeof fg_suf, " + FSR FG 2x");
    else if (vk_xefg_active()) snprintf(fg_suf, sizeof fg_suf, " + XeSS-FG %dx", vk_xefg_active_multiplier());
    else if (fgm_now > 1) snprintf(fg_suf, sizeof fg_suf, " + OF %dx", fgm_now);
    if (!strcmp(u_now, "dlss") && vk_dlss_available()) {
        snprintf(v[3], sizeof v[3], fg_suf[0] ? "DLSS (%s)%s" : "NVIDIA DLSS (%s)", p_now ? p_now : "quality", fg_suf);
    } else if ((!strcmp(u_now, "fsr4") || !strcmp(u_now, "fsr3")) && vk_fsr4_available()) {
        const char *fv = vk_fsr4_version_str();
        snprintf(v[3], sizeof v[3], fg_suf[0] ? "FSR %s (%s)%s" : "AMD FSR %s (%s)", *fv ? fv : "4", p_now ? p_now : "quality", fg_suf);
    } else if (!strcmp(u_now, "xess") && vk_xess_available()) {
        const char *xv = vk_xess_version_str();
        snprintf(v[3], sizeof v[3], fg_suf[0] ? "XeSS %s (%s)%s" : "Intel XeSS %s (%s)", *xv ? xv : "2", p_now ? p_now : "quality", fg_suf);
    } else if (t->scaler == 2) {
        int s = cfg_int("NS2_SHARPNESS");
        s = s < 0 ? 0 : s > 100 ? 100 : s;
        if (!strcmp(u_now, "nis")) snprintf(v[3], sizeof v[3], fg_suf[0] ? "NVIDIA NIS (%d%%)%s" : "NVIDIA NIS, sharpness %d%%", s, fg_suf);
        else if (!strcmp(u_now, "mako")) snprintf(v[3], sizeof v[3], fg_suf[0] ? "MAKO (%d%%)%s" : "MAKO Scaler, sharpness %d%%", s, fg_suf);
        else if (fg_suf[0]) snprintf(v[3], sizeof v[3], "FSR 1 (%d%%)%s", s, fg_suf);
        else snprintf(v[3], sizeof v[3], menu_text(UI_MENU_OV_FMT_FSR), s);
    } else {
        if (dg_now > 0) snprintf(v[3], sizeof v[3], "Native + DLSS-G %ux", dg_now + 1);
        else if (vk_fsr_fg_active()) snprintf(v[3], sizeof v[3], "Native + FSR FG 2x");
        else if (vk_xefg_active()) snprintf(v[3], sizeof v[3], "Native + XeSS-FG %dx", vk_xefg_active_multiplier());
        else if (fgm_now > 1) snprintf(v[3], sizeof v[3], "Optical Flow %dx", fgm_now);
        else snprintf(v[3], sizeof v[3], "%s", menu_text(t->scaler ? UI_MENU_OV_SCALE_BILINEAR : UI_MENU_OV_SCALE_NONE));
    }
    const char *ref = cfg_value("NS2_REFLEX");
    const char *al = cfg_value("NS2_ANTILAG2");
    bool fw = vk_framewarp_active() != 0;
    bool xell = vk_xell_active() != 0;
    char ll_buf[48] = "Off";
    if (vk_dlssg_reflex()) {
        snprintf(ll_buf, sizeof ll_buf, "%s", !strcmp(ref, "boost") ? "SL Reflex (Boost)" : "SL Reflex (On)");
    } else if (vk_has_reflex() && strcmp(ref, "off") != 0) {
        snprintf(ll_buf, sizeof ll_buf, "%s", !strcmp(ref, "boost") ? "Reflex (Boost)" : "Reflex (On)");
    } else if (vk_has_amd_antilag() && !strcmp(al, "on")) {
        snprintf(ll_buf, sizeof ll_buf, "Anti-Lag 2 (On)");
    }
    if (xell) {
        if (!strcmp(ll_buf, "Off")) snprintf(ll_buf, sizeof ll_buf, "XeLL (On)");
        else { size_t n = strlen(ll_buf); snprintf(ll_buf + n, sizeof ll_buf - n, " + XeLL"); }
    }
    if (fw) {
        if (!strcmp(ll_buf, "Off")) snprintf(v[4], sizeof v[4], "Frame Warp (Exp)");
        else snprintf(v[4], sizeof v[4], "%s + Frame Warp", ll_buf);
    } else {
        snprintf(v[4], sizeof v[4], "%s", ll_buf);
    }
    double hz = frame_step_limit_hz();
    snprintf(v[5], sizeof v[5], "%s", menu_text(UI_MENU_OV_NONE));
    if (hz > 0) snprintf(v[5], sizeof v[5], menu_text(UI_MENU_OV_FPS), hz);
    const char *pm = present_name(gfx_window_present_mode());
    snprintf(v[6], sizeof v[6], "%s", pm ? pm : menu_text(UI_MENU_OV_NONE));
    static const char *const custom_labels[7] = {
        "Window", "Output", "Scene", "Scaling", "Latency", "Limit", "Present"
    };
    if (!ImGui::BeginTable("##perfp", 2, ImGuiTableFlags_SizingFixedFit)) return;
    float vw = 0;
    for (auto &s : v) vw = fmaxf(vw, ImGui::CalcTextSize(s).x);
    ImGui::TableSetupColumn("##p0", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("##p1", ImGuiTableColumnFlags_WidthFixed, vw);
    for (int i = 0; i < 7; i++) {
        ImGui::TableNextColumn();
        ImGui::TextColored(c, "%s", custom_labels[i]);
        ImGui::TableNextColumn();
        perf_right(v[i], false);
    }
    ImGui::EndTable();
}

static void perf_full_draw(const MenuTarget *t, float scale) {
    float w = (float)t->width;
    PerfStats s;
    perfmon_snapshot(&s);
    ImGui::SetNextWindowPos(ImVec2(w - 12 * scale, 12 * scale), ImGuiCond_Always, ImVec2(1, 0));
    ImGui::SetNextWindowBgAlpha(0.6f);
    ImGui::Begin("##perf", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                        ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav |
                                        ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoSavedSettings);
    // under the menu while it is open (the settings stay readable), else over everything
    if (g_open.load(std::memory_order_relaxed)) ImGui::BringWindowToDisplayBack(ImGui::GetCurrentWindow());
    else ImGui::BringWindowToDisplayFront(ImGui::GetCurrentWindow());
    ImGui::SetWindowFontScale(0.72f);
    const ImVec4 gpu_c(0.55f, 0.83f, 0.31f, 1), cpu_c(0.18f, 0.59f, 0.80f, 1), ram_c(0.80f, 0.45f, 0.70f, 1),
        fps_c(0.95f, 0.95f, 0.95f, 1), wait_c(0.93f, 0.76f, 0.33f, 1), pic_c(0.62f, 0.70f, 0.95f, 1);
    if (ImGui::BeginTable("##perft", 4, ImGuiTableFlags_SizingFixedFit)) {
        static const UiTextId labels[] = {UI_MENU_OV_GPU, UI_MENU_OV_VRAM, UI_MENU_OV_CPU, UI_MENU_OV_RAM};
        static const PerfCol c0[] = {{UI_MENU_OV_FPS, 888}};
        static const PerfCol c1[] = {{UI_MENU_OV_FMT_PCT, 100}, {UI_MENU_OV_FMT_GB, 888.8f}, {UI_MENU_OV_FRAME_MS, 888.8f}};
        static const PerfCol c2[] = {{UI_MENU_OV_FMT_TEMP, 188}, {UI_MENU_OV_FMT_GB_OF, 888.8f}, {UI_MENU_OV_MAX_MS, 8888.8f}};
        static const PerfCol c3[] = {{UI_MENU_OV_FMT_POWER, 888}, {UI_MENU_OV_FMT_MHZ, 8888}, {UI_MENU_OV_GAME_PCT, 100},
                                     {UI_MENU_OV_GAME_GB, 888.8f}};
        perf_column("##c0", c0, 1, labels, 4);
        perf_column("##c1", c1, 3);
        perf_column("##c2", c2, 3);
        perf_column("##c3", c3, 4);
        perf_label(UI_MENU_OV_GPU, gpu_c);
        perf_cell(UI_MENU_OV_FMT_PCT, s.gpu_pct);
        perf_cell(UI_MENU_OV_FMT_TEMP, s.gpu_temp_c);
        perf_cell(UI_MENU_OV_FMT_POWER, s.gpu_power_w);
        perf_label(UI_MENU_OV_VRAM, gpu_c);
        perf_cell(UI_MENU_OV_FMT_GB, perf_gb(s.vram_used_mb));
        perf_cell(UI_MENU_OV_FMT_GB_OF, perf_gb(s.vram_total_mb));
        perf_cell(UI_MENU_OV_FMT_MHZ, s.gpu_clock_mhz);
        perf_label(UI_MENU_OV_CPU, cpu_c);
        perf_cell(UI_MENU_OV_FMT_PCT, s.cpu_total_pct);
        perf_cell(UI_MENU_OV_FMT_TEMP, s.cpu_temp_c);
        perf_cell(UI_MENU_OV_GAME_PCT, s.cpu_game_pct);
        perf_label(UI_MENU_OV_RAM, ram_c);
        perf_cell(UI_MENU_OV_FMT_GB, perf_gb(s.ram_used_mb));
        perf_cell(UI_MENU_OV_FMT_GB_OF, perf_gb(s.ram_total_mb));
        perf_cell(UI_MENU_OV_GAME_GB, perf_gb(s.ram_game_mb));
        ImGui::TableNextColumn();   // the frame row: no label, the rate in its place
        char b[64];
        float show_fps = (g_perf_fg_tag[0] && g_perf_out_fps > 1.0) ? (float)g_perf_out_fps : s.fps;
        snprintf(b, sizeof b, menu_text(UI_MENU_OV_FPS), show_fps);
        ImGui::TextColored(g_perf_fg_tag[0] ? ImVec4(0.45f, 0.94f, 0.42f, 1.0f) : fps_c, "%s", b);
        perf_cell(UI_MENU_OV_FRAME_MS, s.frame_ms_avg);
        perf_cell(UI_MENU_OV_MAX_MS, s.frame_ms_max);
        ImGui::EndTable();
    }
    if (g_perf_fg_tag[0])
        ImGui::TextColored(ImVec4(0.95f, 0.88f, 0.45f, 1.0f), "%s", g_perf_fg_tag);
    float top = s.frame_ms_max > 50 ? s.frame_ms_max : 50;
    // as wide as the panel the tables size; the plot does not count toward that width, so the panel can still shrink
    ImGuiWindow *win = ImGui::GetCurrentWindow();
    float max_x = win->DC.CursorMaxPos.x;
    ImGui::PlotLines("##ft", s.frame_ms, PERF_HISTORY, 0, nullptr, 0, top, ImVec2(-FLT_MIN, 48 * scale));
    win->DC.CursorMaxPos.x = max_x;
    // per frame, averaged over the last half second; the labels' column stretches, so the numbers end at the panel's
    // right edge, and the table still asks for no more than its widest label and number
    if (ImGui::BeginTable("##perfw", 2, ImGuiTableFlags_SizingFixedFit)) {
        static const PerfCol c1[] = {{UI_MENU_OV_FMT_MS, 888.88f}, {UI_MENU_OV_PER_FRAME, 888.8f}};
        ImGui::TableSetupColumn("##w0", ImGuiTableColumnFlags_WidthStretch);
        perf_column("##w1", c1, 2);
        perf_label(UI_MENU_OV_REPLAY, wait_c);
        perf_cell(UI_MENU_OV_FMT_MS, s.replay_ms);
        perf_label(UI_MENU_OV_GPU_TIME, wait_c);
        perf_cell(UI_MENU_OV_FMT_MS, s.gpu_ms);
        perf_label(UI_MENU_OV_PIPE_WAIT, wait_c);
        perf_cell(UI_MENU_OV_FMT_MS, s.pipe_wait_ms);
        perf_label(UI_MENU_OV_SHADER_WAIT, wait_c);
        perf_cell(UI_MENU_OV_FMT_MS, s.xlate_ms);
        perf_label(UI_MENU_OV_TEX_UPLOADS, wait_c);
        perf_cell(UI_MENU_OV_PER_FRAME, s.tex_uploads);
        ImGui::EndTable();
    }
    perf_picture(t, pic_c);
    const char *pname = input_gamepad_name();
    if (pname) {
        int pct = -1, chg = 0;
        int hp = input_pad_power_info(&pct, &chg);
        if (hp && pct >= 0) {
            ImGui::TextColored(ImVec4(0.4f, 0.9f, 0.5f, 1), "[Controller] %s [%s %d%%]", pname, chg ? "Charging" : "Battery", pct);
        } else {
            ImGui::TextColored(ImVec4(0.4f, 0.9f, 0.5f, 1), "[Controller] %s", pname);
        }
    }
    if (s.gpu_name[0]) ImGui::TextDisabled("%s", s.gpu_name);
    if (s.cpu_name[0]) ImGui::TextDisabled("%s", s.cpu_name);
    ImGui::End();
}

static void perf_draw(const MenuTarget *t, float scale) {
    if (g_perf_mode == 2) return perf_full_draw(t, scale);
    float w = (float)t->width;
    if (!g_perf_mode || !g_perf_fps_num[0]) return;
    // with the menu open: under its window, over the dimming layout_menu drew before
    ImDrawList *dl = g_open.load(std::memory_order_relaxed) ? ImGui::GetBackgroundDrawList() : ImGui::GetForegroundDrawList();
    ImFont *font = ImGui::GetFont();
    float font_sz = 14.5f * scale, pad_x = 9.0f * scale, pad_y = 5.0f * scale, gap = 8.0f * scale;
    const char *parts[5] = {g_perf_fps_num, g_perf_fg_tag, g_perf_1pct_num, g_perf_01pct_num, g_perf_ms_num};
    static const ImU32 cols[5] = {IM_COL32(110, 240, 105, 255), IM_COL32(255, 224, 96, 255),
                                  IM_COL32(210, 225, 245, 225), IM_COL32(180, 205, 235, 200),
                                  IM_COL32(160, 185, 215, 230)};
    float tw = 0;
    int n = 0;
    for (const char *p : parts)
        if (p[0]) tw += (n++ ? gap : 0) + font->CalcTextSizeA(font_sz, FLT_MAX, -1.0f, p).x;
    ImVec2 p_min(w - 12.0f * scale - tw - pad_x * 2, 10.0f * scale);
    ImVec2 p_max(p_min.x + tw + pad_x * 2, p_min.y + font_sz + pad_y * 2);
    dl->AddRectFilled(p_min, p_max, IM_COL32(12, 16, 24, 210), 4.0f * scale);
    float x = p_min.x + pad_x;
    for (int i = 0; i < 5; i++) {
        if (!parts[i][0]) continue;
        dl->AddText(font, font_sz, ImVec2(x, p_min.y + pad_y), cols[i], parts[i]);
        x += font->CalcTextSizeA(font_sz, FLT_MAX, -1.0f, parts[i]).x + gap;
    }
}

extern "C" int menu_overlay_frame(uint64_t frame, const MenuTarget *t, const char **shot) {
    *shot = NULL;
    if (!g_test.parsed) test_parse();
    if (g_test.next_set < g_test.n_sets && frame >= g_test.sets[g_test.next_set].frame) test_apply_sets(frame);
    if (g_perf_save.exchange(0)) cfg_save();
    perf_tick(plat_now_ns(), t);
    bool open = g_open.load(std::memory_order_relaxed);
    if (!open) {
        if (g_save_pending) g_save_pending = opt_save_tick(1);   // closed: the last change goes to dkb.ini now
        if (g_test.at && !g_test.opened && frame >= g_test.at) {
            g_test.opened = frame;
            g_test.page = 0;
            g_tab_request = 0;
            set_open(1);
            open = true;
        } else if (!g_perf_mode) {
            return 0;
        }
    }
    if (g_failed_flag()) {
        set_open(0);
        return 0;
    }
    uint64_t t0 = plat_now_ns();
    if (!g_ctx_ok) make_context();
    float scale = menu_scale(t->height);
    if (!vk_up(t) || (g_font_scale != scale && !fonts_up(scale))) {
        rt_log("menu: Dear ImGui Vulkan back end set-up failed; the menu stays closed");
        g_failed.store(1);
        set_open(0);
        return 0;
    }
    static int g_theme = -1;
    int th = menu_theme_kind();
    if (th != g_theme) {
        g_theme = th;
        style_init(g_base_style);
        g_style_scale = 0;
    }
    if (g_style_scale != scale) {
        ImGui::GetStyle() = g_base_style;
        ImGui::GetStyle().ScaleAllSizes(scale);
        g_style_scale = scale;
    }
    list_gpus(t->instance);
    ImGuiIO &io = ImGui::GetIO();
    int reset = g_reset.exchange(0);
    if (reset) {
        io.ClearInputKeys();
        io.ClearInputMouse();
        g_last_ns = 0;
        g_focus_page = g_tab_request >= 0 ? g_tab_request : g_tab;   // opening: the first row has the cursor
        if (GImGui->OpenPopupStack.Size) ImGui::ClosePopupToLevel(0, false);   // a confirmation left open on closing
        g_modal = false;
    }
    io.DisplaySize = ImVec2((float)t->width, (float)t->height);
    double dt = g_last_ns ? (t0 - g_last_ns) / 1e9 : 1 / 60.0;
    io.DeltaTime = (float)(dt < 1e-4 ? 1e-4 : dt > 0.1 ? 0.1 : dt);
    g_last_ns = t0;
    if (!open) {   // the overlay alone: no input reaches ImGui
    } else if (g_test.page < 0) {
        drain_events(io);
        pad_events(io, reset);
    } else {   // the test hook's pages: the user's input in a background test window must not change settings
        plat_mutex_lock(&ev_lock);
        ev_n = 0;
        plat_mutex_unlock(&ev_lock);
    }
    ImGui_ImplVulkan_NewFrame();
    ImGui::NewFrame();
    if (open) layout_menu(t->width, t->height, scale);
    perf_draw(t, scale);
    ImGui::Render();
    if (t->hdr) {   // the vertex colours as ST 2084 values, white at the interface brightness; the font is coverage only
        HdrSettings hs;
        hdr_settings(&hs);
        ImU32 in = 0, out = hdr_encode_ui(0, (float)hs.ui);
        for (ImDrawList *l : ImGui::GetDrawData()->CmdLists)
            for (ImDrawVert &v : l->VtxBuffer) {
                if (v.col != in) in = v.col, out = hdr_encode_ui(in, (float)hs.ui);
                v.col = out;
            }
    }
    if (open) g_save_pending = opt_save_tick(0);
    g_cost_ns += plat_now_ns() - t0;
    if (g_test.page >= 0 && frame >= g_test.opened + g_test.per_page * (uint64_t)(g_test.page + 1)) {
        static char path[512];   // this frame's image goes to a file; then the next tab, or the menu closes
        const char *dir = cfg_get("NS2_MENU_TEST_DIR");
        snprintf(path, sizeof path, "%s/menu-test-%llu-%d.png", dir ? dir : ".", (unsigned long long)frame, g_test.page);
        *shot = path;
        if (++g_test.page == TAB_COUNT) {
            g_test.page = -1;
            set_open(0);   // the next frame lays out nothing
        } else {
            g_tab_request = g_test.page;
        }
    }
    return ImGui::GetDrawData()->TotalVtxCount > 0;
}

extern "C" void menu_overlay_draw(VkCommandBuffer cb) {
    uint64_t t0 = plat_now_ns();
    ImDrawData *dd = ImGui::GetDrawData();
    if (const int split = eyes_split()) {
        ImDrawData both = *dd;
        both.CmdLists.resize(0);
        for (int eye = 0; eye < 2; eye++) {
            const ImVec2 k = split == 2 ? ImVec2(1, 0.5f) : ImVec2(0.5f, 1);
            const ImVec2 o = !eye ? ImVec2(0, 0)
                             : split == 2 ? ImVec2(0, dd->DisplaySize.y / 2) : ImVec2(dd->DisplaySize.x / 2, 0);
            for (ImDrawList *l : dd->CmdLists) {
                ImDrawList *copy = l->CloneOutput();
                for (ImDrawVert &v : copy->VtxBuffer) v.pos = ImVec2(v.pos.x * k.x + o.x, v.pos.y * k.y + o.y);
                for (ImDrawCmd &cmd : copy->CmdBuffer) {
                    ImVec4 &r = cmd.ClipRect;
                    r = ImVec4(r.x * k.x + o.x, r.y * k.y + o.y, r.z * k.x + o.x, r.w * k.y + o.y);
                }
                both.CmdLists.push_back(copy);
            }
        }
        both.CmdListsCount = both.CmdLists.Size;
        both.TotalVtxCount *= 2, both.TotalIdxCount *= 2;
        ImGui_ImplVulkan_RenderDrawData(&both, cb);
        for (ImDrawList *l : both.CmdLists) IM_DELETE(l);
    } else {
        ImGui_ImplVulkan_RenderDrawData(dd, cb);
    }
    g_cost_ns += plat_now_ns() - t0;
    if (++g_cost_frames == 600) {
        rt_log("menu: %.3f ms CPU per open frame (layout and recording, mean of 600)", g_cost_ns / 600 / 1e6);
        g_cost_ns = g_cost_frames = 0;
    }
}
