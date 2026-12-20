// Vulkan surface and swapchain, present blit, 60 Hz vsync thread, focus: the window-system-free half of the window
// (the other half: gfx_window_win.c with Win32, gfx_window_sdl.c with SDL, through gfx_wsys.h).
// Swapchain set-up ported from LAS Recomp, runtime/nvn/vulkan/device.c:254-330 (https://github.com/peiikai/LASRecomp @
// da35b83a9611d046a9a681aae668d7085954d37f, MIT, Copyright (c) 2026 Peiikai). Focus and vsync behaviour from
// MacNativeGames, games/totk/runtime/frontend.m:88-97, 175-176, 350-352 (https://github.com/ly05010419/MacNativeGames @
// b75be8cfa704df3701e86130c8ced268e79d6b11, MIT, Copyright (c) 2026 MacNativeGames contributors).
//
// Threads: the window thread (the back end's) owns the window and never runs guest code. The vsync thread signals the
// bound system events. Presents come from any host thread (the back end's present worker) and take g_pl; every queue
// submission takes the recursive queue lock (vk_queue_lock). The swapchain is rebuilt lazily: a resize only marks it
// dirty (gfx_window_mark_dirty), the next present (or gfx_window_resize) rebuilds it.
//
// The in-game menu (ui/menu.h) draws over the game image in the present's command buffer, after the blit. The window's
// size and fullscreen state are the settings NS2_WINDOW_SIZE and NS2_FULLSCREEN, which the back end applies at start
// and whenever a cfg_set changes them (window_settings_live -> gfx_window_apply_settings).
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "flight.h"
#include "fs.h"
#include "gfx.h"
#include "gfx_wsys.h"
#include "hdr.h"
#include "nvn_api.h"
#include "ui/menu.h"
#include "stereo.h"
#include "stereo_leia.h"
#include "vk.h"
#include "vk_dlss.h"
#include "vk_fg.h"
#include "vk_framewarp.h"
#include "vk_fsr_fg.h"
#include "vk_temporal.h"
#include "vk_xefg.h"
#include "platform/platform.h"
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <vulkan/vulkan_win32.h>
#endif

#define FRAMES 8
#define MAX_IMAGES 16
#define VSYNC_NS 1000000000ull
#define VSYNC_HZ 60

// ---- queue lock
static PlatRMutex g_ql;
void vk_queue_lock(void) { plat_rmutex_lock(&g_ql); }
void vk_queue_unlock(void) { plat_rmutex_unlock(&g_ql); }

// ---- window state shared with the back end
static VkSurfaceKHR g_surface;
static volatile int32_t g_dirty;               // the window was resized; swapchain stale
static volatile int32_t g_focused = 1;
static volatile int32_t g_focus_msgs;
static PlatRMutex g_start_lock;       // gfx_window_start / vsync start
static int g_started;

void gfx_window_mark_dirty(void) { plat_xchg32(&g_dirty, 1); }

// The window gained or lost the focus: the game hears it as nn::oe's focus state and a notification message.
void gfx_window_focus_changed(int in) {
    plat_xchg32(&g_focused, in);
    oe_set_focus(in);                          // pinned to 1 by NS2_ASSUME_FOCUS inside
    oe_push_message(OE_MSG_FOCUS_STATE_CHANGED);
    plat_inc32(&g_focus_msgs);
    rt_log("gfx: window %s the focus", in ? "gained" : "lost");
}

// The window was closed: the process ends with it, as in MNG, once a save Commit still running in the background is
// done.
void gfx_window_closed(void) {
    rt_log("gfx: window closed; exiting");
    fs_save_flush();
    vk_pipeline_save();
    gfx_shader_fold_user_pack();
    prof_write();   // plat_exit runs no atexit handlers
    plat_exit(0);
}

// NS2_FULLSCREEN: 0 = Windowed, 1 = Fullscreen, 2 / borderless = Borderless (DWM-Safe).
// NS2_WINDOW_SIZE=<w>x<h>: client area of the window (the swapchain follows the window; the game image is scaled to it).
int gfx_cfg_fullscreen(void) {
    const char *v = cfg_value("NS2_FULLSCREEN");
    if (!v || !*v || !strcmp(v, "0") || !strcmp(v, "false") || !strcmp(v, "off") || !strcmp(v, "windowed")) return 0;
    if (!strcmp(v, "2") || !strcmp(v, "borderless")) return 2;
    return 1;
}

void gfx_cfg_window_size(int *w, int *h) {
    int x = 0, y = 0;
    if (sscanf(cfg_value("NS2_WINDOW_SIZE"), "%dx%d", &x, &y) != 2 || x < 640 || y < 360 || x > 7680 || y > 4320)
        sscanf(cfg_meta("WINDOW_SIZE")->def, "%dx%d", &x, &y);   // unparsable or out of range: the default
    *w = x;
    *h = y;
}

// The refresh rate of the window's monitor (NS2_FPS_LIMIT=display), measured by the back end's window thread when the
// window opens, lands on another monitor or the display mode changes; readers take the stored value.
static volatile int32_t g_rate_mhz;   // millihertz, 0 unknown

void gfx_window_set_refresh(double hz) {
    int32_t mhz = (int32_t)(hz * 1000 + 0.5);
    if (plat_xchg32(&g_rate_mhz, mhz) != mhz) rt_log("gfx: monitor refresh rate %.3f Hz", hz);
}

double gfx_window_refresh_hz(void) { return plat_cas32(&g_rate_mhz, 0, 0) / 1000.0; }

// ---- swapchain and present state (g_pl)
static PlatRMutex g_pl;
static VkSwapchainKHR g_sc;
static VkFormat g_sc_fmt;
static VkExtent2D g_sc_ext;
static int g_sc_hdr;                        // the swapchain is HDR10 (ST 2084, Rec. 2020), see hdr.h
static int g_src_hdr;                       // the presented images hold ST 2084 values
static int g_scaler;                        // the last present: 0 the game image 1:1, 1 scaled by the blit, 2 by upscaler
static uint32_t g_sc_n;
static VkImage g_sc_img[MAX_IMAGES];
static VkImageView g_sc_view[MAX_IMAGES];   // colour attachment views for the menu overlay
static VkSemaphore g_render_done[MAX_IMAGES];
static VkCommandPool g_pool;
static VkCommandBuffer g_cb[FRAMES];
static VkCommandBuffer g_cb_woven[FRAMES];   // what follows the weaving of a frame on a LeiaSR display
static VkFence g_fence[FRAMES];
static VkSemaphore g_acquire[FRAMES];
// The perf line's present figure (perf_present_gpu): the blit, colour adjustment, upscaler and overlay go to the queue
// outside vk_sync.c's timed submissions. Each slot's pair is read when its fence is waited for again.
static VkQueryPool g_ts_pool;
static int g_ts_state;   // 0 not set up, 1 ready, -1 no timestamps
static float g_ts_period;
static uint8_t g_ts_on[FRAMES];
static uint8_t g_ts_is_fg[FRAMES];
static volatile uint64_t g_fg_gpu_ns;   // smoothed EMA of optical-flow FG GPU time for OLED-safe flip pacing

static void present_ts_consume(VkCtx *c, unsigned slot) {
    if (!g_ts_on[slot]) return;
    uint64_t tv[2];
    if (g_ts_pool && vkGetQueryPoolResults(c->device, g_ts_pool, 2 * slot, 2, sizeof tv, tv, sizeof tv[0],
                                           VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && tv[1] >= tv[0]) {
        uint64_t ns = (uint64_t)((double)(tv[1] - tv[0]) * g_ts_period);
        if (perf_gpu_timing()) perf_present_gpu(ns);
        if (g_ts_is_fg[slot] && ns <= 10000000ull) {
            uint64_t capped = ns > 4000000ull ? 4000000ull : ns;
            uint64_t prev = __atomic_load_n(&g_fg_gpu_ns, __ATOMIC_RELAXED);
            uint64_t next = prev ? (prev * 7ull + capped) / 8ull : capped;
            __atomic_store_n(&g_fg_gpu_ns, next, __ATOMIC_RELAXED);
        }
    }
    g_ts_on[slot] = 0;
    g_ts_is_fg[slot] = 0;
}

uint64_t vk_present_fg_gpu_ns(void) { return __atomic_load_n(&g_fg_gpu_ns, __ATOMIC_RELAXED); }
static unsigned g_frame;
static int g_capture;
static VkBuffer g_cap_buf;
static VmaAllocation g_cap_alloc;
static uint8_t *g_cap_ptr;
static VkDeviceSize g_cap_size;
static int g_cap_w, g_cap_h, g_cap_valid;
typedef struct {
    uint32_t idx;
    uint64_t pid;
    int xefg_mode;
    uint32_t xefg_slot;
    uint64_t xefg_sig_val;
    int xefg_reset;
    float xefg_dt_ms;
} PendingFlip;
static PendingFlip g_pending_flips[MAX_IMAGES];
static int g_pending_flip_n;
static uint64_t g_sc_gen = 1;
static int g_sc_dlssg;
static int g_sc_is_fsr_fg;       // 1 when g_sc is AMD FidelityFX FrameInterpolationSwapChainVK
static int g_xefg_mode;          // 1 when Intel XeSS-FG Vulkan->DX12 bridge owns HWND (g_sc is VK_NULL_HANDLE)
static uint64_t g_xefg_last_ns;
static int g_fg_hist_ready;      // 1 when vk_fg_capture_record has >=2 valid real frames for optical-flow interpolation
static int g_last_overlay;       // 1 when the latest real frame had ImGui overlay enabled (drawn on FG frames too)

// ---- NS2_FLIGHT thumbnails (flight.c; g_pl): each present also blits the swapchain image down into slot frame % g_th_n
// of a host-visible ring. A slot's tag names the frame it holds complete; recording a new frame clears the tag first,
// and the tag is set once the fence of that present has signalled.
#define TH_BYTES ((VkDeviceSize)FLIGHT_THUMB_W * FLIGHT_THUMB_H * 4)
static int g_th_n, g_th_failed;
static uint64_t g_th_frame;                // frame of the next vk_present_image call (vk_thumbs_frame)
static uint64_t *g_th_tag;                 // per ring slot
static uint64_t g_th_pending[FRAMES];      // per fence slot: the frame whose thumbnail its submission writes
static VkImage g_th_img;
static VmaAllocation g_th_img_alloc;
static VkFormat g_th_fmt;
static VkBuffer g_th_buf;
static VmaAllocation g_th_alloc;
static uint8_t *g_th_ptr;

// ---- vsync
static PlatMutex g_vs_lock = PLAT_MUTEX_INIT;
static uint64_t g_vs_ev[16];
static int g_vs_nev;
static volatile int32_t *g_vs_ctr[4];
static int g_vs_nctr;
static volatile int64_t g_ticks;
static volatile int64_t g_vs_start_ns;
static int g_vs_started;

static void vsync_main(void *arg) {
    (void)arg;
    plat_thread_priority(PLAT_PRIO_HIGHEST);
    uint64_t n = 0;
    for (;;) {
        uint64_t start = (uint64_t)g_vs_start_ns;
        uint64_t due = start + (n + 1) * VSYNC_NS / VSYNC_HZ;
        uint64_t now = kern_now_ns();
        if (now > due + 100000000ull) {                  // the process stalled: restart the schedule, no catch-up burst
            g_vs_start_ns = (int64_t)(now - (n + 1) * VSYNC_NS / VSYNC_HZ);
        } else if (due > now) {
            if (due - now > 1500000ull) plat_wait_ns(due - now - 1000000ull);
            for (;;) {
                now = kern_now_ns();
                if (now >= due) break;
                if (due - now > 200000ull) plat_yield();
                else plat_pause();
            }
        }
        n++;
        plat_xchg64(&g_ticks, (int64_t)n);
        uint64_t ev[16];
        volatile int32_t *ctr[4];
        int ne, nc;
        plat_mutex_lock_shared(&g_vs_lock);
        ne = g_vs_nev;
        nc = g_vs_nctr;
        memcpy(ev, g_vs_ev, sizeof ev);
        memcpy(ctr, g_vs_ctr, sizeof ctr);
        plat_mutex_unlock_shared(&g_vs_lock);
        for (int i = 0; i < nc; i++) plat_inc32(ctr[i]);
        for (int i = 0; i < ne; i++) kern_signal_system_event(ev[i]);
    }
    return;
}

static void vsync_ensure(void) {
    plat_rmutex_lock(&g_start_lock);
    if (!g_vs_started) {
        g_vs_started = 1;
        g_vs_start_ns = (int64_t)kern_now_ns();
        if (!plat_thread_spawn(vsync_main, NULL, "vsync", 0)) rt_fatal("gfx: cannot start the vsync thread");
    }
    plat_rmutex_unlock(&g_start_lock);
}

void gfx_vsync_bind(uint64_t system_event) {
    plat_mutex_lock(&g_vs_lock);
    int have = 0;
    for (int i = 0; i < g_vs_nev; i++) have |= g_vs_ev[i] == system_event;
    if (!have) {
        if (g_vs_nev == 16) rt_fatal("gfx: more than 16 vsync events");
        g_vs_ev[g_vs_nev++] = system_event;
    }
    plat_mutex_unlock(&g_vs_lock);
    vsync_ensure();
}

void gfx_vsync_bind_counter(volatile int32_t *counter) {
    plat_mutex_lock(&g_vs_lock);
    if (g_vs_nctr == 4) rt_fatal("gfx: more than 4 vsync counters");
    g_vs_ctr[g_vs_nctr++] = counter;
    plat_mutex_unlock(&g_vs_lock);
    vsync_ensure();
}

uint64_t gfx_vsync_ticks(void) { return (uint64_t)plat_cas64(&g_ticks, 0, 0); }
uint64_t gfx_vsync_time_ns(uint64_t tick) { return (uint64_t)g_vs_start_ns + tick * VSYNC_NS / VSYNC_HZ; }

// ---- focus
int gfx_window_focused(void) { return g_focused; }
unsigned gfx_window_focus_messages(void) { return (unsigned)g_focus_msgs; }

void vk_upscaler_log(const char *fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    rt_log("[UPSCALER] %s", buf);
}

static void reflex_apply_locked(void);
static void antilag_apply_locked(void);
static void xell_apply_locked(void);
static void hdr_metadata_locked(void);
static void fg_apply_locked(void);

// Present path (g_pl held): a settings change (cfg_version) reaches the window thread, which applies a changed size or
// fullscreen; a changed NS2_VK_PRESENT rebuilds the swapchain at this present.
static void window_settings_live(void) {
    static unsigned seen;
    static int started;
    static char present[16];   // the NS2_VK_PRESENT the swapchain was made with
    unsigned v = cfg_version();
    if (started && v == seen) return;
    seen = v;
    res_apply_live();
    res_fov_live();
    const char *e = cfg_value("NS2_VK_PRESENT");
    if (!started || strncmp(e, present, sizeof present - 1)) {
        snprintf(present, sizeof present, "%s", e);
        if (started) plat_xchg32(&g_dirty, 1);
    }
    if (started) gfx_window_apply_settings();
    if (started) hdr_metadata_locked();
    reflex_apply_locked();
    antilag_apply_locked();
    fg_apply_locked();
    xell_apply_locked();
    if (started) {
        int want_dlssg = vk_dlssg_frames() > 0;
        int want_fsr_fg = !want_dlssg && !stereo_active() && vk_fsr_fg_wanted() && vk_fsr_fg_available();
        int want_xefg = !want_dlssg && !want_fsr_fg && !stereo_active() && vk_xefg_wanted();
        if (want_dlssg != g_sc_dlssg || want_fsr_fg != g_sc_is_fsr_fg || want_xefg != g_xefg_mode)
            plat_xchg32(&g_dirty, 1);
    }
    if (g_xefg_mode) {
        const char *ms = cfg_value("NS2_FG_MULT");
        int want_mult = !strcmp(ms, "4x") || !strcmp(ms, "6x") ? 4 : !strcmp(ms, "3x") ? 3 : 2;
        vk_xefg_set_mult(want_mult);
    }
    started = 1;
}

// ---- swapchain
static const char *g_present_got = "";   // the NS2_VK_PRESENT value of the mode the swapchain got; "" before one

typedef struct {
    PFN_vkCreateSwapchainKHR create;
    PFN_vkDestroySwapchainKHR destroy;
    PFN_vkGetSwapchainImagesKHR images;
    PFN_vkAcquireNextImageKHR acquire;
    PFN_vkQueuePresentKHR present;
} ScFns;
static ScFns g_sc_fns;
static int g_sc_fns_ready;

static const ScFns *sc_fns(void) {
    if (!g_sc_fns_ready) {
        g_sc_fns = (ScFns){vkCreateSwapchainKHR, vkDestroySwapchainKHR, vkGetSwapchainImagesKHR,
                           vkAcquireNextImageKHR, vkQueuePresentKHR};
        PFN_vkVoidFunction p;
        if ((p = vk_dlss_proc("vkCreateSwapchainKHR"))) g_sc_fns.create = (PFN_vkCreateSwapchainKHR)p;
        if ((p = vk_dlss_proc("vkDestroySwapchainKHR"))) g_sc_fns.destroy = (PFN_vkDestroySwapchainKHR)p;
        if ((p = vk_dlss_proc("vkGetSwapchainImagesKHR"))) g_sc_fns.images = (PFN_vkGetSwapchainImagesKHR)p;
        if ((p = vk_dlss_proc("vkAcquireNextImageKHR"))) g_sc_fns.acquire = (PFN_vkAcquireNextImageKHR)p;
        if ((p = vk_dlss_proc("vkQueuePresentKHR"))) g_sc_fns.present = (PFN_vkQueuePresentKHR)p;
        if (g_sc_fns.present != vkQueuePresentKHR)
            rt_log("gfx: swapchain calls routed through NVIDIA Streamline");
        g_sc_fns_ready = 1;
    }
    return &g_sc_fns;
}

static void sc_fns_reset(void) { g_sc_fns_ready = 0; g_sc_dlssg = 0; }

// ---- NVIDIA Reflex Low Latency (VK_NV_low_latency2)
static PFN_vkSetLatencySleepModeNV g_reflex_set_mode;
static PFN_vkLatencySleepNV g_reflex_sleep;
static PFN_vkSetLatencyMarkerNV g_reflex_marker;
static VkSemaphore g_reflex_sem;
static uint64_t g_reflex_val;
static uint64_t g_reflex_frame_next;
static uint64_t g_reflex_present_id;
static uint64_t g_last_pid;
static int g_reflex_mode = -1;   // 0=off, 1=on, 2=boost
static uint32_t g_reflex_min_us = 1;

static void reflex_apply_locked(void) {
    VkCtx *c = vk_ctx();
    if (!c || vk_dlssg_reflex() || !c->has_nv_reflex || !g_sc || g_sc_is_fsr_fg || g_xefg_mode) return;
    if (!g_reflex_set_mode) {
        g_reflex_set_mode = (PFN_vkSetLatencySleepModeNV)vkGetDeviceProcAddr(c->device, "vkSetLatencySleepModeNV");
        g_reflex_sleep = (PFN_vkLatencySleepNV)vkGetDeviceProcAddr(c->device, "vkLatencySleepNV");
        g_reflex_marker = (PFN_vkSetLatencyMarkerNV)vkGetDeviceProcAddr(c->device, "vkSetLatencyMarkerNV");
    }
    if (!g_reflex_set_mode) return;
    if (!g_reflex_sem) {
        VkSemaphoreTypeCreateInfo st = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
                                        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE, .initialValue = 0};
        VkSemaphoreCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &st};
        vkCreateSemaphore(c->device, &si, NULL, &g_reflex_sem);
        g_reflex_val = 0;
    }
    const char *m = cfg_value("NS2_REFLEX");
    int mode = !strcmp(m, "boost") ? 2 : !strcmp(m, "on") ? 1 : 0;
    if (vk_fg_active_multiplier() >= 3 && mode > 0) mode = 0;   // Notebook §3.3: avoid render-thread vkLatencySleepNV stalls during 3x/4x FG
    double hz = frame_step_limit_hz();
    uint32_t min_us = hz > 0 ? (uint32_t)(1000000.0 / hz + 0.5) : 0;
    if (mode == g_reflex_mode && min_us == g_reflex_min_us) return;
    g_reflex_mode = mode;
    g_reflex_min_us = min_us;
    VkLatencySleepModeInfoNV mi = {
        .sType = VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV,
        .lowLatencyMode = mode > 0 ? VK_TRUE : VK_FALSE,
        .lowLatencyBoost = mode == 2 ? VK_TRUE : VK_FALSE,
        .minimumIntervalUs = min_us
    };
    VkResult r = g_reflex_set_mode(c->device, g_sc, &mi);
    rt_log("REFLEX: NVIDIA Reflex Low Latency -> %s (minInterval=%u us, VK_NV_low_latency2=%s)",
           mode == 2 ? "ON + BOOST" : mode == 1 ? "ON" : "OFF", min_us, r == VK_SUCCESS ? "OK" : "ERR");
}

void vk_reflex_marker_id(int marker, uint64_t pid) {
    if (pid) vk_xell_marker((uint32_t)pid, marker);
    if (vk_dlssg_reflex()) {
        if (marker == 0 || !pid) return;   // SL_PCL_SIM_START already emitted by vk_dlss_reflex_frame_start
        vk_dlss_pcl_marker(marker, (uint32_t)pid);
        return;
    }
    VkCtx *c = vk_ctx();
    if (!c || !c->has_nv_reflex || !g_reflex_marker || g_reflex_mode <= 0 || !pid) return;
    plat_rmutex_lock(&g_pl);
    if (!g_sc || g_sc_is_fsr_fg || g_xefg_mode) {
        plat_rmutex_unlock(&g_pl);
        return;
    }
    VkSetLatencyMarkerInfoNV mi = {
        .sType = VK_STRUCTURE_TYPE_SET_LATENCY_MARKER_INFO_NV,
        .presentID = pid,
        .marker = (VkLatencyMarkerNV)marker
    };
    g_reflex_marker(c->device, g_sc, &mi);
    plat_rmutex_unlock(&g_pl);
}

void vk_reflex_marker(int marker) {
    vk_reflex_marker_id(marker, vk_reflex_current_present_id());
}

int vk_has_reflex(void) {
    if (vk_dlssg_reflex()) return 1;
    VkCtx *c = vk_ctx();
    return c ? c->has_nv_reflex : 0;
}

uint64_t vk_reflex_frame_reserve(void) {
    return __atomic_add_fetch(&g_reflex_frame_next, 1, __ATOMIC_RELAXED);
}

void vk_reflex_frame_publish(uint64_t id) {
    __atomic_store_n(&g_reflex_present_id, id, __ATOMIC_RELEASE);
}

uint64_t vk_reflex_begin_frame(void) {
    uint64_t id = vk_reflex_frame_reserve();
    vk_reflex_frame_publish(id);
    return id;
}

uint64_t vk_reflex_current_present_id(void) {
    return __atomic_load_n(&g_reflex_present_id, __ATOMIC_ACQUIRE);
}

void vk_reflex_sleep_id(uint64_t fid) {
    if (vk_dlssg_reflex()) {
        uint32_t use_fid = (uint32_t)(fid ? fid : vk_reflex_current_present_id());
        vk_dlss_reflex_frame_start(use_fid);
        return;
    }
    VkCtx *c = vk_ctx();
    if (!c || !c->has_nv_reflex || !g_reflex_sleep || !g_reflex_sem || g_reflex_mode <= 0) return;
    plat_rmutex_lock(&g_pl);
    if (!g_sc || g_sc_is_fsr_fg || g_xefg_mode) {
        plat_rmutex_unlock(&g_pl);
        return;
    }
    uint64_t val = __atomic_add_fetch(&g_reflex_val, 1, __ATOMIC_RELAXED);
    VkLatencySleepInfoNV si = {
        .sType = VK_STRUCTURE_TYPE_LATENCY_SLEEP_INFO_NV,
        .signalSemaphore = g_reflex_sem,
        .value = val
    };
    VkResult r = g_reflex_sleep(c->device, g_sc, &si);
    plat_rmutex_unlock(&g_pl);
    if (r == VK_SUCCESS) {
        VkSemaphoreWaitInfo wi = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .semaphoreCount = 1,
            .pSemaphores = &g_reflex_sem,
            .pValues = &val
        };
        vkWaitSemaphores(c->device, &wi, 50000000ull);
    }
}

void vk_reflex_sleep(void) {
    vk_reflex_sleep_id(vk_reflex_current_present_id());
}

// ---- AMD Anti-Lag 2 (VK_AMD_anti_lag)
typedef struct {
    VkStructureType sType;
    void *pNext;
    int stage;
    uint64_t frameIndex;
} AntiLagPresInfoAMD;

typedef struct {
    VkStructureType sType;
    const void *pNext;
    int mode;
    uint32_t maxFPS;
    const AntiLagPresInfoAMD *pPresentationInfo;
} AntiLagDataAMD;

typedef void(VKAPI_PTR *AntiLagUpdateFn)(VkDevice, const AntiLagDataAMD *);
static AntiLagUpdateFn g_antilag_update;
static int g_antilag_mode = -1;
static uint64_t g_antilag_frame = 1;

static void antilag_apply_locked(void) {
    VkCtx *c = vk_ctx();
    if (!c) return;
    if (c->has_amd_antilag && !g_antilag_update)
        g_antilag_update = (AntiLagUpdateFn)vkGetDeviceProcAddr(c->device, "vkAntiLagUpdateAMD");
    int mode = (c->has_amd_antilag && g_antilag_update && !strcmp(cfg_value("NS2_ANTILAG2"), "on")) ? 1 : 0;
    if (mode == g_antilag_mode) return;
    g_antilag_mode = mode;
    if (!c->has_amd_antilag) return;
    vk_upscaler_log("ANTILAG2: AMD Anti-Lag 2 -> %s (VK_AMD_anti_lag=ENGAGED, GPU='%s')", mode ? "ON" : "OFF",
                    c->props.deviceName);
}

void vk_antilag_sleep(void) {
    VkCtx *c = vk_ctx();
    if (!c || !c->has_amd_antilag || !g_antilag_update || g_antilag_mode <= 0) return;
    uint64_t fidx = __atomic_add_fetch(&g_antilag_frame, 1, __ATOMIC_RELAXED);
    AntiLagPresInfoAMD pi = {.sType = (VkStructureType)1000476002, .stage = 0 /* VK_ANTI_LAG_STAGE_INPUT_AMD */,
                             .frameIndex = fidx};
    double hz = frame_step_limit_hz();
    AntiLagDataAMD ad = {.sType = (VkStructureType)1000476001, .mode = 1 /* VK_ANTI_LAG_MODE_ON_AMD */,
                         .maxFPS = hz > 0 ? (uint32_t)(hz + 0.5) : 0, .pPresentationInfo = &pi};
    g_antilag_update(c->device, &ad);
}

void vk_antilag_present(void) {
    VkCtx *c = vk_ctx();
    if (!c || !c->has_amd_antilag || !g_antilag_update || g_antilag_mode <= 0) return;
    uint64_t fidx = __atomic_load_n(&g_antilag_frame, __ATOMIC_RELAXED);
    AntiLagPresInfoAMD pi = {.sType = (VkStructureType)1000476002, .stage = 1 /* VK_ANTI_LAG_STAGE_PRESENT_AMD */,
                             .frameIndex = fidx};
    double hz = frame_step_limit_hz();
    AntiLagDataAMD ad = {.sType = (VkStructureType)1000476001, .mode = 1 /* VK_ANTI_LAG_MODE_ON_AMD */,
                         .maxFPS = hz > 0 ? (uint32_t)(hz + 0.5) : 0, .pPresentationInfo = &pi};
    g_antilag_update(c->device, &ad);
}

static void xell_apply_locked(void) {
    VkCtx *c = vk_ctx();
    if (!c) return;
    const char *xv = cfg_value("NS2_XELL");
    int want_dlssg = vk_dlssg_frames() > 0;
    int want_fsr_fg = !want_dlssg && !stereo_active() && vk_fsr_fg_wanted() && vk_fsr_fg_available();
    int want_xefg = !want_dlssg && !want_fsr_fg && !stereo_active() && vk_xefg_wanted();
    int want = (xv && (!strcmp(xv, "on") || !strcmp(xv, "1") || !strcmp(xv, "boost"))) ||
               vk_xefg_active() || want_xefg;
    // Leave minimumIntervalUs=0 so XeLL performs pure low-latency queue pacing without fighting DXGI Present(1,0)
    // vblank alignment; guest frame pacing (nvn_api_obj.c) enforces NS2_FPS_LIMIT directly.
    vk_xell_update(c, want, 0);
}

// ---- Multi-Vendor Frame Generation (Streamline DLSS-G / AMD Native Vulkan FSR FG / Intel XeSS-FG / GPU Optical Flow)
static int g_fg_mult = 1;
static char g_fg_logged[160];

static void fg_apply_locked(void) {
    VkCtx *c = vk_ctx();
    if (!c) return;
    // Not in 3D: every kind would blend the two eyes' pictures where they meet, or read one eye's motion for both.
    const char *mode = stereo_active() ? "off" : cfg_value("NS2_FG_MODE");
    const char *mult_s = cfg_value("NS2_FG_MULT");
    int prev_mult = __atomic_load_n(&g_fg_mult, __ATOMIC_RELAXED);
    if (!mode || !*mode || !strcmp(mode, "off")) {
        __atomic_store_n(&g_fg_mult, 1, __ATOMIC_RELAXED);
        g_fg_hist_ready = 0;
        vk_fg_reset_history();
        if (strcmp(g_fg_logged, "off")) {
            snprintf(g_fg_logged, sizeof g_fg_logged, "off");
            vk_upscaler_log("FG: Frame Generation -> OFF");
        }
        if ((g_sc || g_xefg_mode) &&
            (g_sc_is_fsr_fg || g_xefg_mode || g_sc_dlssg || (prev_mult > 1 && !strcmp(cfg_value("NS2_VK_PRESENT"), "fifo"))))
            plat_xchg32(&g_dirty, 1);
        return;
    }
    if (!strcmp(mode, "dlss_fg")) {
        __atomic_store_n(&g_fg_mult, 1, __ATOMIC_RELAXED);
        g_fg_hist_ready = 0;
        vk_fg_reset_history();
        uint32_t dg = vk_dlssg_frames();
        if ((g_sc || g_xefg_mode) && (g_sc_is_fsr_fg || g_xefg_mode || ((dg > 0) != g_sc_dlssg)))
            plat_xchg32(&g_dirty, 1);
        char sig[160];
        snprintf(sig, sizeof sig, "dlss_fg|%u", dg + 1);
        if (strcmp(sig, g_fg_logged)) {
            snprintf(g_fg_logged, sizeof g_fg_logged, "%s", sig);
            if (dg > 0)
                vk_upscaler_log("FG: Frame Generation -> NVIDIA Streamline DLSS-G | Multiplier=%ux (%u generated per render) | GPU='%s'",
                                dg + 1, dg, c->props.deviceName);
            else
                vk_upscaler_log("FG: NVIDIA DLSS Frame Generation unavailable on this GPU/platform (requires RTX 40/50 + Streamline DLLs); select Optical Flow for universal GPU FG");
        }
        return;
    }
    int want_fsr_fg = vk_fsr_fg_wanted() && vk_fsr_fg_available();
    if (want_fsr_fg) {
        __atomic_store_n(&g_fg_mult, 1, __ATOMIC_RELAXED);
        g_fg_hist_ready = 0;
        vk_fg_reset_history();
        if ((g_sc || g_xefg_mode) && (!g_sc_is_fsr_fg || g_xefg_mode || g_sc_dlssg))
            plat_xchg32(&g_dirty, 1);
        const char *sig = "fsr_fg|2";
        if (strcmp(sig, g_fg_logged)) {
            snprintf(g_fg_logged, sizeof g_fg_logged, "%s", sig);
            vk_upscaler_log("FG: Frame Generation -> AMD FSR Frame Gen (Native Vulkan) | Multiplier=2x (1 generated per render) | GPU='%s'",
                            c->props.deviceName);
        }
        return;
    }
    int want_xefg = vk_xefg_wanted();
    if (want_xefg) {
        __atomic_store_n(&g_fg_mult, 1, __ATOMIC_RELAXED);
        g_fg_hist_ready = 0;
        vk_fg_reset_history();
        if ((g_sc || g_xefg_mode) && (!g_xefg_mode || g_sc_is_fsr_fg || g_sc_dlssg))
            plat_xchg32(&g_dirty, 1);
        int xm = vk_xefg_active() ? vk_xefg_active_multiplier()
                                  : (!strcmp(mult_s, "4x") || !strcmp(mult_s, "6x") ? 4 : !strcmp(mult_s, "3x") ? 3 : 2);
        char sig[160];
        snprintf(sig, sizeof sig, "xefg|%d|%d", xm, vk_xefg_active());
        if (strcmp(sig, g_fg_logged)) {
            snprintf(g_fg_logged, sizeof g_fg_logged, "%s", sig);
            vk_upscaler_log("FG: Frame Generation -> Intel XeSS-FG (Vulkan->DX12 Bridge) | Multiplier=%dx (%d interpolated per render) | GPU='%s'",
                            xm, xm > 1 ? xm - 1 : 1, c->props.deviceName);
        }
        return;
    }
    int mult = 2;
    if (!strcmp(mult_s, "6x")) {
        mult = c->gpu_is_rtx50 ? 6 : 4;
    } else if (!strcmp(mult_s, "4x")) {
        mult = 4;
    } else if (!strcmp(mult_s, "3x")) {
        mult = 3;
    }
    __atomic_store_n(&g_fg_mult, mult, __ATOMIC_RELAXED);
    if ((g_sc || g_xefg_mode) && (g_sc_is_fsr_fg || g_xefg_mode || g_sc_dlssg))
        plat_xchg32(&g_dirty, 1);
    else if (g_sc && !strcmp(gfx_window_present_mode(), "fifo")) {
        double hz = gfx_window_refresh_hz();
        if (hz <= 1.0 || hz < 60.0 * mult - 5.0) plat_xchg32(&g_dirty, 1);
    }
    char sig[160];
    snprintf(sig, sizeof sig, "%s|%d", mode, mult);
    if (strcmp(sig, g_fg_logged)) {
        snprintf(g_fg_logged, sizeof g_fg_logged, "%s", sig);
        const char *mname = (!strcmp(mode, "fsr3_fg") || !strcmp(mode, "fsr4_fg") || !strcmp(mode, "fsr_fg"))
                                ? "AMD FSR 3 FG (GPU Optical Flow fallback)"
                          : (!strcmp(mode, "xefg") || !strcmp(mode, "xess_fg"))
                                ? "Intel XeSS-FG (GPU Optical Flow fallback)"
                          : "GPU Optical Flow";
        vk_upscaler_log("FG: Frame Generation -> %s (%s) | Multiplier=%dx (%d interpolated per render) | GPU='%s'",
                        mname, mode, mult, mult - 1, c->props.deviceName);
    }
}

int vk_fg_active_multiplier(void) {
    int m = __atomic_load_n(&g_fg_mult, __ATOMIC_RELAXED);
    return m > 1 ? m : 1;
}

int vk_fg_history_ready(void) {
    return __atomic_load_n(&g_fg_hist_ready, __ATOMIC_ACQUIRE) && vk_fg_can_interp(0, 0);
}

static VkPresentModeKHR pick_present_mode(VkPhysicalDevice pd) {
    const char *e = cfg_value("NS2_VK_PRESENT");
    VkPresentModeKHR want = !strcmp(e, "mailbox") ? VK_PRESENT_MODE_MAILBOX_KHR
                          : !strcmp(e, "immediate") ? VK_PRESENT_MODE_IMMEDIATE_KHR : VK_PRESENT_MODE_FIFO_KHR;
    int fg_mult = vk_fg_active_multiplier();
    uint32_t dg = vk_dlssg_frames();
    int native_fsr_fg = !dg && !stereo_active() && vk_fsr_fg_wanted() && vk_fsr_fg_available();
    int native_xefg = !dg && !native_fsr_fg && !stereo_active() && vk_xefg_wanted();
    if (dg > 0 && want == VK_PRESENT_MODE_MAILBOX_KHR) {
        // Streamline DLSS-G on Vulkan: MAILBOX (Fast Sync) paces generated frames unevenly and tears
        // once output hits or exceeds the monitor refresh ceiling; use tear-free FIFO (V-Sync / VRR)
        // unless the player explicitly selects Immediate.
        want = VK_PRESENT_MODE_FIFO_KHR;
    } else if (fg_mult > 1 && !dg && !native_fsr_fg && !native_xefg && want == VK_PRESENT_MODE_FIFO_KHR) {
        double hz = gfx_window_refresh_hz();
        if (hz <= 1.0 || hz < 60.0 * fg_mult - 5.0) want = VK_PRESENT_MODE_MAILBOX_KHR;
    }
    uint32_t n = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(pd, g_surface, &n, NULL);
    VkPresentModeKHR m[16];
    if (n > 16) n = 16;
    vkGetPhysicalDeviceSurfacePresentModesKHR(pd, g_surface, &n, m);
    VkPresentModeKHR got = VK_PRESENT_MODE_FIFO_KHR;
    for (uint32_t i = 0; i < n; i++) if (m[i] == want) got = want;
    const char *name = got == VK_PRESENT_MODE_MAILBOX_KHR ? "mailbox" : got == VK_PRESENT_MODE_IMMEDIATE_KHR ? "immediate" : "fifo";
    __atomic_store_n(&g_present_got, name, __ATOMIC_RELEASE);
    static int logged = -1;   // the mode last logged: a change from the menu shows in the log
    if ((int)got != logged) {
        logged = (int)got;
        rt_log("gfx: present mode %s (NS2_VK_PRESENT=%s)", name, e);
    }
    return got;
}

const char *gfx_window_present_mode(void) { return __atomic_load_n(&g_present_got, __ATOMIC_ACQUIRE); }

static void present_idx_locked(uint32_t idx, uint64_t flip_pid) {
    if (!g_sc) return;
    VkCtx *c = vk_ctx();
    uint64_t cur_pid = flip_pid ? flip_pid : vk_reflex_current_present_id();
    if (cur_pid <= g_last_pid) cur_pid = g_last_pid + 1;
    g_last_pid = cur_pid;
    if (g_sc_is_fsr_fg) {
        VkPresentInfoKHR pi = {.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                               .waitSemaphoreCount = 1,
                               .pWaitSemaphores = &g_render_done[idx],
                               .swapchainCount = 1,
                               .pSwapchains = &g_sc,
                               .pImageIndices = &idx};
        vk_antilag_present();
        if (vk_xell_active()) vk_xell_marker((uint32_t)cur_pid, 4);
        // Do NOT hold vk_queue_lock() across AMD FFX present (its gameQueue submit callback acquires vk_queue_lock).
        VkResult r = vk_fsr_fg_queue_present(c->gfx_queue, &pi);
        if (vk_xell_active()) vk_xell_marker((uint32_t)cur_pid, 5);
        vk_device_fault_report(r);
        if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) plat_xchg32(&g_dirty, 1);
        return;
    }
    if (g_sc_dlssg) vk_dlssg_on_present(g_sc_ext.width, g_sc_ext.height, g_sc_n, menu_is_open(), (uint32_t)cur_pid);
    int sl_reflex = vk_dlssg_reflex();
    vk_reflex_marker_id(4, cur_pid);   // PRESENT_START (SL / NV Reflex / XeLL)
    VkPresentIdKHR pid_khr = {
        .sType = VK_STRUCTURE_TYPE_PRESENT_ID_KHR,
        .pNext = NULL,
        .swapchainCount = 1,
        .pPresentIds = &cur_pid
    };
    VkPresentInfoKHR pi = {.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                           .pNext = (c && c->has_nv_reflex && !sl_reflex) ? &pid_khr : NULL,
                           .waitSemaphoreCount = 1,
                           .pWaitSemaphores = &g_render_done[idx], .swapchainCount = 1, .pSwapchains = &g_sc,
                           .pImageIndices = &idx};
    vk_antilag_present();
    vk_queue_lock();
    VkResult r = sc_fns()->present(c->gfx_queue, &pi);
    vk_queue_unlock();
    vk_reflex_marker_id(5, cur_pid);   // PRESENT_END (SL / NV Reflex / XeLL)
    if (g_sc_dlssg) vk_dlssg_post_present();
    vk_device_fault_report(r);
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) plat_xchg32(&g_dirty, 1);
}

static void present_flip_entry_locked(const PendingFlip *pf) {
    if (!pf) return;
    if (pf->xefg_mode) {
        VkCtx *c = vk_ctx();
        uint64_t pid = pf->pid > g_last_pid ? pf->pid : g_last_pid + 1;
        g_last_pid = pid;
        int vsync_fifo = !strcmp(cfg_value("NS2_VK_PRESENT"), "fifo") ? 1 : 0;
        if (!vk_xefg_present(c, pf->xefg_slot, pf->xefg_sig_val, (uint32_t)pid, pf->xefg_dt_ms, pf->xefg_reset,
                             vsync_fifo)) {
            plat_xchg32(&g_dirty, 1);
        }
    } else {
        present_idx_locked(pf->idx, pf->pid);
    }
}

static void flip_all_locked(void) {
    if (!g_pending_flip_n) return;
    PendingFlip list[MAX_IMAGES];
    int n = g_pending_flip_n;
    memcpy(list, g_pending_flips, (size_t)n * sizeof list[0]);
    g_pending_flip_n = 0;
    g_sc_gen++;
    for (int i = 0; i < n; i++) present_flip_entry_locked(&list[i]);
}

static void destroy_active_swapchain_locked(VkCtx *c) {
    if (!c || !c->device) return;
    if (g_xefg_mode) {
        vk_xefg_destroy_swapchain(c);
        g_xefg_mode = 0;
    }
    if (!g_sc && !g_sc_n) return;
    vk_queue_lock();
    vkDeviceWaitIdle(c->device);
    vk_queue_unlock();
    for (uint32_t i = 0; i < g_sc_n; i++) {
        vkDestroySemaphore(c->device, g_render_done[i], NULL);
        if (g_sc_view[i]) vkDestroyImageView(c->device, g_sc_view[i], NULL);
        g_sc_view[i] = VK_NULL_HANDLE;
    }
    g_sc_n = 0;
    if (g_sc) {
        if (g_sc_is_fsr_fg) {
            vk_fsr_fg_destroy_swapchain(c, g_sc);
            g_sc_is_fsr_fg = 0;
        } else {
            vk_queue_lock();
            sc_fns()->destroy(c->device, g_sc, NULL);
            vk_queue_unlock();
            g_sc_dlssg = 0;
        }
        g_sc = VK_NULL_HANDLE;
    }
}

static void free_capture(void) {
    VkCtx *c = vk_ctx();
    if (g_cap_buf && c) vmaDestroyBuffer(c->vma, g_cap_buf, g_cap_alloc);
    g_cap_buf = VK_NULL_HANDLE;
    g_cap_ptr = NULL;
    g_cap_size = 0;
    g_cap_valid = 0;
}

// What the display is told about an HDR10 swapchain's content: Rec. 2020 primaries, D65, the player's peak and paper
// white (SMPTE ST 2086 and CTA-861.3 values).
static void hdr_metadata_locked(void) {
    VkCtx *c = vk_ctx();
    static PFN_vkSetHdrMetadataEXT set;
    if (!g_sc_hdr || !g_sc || g_sc_is_fsr_fg || !c->has_hdr_metadata) return;   // FSR FG's handle is not Vulkan's
    if (!set && !(set = (PFN_vkSetHdrMetadataEXT)vkGetDeviceProcAddr(c->device, "vkSetHdrMetadataEXT"))) return;
    HdrSettings s;
    hdr_settings(&s);
    VkHdrMetadataEXT m = {.sType = VK_STRUCTURE_TYPE_HDR_METADATA_EXT, .displayPrimaryRed = {0.708f, 0.292f},
                          .displayPrimaryGreen = {0.170f, 0.797f}, .displayPrimaryBlue = {0.131f, 0.046f},
                          .whitePoint = {0.3127f, 0.3290f}, .maxLuminance = (float)s.peak, .minLuminance = 0.0001f,
                          .maxContentLightLevel = (float)s.peak, .maxFrameAverageLightLevel = (float)s.paper};
    set(c->device, 1, &g_sc, &m);
}

// Returns 1 with a usable swapchain (Streamline DLSS-G, AMD FSR FG, Intel XeSS-FG DXGI bridge, or normal Vulkan),
// 0 when the window has no area (minimised). Called with g_pl held.
static int create_swapchain(void) {
    // Clear dirty BEFORE querying surface capabilities so any WM_SIZE arriving mid-creation re-triggers rebuild (Notebook §8.4.5).
    plat_xchg32(&g_dirty, 0);
    flip_all_locked();   // the acquired images go out before the swapchain is replaced
    VkCtx *c = vk_ctx();
    int cw = 0, ch = 0;
    wsys_client_size(&cw, &ch);

    int dlssg = vk_dlssg_frames() > 0;
    int want_fsr_fg = !dlssg && !stereo_active() && vk_fsr_fg_wanted() && vk_fsr_fg_available();
    int want_xefg = !dlssg && !want_fsr_fg && !stereo_active() && vk_xefg_wanted();

    uint32_t nf = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(c->phys, g_surface, &nf, NULL);
    VkSurfaceFormatKHR fmts[64];
    if (nf > 64) nf = 64;
    vkGetPhysicalDeviceSurfaceFormatsKHR(c->phys, g_surface, &nf, fmts);
    // HDR10, when the engine presents ST 2084 values: its back buffer goes to the display as it is, 10-bit UNORM.
    int pq = -1;
    for (uint32_t i = 0; i < nf; i++)
        if (fmts[i].colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT &&
            (fmts[i].format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
             (pq < 0 && fmts[i].format == VK_FORMAT_A2R10G10B10_UNORM_PACK32))) pq = (int)i;
    hdr_set_display(pq >= 0);
    int hdr = pq >= 0 && g_src_hdr;
    if (want_xefg && hdr) {   // its DXGI swapchain has 8 bits a channel and no HDR10 colour space (vk_xefg.cpp)
        static int said;
        if (!said++) rt_log("gfx: XeSS Frame Generation shows SDR only: off while HDR is on");
        want_xefg = 0;
    }

    // Mutually exclusive swapchain owner #3: Intel XeSS-FG Vulkan->DX12 bridge (DXGI owns HWND cleanly).
    if (want_xefg) {
        if (cw <= 0 || ch <= 0) return 0;
        if (g_sc) destroy_active_swapchain_locked(c);
        void *hwnd = wsys_native_hwnd();
        const char *ms = cfg_value("NS2_FG_MULT");
        int want_mult = !strcmp(ms, "4x") || !strcmp(ms, "6x") ? 4 : !strcmp(ms, "3x") ? 3 : 2;
        const char *pe = cfg_value("NS2_VK_PRESENT");
        int vsync_fifo = !strcmp(pe, "fifo") ? 1 : 0;
        if (hwnd && vk_xefg_ensure(c, hwnd, (uint32_t)cw, (uint32_t)ch, want_mult, vsync_fifo)) {
            g_xefg_mode = 1;
            g_sc_hdr = 0;
            g_sc_fmt = vk_xefg_format();
            g_sc_ext = (VkExtent2D){(uint32_t)cw, (uint32_t)ch};
            free_capture();
            vk_fg_reset_history();
            g_fg_hist_ready = 0;
            g_sc_gen++;
            __atomic_store_n(&g_present_got, vsync_fifo ? "fifo" : !strcmp(pe, "immediate") ? "immediate" : "mailbox",
                             __ATOMIC_RELEASE);
            g_reflex_mode = -1;
            g_antilag_mode = -1;
            g_fg_logged[0] = 0;
            fg_apply_locked();
            xell_apply_locked();
            return 1;
        }
        // Clean fallback: vk_xefg_ensure already logged and cleaned up DXGI; fall through to Vulkan swapchain.
        g_xefg_mode = 0;
    } else if (g_xefg_mode) {
        vk_xefg_destroy_swapchain(c);
        g_xefg_mode = 0;
    }

    VkSurfaceCapabilitiesKHR caps;
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(c->phys, g_surface, &caps) != VK_SUCCESS) return 0;
    VkExtent2D ext = caps.currentExtent.width != UINT32_MAX ? caps.currentExtent
                                                            : (VkExtent2D){(uint32_t)cw, (uint32_t)ch};
    if (!ext.width || !ext.height) return 0;
    if (!nf) return 0;
    // UNORM: the blit writes the bytes the game wrote (no sRGB encode).
    VkSurfaceFormatKHR sf = fmts[0];
    int found = 0;
    for (uint32_t i = 0; i < nf && !found; i++)
        if (fmts[i].format == VK_FORMAT_B8G8R8A8_UNORM && fmts[i].colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) { sf = fmts[i]; found = 1; }
    for (uint32_t i = 0; i < nf && !found; i++)
        if (fmts[i].format == VK_FORMAT_R8G8B8A8_UNORM && fmts[i].colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) { sf = fmts[i]; found = 1; }
    if (hdr) sf = fmts[pq];
    uint32_t count = caps.minImageCount + 1;
    if (count < 5) count = 5;   // headroom for DWM + decoupled real frames + interpolated FrameGen + spare
    if (caps.maxImageCount && count > caps.maxImageCount) count = caps.maxImageCount;
    if (count > MAX_IMAGES) count = MAX_IMAGES;

    VkPresentModeKHR pmode = pick_present_mode(c->phys);
    VkSwapchainLatencyCreateInfoNV lci = {.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_LATENCY_CREATE_INFO_NV,
                                          .latencyModeEnable = VK_TRUE};
    VkSwapchainCreateInfoKHR ci = {
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR, .surface = g_surface, .minImageCount = count,
        .imageFormat = sf.format, .imageColorSpace = sf.colorSpace, .imageExtent = ext, .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,   // every surface supports it (the menu overlay draws into it)
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE, .preTransform = caps.currentTransform,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, .presentMode = pmode, .clipped = VK_TRUE,
        .oldSwapchain = VK_NULL_HANDLE};
    if (!want_fsr_fg && c->has_nv_reflex) ci.pNext = &lci;
#ifdef _WIN32
    // Keep borderless DWM Independent Flip and forbid implicit Vulkan exclusive-fullscreen takeover,
    // preserving Windows HDR tone mapping on HDR monitors and OLED TVs (skipped while DLSS-G or FSR FG proxies swapchain).
    VkSurfaceFullScreenExclusiveInfoEXT fse = {
        .sType = VK_STRUCTURE_TYPE_SURFACE_FULL_SCREEN_EXCLUSIVE_INFO_EXT,
        .fullScreenExclusive = VK_FULL_SCREEN_EXCLUSIVE_DISALLOWED_EXT,
    };
    if (!dlssg && !want_fsr_fg && c->has_full_screen_exclusive) {
        fse.pNext = (void *)ci.pNext;
        ci.pNext = &fse;
        static int logged_fse = 0;
        if (!logged_fse++) rt_log("gfx: borderless flip locked (VK_FULL_SCREEN_EXCLUSIVE_DISALLOWED_EXT, preserves Windows HDR)");
    }
#endif

    // Mutually exclusive swapchain owner #2: AMD Native Vulkan FSR Frame Generation.
    if (g_sc_is_fsr_fg || want_fsr_fg) {
        destroy_active_swapchain_locked(c);
        vk_dlssg_before_swapchain();
        if (want_fsr_fg && vk_fsr_fg_create_swapchain(c, &ci, &g_sc, &g_sc_n, g_sc_img, MAX_IMAGES)) {
            g_sc_is_fsr_fg = 1;
            g_sc_dlssg = 0;
        } else {
            ci.pNext = c->has_nv_reflex ? &lci : NULL;
#ifdef _WIN32
            if (!dlssg && c->has_full_screen_exclusive) {
                fse.pNext = (void *)ci.pNext;
                ci.pNext = &fse;
            }
#endif
            vk_queue_lock();
            VkResult r = sc_fns()->create(c->device, &ci, NULL, &g_sc);
            vk_queue_unlock();
            if (r != VK_SUCCESS) {
                rt_log("gfx: vkCreateSwapchainKHR failed (%d)", (int)r);
                return 0;
            }
            g_sc_n = 0;
            sc_fns()->images(c->device, g_sc, &g_sc_n, NULL);
            if (g_sc_n > MAX_IMAGES) g_sc_n = MAX_IMAGES;
            sc_fns()->images(c->device, g_sc, &g_sc_n, g_sc_img);
            g_sc_is_fsr_fg = 0;
            g_sc_dlssg = dlssg;
        }
        g_sc_fmt = sf.format;
        g_sc_ext = ext;
        VkSemaphoreCreateInfo semi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        for (uint32_t i = 0; i < g_sc_n; i++) {
            vkCreateSemaphore(c->device, &semi, NULL, &g_render_done[i]);
            VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = g_sc_img[i],
                                        .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = sf.format,
                                        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (vkCreateImageView(c->device, &vi, NULL, &g_sc_view[i]) != VK_SUCCESS) g_sc_view[i] = VK_NULL_HANDLE;
        }
        free_capture();
        vk_fg_reset_history();
        g_fg_hist_ready = 0;
        g_sc_gen++;
    } else {
        vk_queue_lock();
        vkDeviceWaitIdle(c->device);
        if (g_sc && dlssg != g_sc_dlssg) {
            for (uint32_t i = 0; i < g_sc_n; i++) {
                vkDestroySemaphore(c->device, g_render_done[i], NULL);
                if (g_sc_view[i]) vkDestroyImageView(c->device, g_sc_view[i], NULL);
                g_sc_view[i] = VK_NULL_HANDLE;
            }
            g_sc_n = 0;
            sc_fns()->destroy(c->device, g_sc, NULL);
            g_sc = VK_NULL_HANDLE;
        }
        vk_dlssg_before_swapchain();
        g_sc_dlssg = dlssg;
        VkSwapchainKHR old = g_sc;
        ci.oldSwapchain = old;
        VkResult r = sc_fns()->create(c->device, &ci, NULL, &g_sc);
        if (r != VK_SUCCESS) {
            rt_log("gfx: vkCreateSwapchainKHR failed (%d)", (int)r);
            g_sc = old;
            vk_queue_unlock();
            return 0;
        }
        for (uint32_t i = 0; i < g_sc_n; i++) {
            vkDestroySemaphore(c->device, g_render_done[i], NULL);
            if (g_sc_view[i]) vkDestroyImageView(c->device, g_sc_view[i], NULL);
            g_sc_view[i] = VK_NULL_HANDLE;
        }
        if (old) sc_fns()->destroy(c->device, old, NULL);
        g_sc_fmt = sf.format;
        g_sc_ext = ext;
        // Count query first, then image fetch: Streamline DLSS-G's proxy allocates its internal images on the NULL call.
        g_sc_n = 0;
        sc_fns()->images(c->device, g_sc, &g_sc_n, NULL);
        if (g_sc_n > MAX_IMAGES) g_sc_n = MAX_IMAGES;
        sc_fns()->images(c->device, g_sc, &g_sc_n, g_sc_img);
        VkSemaphoreCreateInfo semi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        for (uint32_t i = 0; i < g_sc_n; i++) {
            vkCreateSemaphore(c->device, &semi, NULL, &g_render_done[i]);
            VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = g_sc_img[i],
                                        .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = sf.format,
                                        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (vkCreateImageView(c->device, &vi, NULL, &g_sc_view[i]) != VK_SUCCESS) g_sc_view[i] = VK_NULL_HANDLE;
        }
        free_capture();
        vk_fg_reset_history();
        g_fg_hist_ready = 0;
        g_sc_gen++;
        vk_queue_unlock();
    }
    if (hdr != g_sc_hdr)
        rt_log("gfx: swapchain %s, format %d, colour space %d", hdr ? "HDR10 (ST 2084, Rec. 2020)" : "SDR", (int)sf.format,
               (int)sf.colorSpace);
    g_sc_hdr = hdr;
    hdr_metadata_locked();
    g_reflex_mode = -1;
    g_antilag_mode = -1;
    g_fg_logged[0] = 0;
    reflex_apply_locked();
    antilag_apply_locked();
    fg_apply_locked();
    xell_apply_locked();
    return 1;
}

static void sync_barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 s0,
                         VkAccessFlags2 a0, VkPipelineStageFlags2 s1, VkAccessFlags2 a1) {
    VkImageMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = s0, .srcAccessMask = a0,
                               .dstStageMask = s1, .dstAccessMask = a1, .oldLayout = from, .newLayout = to,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .image = img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &d);
}

static int ensure_capture_buffer(void) {
    VkCtx *c = vk_ctx();
    VkDeviceSize need = (VkDeviceSize)g_sc_ext.width * g_sc_ext.height * 4;
    if (g_cap_buf && g_cap_size == need) return 1;
    free_capture();
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = need, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                  .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
    VmaAllocationInfo info;
    if (vmaCreateBuffer(c->vma, &bi, &ai, &g_cap_buf, &g_cap_alloc, &info) != VK_SUCCESS) { g_cap_buf = VK_NULL_HANDLE; return 0; }
    g_cap_ptr = info.pMappedData;
    g_cap_size = need;
    return g_cap_ptr != NULL;
}

void vk_thumbs_enable(int n) {
    plat_rmutex_lock(&g_pl);
    if (!g_th_n && n > 0 && (g_th_tag = calloc((size_t)n, sizeof *g_th_tag))) g_th_n = n;
    plat_rmutex_unlock(&g_pl);
}

void vk_thumbs_frame(uint64_t frame) {
    plat_rmutex_lock(&g_pl);
    g_th_frame = frame;
    plat_rmutex_unlock(&g_pl);
}

static void free_thumbs(void) {
    VkCtx *c = vk_ctx();
    if (g_th_img && c) vmaDestroyImage(c->vma, g_th_img, g_th_img_alloc);
    if (g_th_buf && c) vmaDestroyBuffer(c->vma, g_th_buf, g_th_alloc);
    g_th_img = VK_NULL_HANDLE, g_th_buf = VK_NULL_HANDLE, g_th_ptr = NULL;
    if (g_th_tag) memset(g_th_tag, 0, sizeof *g_th_tag * (size_t)g_th_n);
    memset(g_th_pending, 0, sizeof g_th_pending);
}

// The ring and the blit target in the swapchain's format; allocated on the first present, the image again when the
// swapchain format changes. A failure turns the thumbnails off for the session.
static int ensure_thumbs(void) {
    if (!g_th_n || g_th_failed || !g_th_frame) return 0;
    VkCtx *c = vk_ctx();
    if (!g_th_buf) {
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = TH_BYTES * (VkDeviceSize)g_th_n,
                                 .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                      .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
        VmaAllocationInfo info;
        if (vmaCreateBuffer(c->vma, &bi, &ai, &g_th_buf, &g_th_alloc, &info) != VK_SUCCESS || !info.pMappedData) {
            if (g_th_buf) vmaDestroyBuffer(c->vma, g_th_buf, g_th_alloc);
            g_th_buf = VK_NULL_HANDLE;
            g_th_failed = 1;
            rt_log("gfx: flight thumbnails off: no host-visible ring of %llu MB", (unsigned long long)(bi.size >> 20));
            return 0;
        }
        g_th_ptr = info.pMappedData;
    }
    if (g_th_img && g_th_fmt != g_sc_fmt) {
        vmaDestroyImage(c->vma, g_th_img, g_th_img_alloc);   // the previous present's fence was waited for: idle
        g_th_img = VK_NULL_HANDLE;
    }
    if (!g_th_img) {
        VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = g_sc_fmt,
                                .extent = {FLIGHT_THUMB_W, FLIGHT_THUMB_H, 1}, .mipLevels = 1, .arrayLayers = 1,
                                .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                                .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
        if (vmaCreateImage(c->vma, &ci, &ai, &g_th_img, &g_th_img_alloc, NULL) != VK_SUCCESS) {
            g_th_img = VK_NULL_HANDLE;
            g_th_failed = 1;
            rt_log("gfx: flight thumbnails off: no %ux%u image", FLIGHT_THUMB_W, FLIGHT_THUMB_H);
            return 0;
        }
        g_th_fmt = g_sc_fmt;
    }
    return 1;
}

// dst (TRANSFER_SRC, the swapchain image just written) -> thumbnail image -> ring slot of g_th_frame.
static void record_thumb(VkCommandBuffer cb, VkImage dst, unsigned fence_slot) {
    uint64_t f = g_th_frame;
    unsigned ring = (unsigned)(f % (uint64_t)g_th_n);
    g_th_tag[ring] = 0;   // under g_pl: vk_thumbs_read no longer hands this slot out
    sync_barrier(cb, g_th_img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                 0, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageBlit region = {
        .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffsets = {{0, 0, 0}, {(int)g_sc_ext.width, (int)g_sc_ext.height, 1}},
        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstOffsets = {{0, 0, 0}, {FLIGHT_THUMB_W, FLIGHT_THUMB_H, 1}}};
    vkCmdBlitImage(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_th_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region,
                   VK_FILTER_LINEAR);
    sync_barrier(cb, g_th_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                 VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferImageCopy bc = {.bufferOffset = TH_BYTES * ring, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                            .imageExtent = {FLIGHT_THUMB_W, FLIGHT_THUMB_H, 1}};
    vkCmdCopyImageToBuffer(cb, g_th_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_th_buf, 1, &bc);
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                           .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                           .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &d);
    g_th_pending[fence_slot] = f;
    g_th_frame = 0;
}

int vk_thumbs_read(uint64_t frame, uint8_t *rgba) {
    int ok = 0;
    plat_rmutex_lock(&g_pl);
    if (g_th_n && g_th_ptr && frame) {
        unsigned ring = (unsigned)(frame % (uint64_t)g_th_n);
        if (g_th_tag[ring] == frame) {
            VkCtx *c = vk_ctx();
            vmaInvalidateAllocation(c->vma, g_th_alloc, TH_BYTES * ring, TH_BYTES);
            memcpy(rgba, g_th_ptr + TH_BYTES * ring, TH_BYTES);
            if (hdr_is_pq_format(g_th_fmt)) {
                HdrSettings s;
                hdr_settings(&s);
                hdr_to_srgb8((const uint32_t *)(g_th_ptr + TH_BYTES * ring), g_th_fmt, rgba, TH_BYTES / 4, (float)s.paper);
            }
            ok = g_th_fmt == VK_FORMAT_B8G8R8A8_UNORM || g_th_fmt == VK_FORMAT_B8G8R8A8_SRGB ? 2 : 1;
        }
    }
    plat_rmutex_unlock(&g_pl);
    if (ok == 2)
        for (size_t i = 0; i < TH_BYTES; i += 4) {
            uint8_t t = rgba[i];
            rgba[i] = rgba[i + 2], rgba[i + 2] = t;
        }
    return ok != 0;
}

void vk_present_capture(int on) {
    plat_rmutex_lock(&g_pl);
    g_capture = on;
    if (!on) g_cap_valid = 0;
    plat_rmutex_unlock(&g_pl);
}

int vk_present_captured(const uint8_t **px, int *w, int *h, VkFormat *fmt) {
    plat_rmutex_lock(&g_pl);
    int ok = g_cap_valid;
    if (ok) { *px = g_cap_ptr; *w = g_cap_w; *h = g_cap_h; *fmt = g_sc_fmt; }
    plat_rmutex_unlock(&g_pl);
    return ok;
}

// The captured swapchain image as a PNG (the menu's test hook), RGBA with opaque alpha.
static void save_capture(const char *path) {
    size_t n = (size_t)g_cap_w * (size_t)g_cap_h * 4;
    uint8_t *px = malloc(n);
    if (!px) return;
    int bgra = g_sc_fmt == VK_FORMAT_B8G8R8A8_UNORM || g_sc_fmt == VK_FORMAT_B8G8R8A8_SRGB;
    if (g_sc_hdr) {
        HdrSettings s;
        hdr_settings(&s);
        float peak = hdr_to_srgb8((const uint32_t *)g_cap_ptr, g_sc_fmt, px, n / 4, (float)s.paper);
        rt_log("hdr: captured swapchain image peaks at %.0f cd/m2 (PNG: SDR, white at %d)", peak, s.paper);
    }
    for (size_t i = 0; i < n && !g_sc_hdr; i += 4) {
        px[i] = g_cap_ptr[i + (bgra ? 2 : 0)];
        px[i + 1] = g_cap_ptr[i + 1];
        px[i + 2] = g_cap_ptr[i + (bgra ? 0 : 2)];
        px[i + 3] = 255;
    }
    rt_write_png(path, px, (uint32_t)g_cap_w, (uint32_t)g_cap_h);
    free(px);
    rt_log("gfx: menu test shot %s (%dx%d)", path, g_cap_w, g_cap_h);
}

// The rectangle {x, y, w, h} of a dw x dh swapchain image the cw x ch picture goes into: the whole image with
// NS2_ASPECT=stretch, else (fit, the default) the largest one of the picture's own aspect ratio, centred.
void gfx_fit_rect(int cw, int ch, int dw, int dh, int out[4]) {
    out[0] = out[1] = 0, out[2] = dw, out[3] = dh;
    if (cw <= 0 || ch <= 0 || !strcmp(cfg_value("NS2_ASPECT"), "stretch")) return;
    if ((int64_t)dw * ch > (int64_t)dh * cw) out[2] = (int)(((int64_t)dh * cw + ch / 2) / ch);   // window wider: pillarbox
    else out[3] = (int)(((int64_t)dw * ch + cw / 2) / cw);                                        // taller: letterbox
    // A side of the window's parity keeps the two bars equal; a picture one pixel short of the window fills it
    out[2] += (dw - out[2]) & 1, out[3] += (dh - out[3]) & 1;
    out[0] = (dw - out[2]) / 2, out[1] = (dh - out[3]) / 2;
}

static void present_image(VkImage src, VkImageLayout layout, VkFormat fmt, int w, int h, const int crop[4], int defer,
                          uint64_t explicit_pid, uint64_t explicit_frame, VkPresentTicket *out) {
    if (out) memset(out, 0, sizeof *out);
    int general = layout == VK_IMAGE_LAYOUT_GENERAL;
    gfx_window_start();
    VkCtx *c = vk_ctx();
    plat_rmutex_lock(&g_pl);
    if (!defer || !out) flip_all_locked();
    else if (g_pending_flip_n >= (g_xefg_mode ? 2 : (int)(g_sc_n > 2 ? g_sc_n - 2 : 1))) flip_all_locked();
    g_src_hdr = hdr_is_pq_format(fmt);
    hdr_set_frame(g_src_hdr);
    if ((g_sc || g_xefg_mode) && (g_src_hdr && hdr_display() > 0) != g_sc_hdr) plat_xchg32(&g_dirty, 1);
    if (!wsys_minimized() && (g_sc || g_xefg_mode) && !plat_cas32(&g_dirty, 0, 0)) {
        int cur_w = 0, cur_h = 0;
        wsys_client_size(&cur_w, &cur_h);
        static int last_fix_w, last_fix_h, fix_tries;
        if (cur_w > 0 && cur_h > 0 && ((uint32_t)cur_w != g_sc_ext.width || (uint32_t)cur_h != g_sc_ext.height)) {
            if (cur_w != last_fix_w || cur_h != last_fix_h) { last_fix_w = cur_w; last_fix_h = cur_h; fix_tries = 0; }
            if (fix_tries < 3) {
                fix_tries++;
                plat_xchg32(&g_dirty, 1);
            }
        }
    }
    if ((!g_sc && !g_xefg_mode) || plat_cas32(&g_dirty, 0, 0)) {
        if (!wsys_minimized() && !create_swapchain() && !g_sc && !g_xefg_mode) goto out;
    }
    if (wsys_minimized() || (!g_sc && !g_xefg_mode)) goto out;

    unsigned slot = g_frame % FRAMES;
    if (vkWaitForFences(c->device, 1, &g_fence[slot], VK_TRUE, 5000000000ull) != VK_SUCCESS) {
        rt_log("gfx: present fence wait timed out");
        goto out;
    }
    present_ts_consume(c, slot);
    uint32_t idx = 0;
    uint32_t xf_slot = 0;
    VkImage dst = VK_NULL_HANDLE;
    VkImageView dst_view = VK_NULL_HANDLE;
    VkSemaphore xf_wait_sem = VK_NULL_HANDLE, xf_sig_sem = VK_NULL_HANDLE;
    uint64_t xf_wait_val = 0, xf_sig_val = 0;
    int xf_was_rel = 0, xf_reset = 0;
    if (g_xefg_mode) {
        if (!vk_xefg_begin_frame(c, &xf_slot, &dst, &dst_view, &xf_wait_sem, &xf_wait_val, &xf_sig_sem, &xf_sig_val,
                                 &xf_was_rel)) {
            plat_xchg32(&g_dirty, 1);
            goto out;
        }
    } else {
        VkResult r = g_sc_is_fsr_fg
                         ? vk_fsr_fg_acquire_next_image(c->device, g_sc, 1000000000ull, g_acquire[slot], VK_NULL_HANDLE, &idx)
                         : sc_fns()->acquire(c->device, g_sc, 1000000000ull, g_acquire[slot], VK_NULL_HANDLE, &idx);
        if (r == VK_ERROR_OUT_OF_DATE_KHR) {
            plat_xchg32(&g_dirty, 1);
            if (!create_swapchain() || g_xefg_mode) goto out;
            r = g_sc_is_fsr_fg
                    ? vk_fsr_fg_acquire_next_image(c->device, g_sc, 1000000000ull, g_acquire[slot], VK_NULL_HANDLE, &idx)
                    : sc_fns()->acquire(c->device, g_sc, 1000000000ull, g_acquire[slot], VK_NULL_HANDLE, &idx);
        }
        vk_device_fault_report(r);
        if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) goto out;     // lost, not ready: skip the frame
        if (r == VK_SUBOPTIMAL_KHR) plat_xchg32(&g_dirty, 1);
        dst = g_sc_img[idx];
        dst_view = g_sc_view[idx];
    }
    vkResetFences(c->device, 1, &g_fence[slot]);
    if (g_th_pending[slot]) {   // that fence has signalled: the thumbnail its submission wrote is complete
        g_th_tag[g_th_pending[slot] % (uint64_t)g_th_n] = g_th_pending[slot];
        g_th_pending[slot] = 0;
    }

    int cx = 0, cy = 0, cw = w, ch = h;
    if (crop && crop[2] > 0 && crop[3] > 0) { cx = crop[0]; cy = crop[1]; cw = crop[2]; ch = crop[3]; }
    if (cx < 0) cx = 0;
    if (cy < 0) cy = 0;
    if (cx + cw > w) cw = w - cx;
    if (cy + ch > h) ch = h - cy;
    res_record_game_surface((uint32_t)w, (uint32_t)h, cx, cy, cw, ch);
    window_settings_live();
    // The menu overlay: laid out before recording (its first frame starts the ImGui back end and uploads the font)
    const char *menu_shot = NULL;
    MenuTarget mt = {c->instance, c->phys, c->device, c->gfx_family, c->gfx_queue, g_sc_fmt, g_sc_ext.width,
                     g_sc_ext.height, cw, ch, g_scaler, g_sc_hdr};
    int overlay = dst_view &&
                  menu_overlay_frame(__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), &mt, &menu_shot);
    int cap = (g_capture || menu_shot) && ensure_capture_buffer();
    // A LeiaSR display: made ready as soon as it is chosen, which is what the engine waits for to draw two eyes
    int leia = 0;
    if (stereo_leia_chosen()) {
        leia = leia_begin(c, wsys_native_hwnd(), g_sc_ext.width, g_sc_ext.height, g_sc_hdr) && stereo_active() &&
               !g_xefg_mode && !g_sc_is_fsr_fg;
    } else {
        leia_end();
    }
    int thumb = g_th_n && ensure_thumbs();

    VkCommandBuffer cb = g_cb[slot];
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(cb, &bi);
    if (perf_gpu_timing() && !g_ts_state) g_ts_state = (g_ts_pool = vk_ts_pool(FRAMES, &g_ts_period)) ? 1 : -1;
    int timed = perf_gpu_timing() && g_ts_state > 0;
    if (timed) {
        vkCmdResetQueryPool(cb, g_ts_pool, 2 * slot, 2);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_ts_pool, 2 * slot);
    }
    uint64_t crumb = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    vk_crumb(cb, VK_CRUMB_PRESENT, crumb);
    if (g_xefg_mode && xf_was_rel) {
        VkImageMemoryBarrier2 qb = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                    .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, .srcAccessMask = 0,
                                    .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                    .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                                    .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL,
                                    .dstQueueFamilyIndex = c->gfx_family,
                                    .image = dst, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VkDependencyInfo qd = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
                               .pImageMemoryBarriers = &qb};
        vkCmdPipelineBarrier2(cb, &qd);
    } else {
        sync_barrier(cb, dst, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    }
    const int rect[4] = {cx, cy, cw, ch};
    int to[4];   // where the picture goes in the swapchain image: {x, y, w, h}
    gfx_fit_rect(cw, ch, (int)g_sc_ext.width, (int)g_sc_ext.height, to);
    if (to[2] != (int)g_sc_ext.width || to[3] != (int)g_sc_ext.height) {   // black bars beside or above and below it
        VkClearColorValue black = {.float32 = {0, 0, 0, 1}};
        VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &all);
        sync_barrier(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                     VK_ACCESS_2_TRANSFER_WRITE_BIT);
    }
    // Colour adjustment (NS2_COLOR_*, vk_color.c): an adjusted copy of the crop takes the game image's place below
    VkImage graded = general ? vk_color_record(cb, slot, src, fmt, rect, g_src_hdr) : VK_NULL_HANDLE;
    const int grect[4] = {0, 0, cw, ch};
    VkImage psrc = graded ? graded : src;
    VkFormat pfmt = graded ? VK_FORMAT_R16G16B16A16_SFLOAT : fmt;
    const int *prect = graded ? grect : rect;
    // Multi-vendor present upscalers:
    // 1) Universal temporal bridge (DLSS 4/4.5, FSR 4.1.2 / 3.1.6, XeSS 2) + Streamline DLSS-G tagging
    // 2) Spatial upscalers (FSR 1.0, NIS, MAKO, Bilinear, Off)
    const char *cfg_upscaler = cfg_value("NS2_UPSCALER");
    uint32_t pres_fid = (uint32_t)(explicit_pid ? explicit_pid : __atomic_load_n(&g_reflex_present_id, __ATOMIC_RELAXED));
    // In 3D every eye's half of the window gets its own bars. Where they would lie between the two pictures, those are
    // placed one at a time, by plain filtering.
    const int eyes_ou = stereo_over_under(), eyes_apart = stereo_active() && to[eyes_ou ? 1 : 0] > 0;
    int upscaler_done = !eyes_apart && vk_temporal_present(cb, psrc,
                                            general ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                            pfmt, prect, dst, to, g_sc_ext.width, g_sc_ext.height, pres_fid,
                                            menu_is_open());
    if (eyes_apart) {
    } else if (!upscaler_done && general &&
        (!strcmp(cfg_upscaler, "smrs") || !strcmp(cfg_upscaler, "fsr") || !strcmp(cfg_upscaler, "dlss") ||
         !strcmp(cfg_upscaler, "fsr4") || !strcmp(cfg_upscaler, "fsr3") || !strcmp(cfg_upscaler, "xess"))) {
        upscaler_done = vk_fsr_record(cb, slot, psrc, pfmt, graded ? cw : w, graded ? ch : h, prect, dst, to);
    } else if (!upscaler_done && general && !strcmp(cfg_upscaler, "nis")) {
        upscaler_done = vk_upscale_record(VK_UPSCALE_NIS, cb, slot, psrc, pfmt, prect, dst, to);
    } else if (!upscaler_done && general && !strcmp(cfg_upscaler, "mako")) {
        upscaler_done = vk_upscale_record(VK_UPSCALE_MAKO, cb, slot, psrc, pfmt, prect, dst, to);
    }
    g_scaler = upscaler_done ? 2 : cw != to[2] || ch != to[3];
    if (!upscaler_done) {
        if (general)   // a GENERAL source (vk_texture.c images): earlier submissions' writes become visible to the blit here
            sync_barrier(cb, psrc, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        VkImageBlit region[2];
        for (int e = 0; e <= eyes_apart; e++) {
            int s[4] = {prect[0], prect[1], cw, ch}, d[4] = {to[0], to[1], to[2], to[3]};
            if (eyes_apart) {
                const int a = eyes_ou ? 1 : 0, window = (int)(eyes_ou ? g_sc_ext.height : g_sc_ext.width);
                s[a + 2] /= 2, s[a] += e * s[a + 2];
                d[a] = d[a] / 2 + e * (window / 2), d[a + 2] /= 2;
            }
            region[e] = (VkImageBlit){
                .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .srcOffsets = {{s[0], s[1], 0}, {s[0] + s[2], s[1] + s[3], 1}},
                .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .dstOffsets = {{d[0], d[1], 0}, {d[0] + d[2], d[1] + d[3], 1}}};
        }
        VkFilter filt = (!strcmp(cfg_upscaler, "off") && cw == to[2] && ch == to[3]) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
        vkCmdBlitImage(cb, psrc, general ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1 + eyes_apart, region, filt);
        if (general)   // later submissions that write the source wait for the blit's read
            sync_barrier(cb, psrc, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0);
    }
    // Pure-Vulkan Reflex 2-style Frame Warp (Experimental, strictly opt-in): runs before ImGui so menus stay pixel-locked.
    if (!menu_is_open() && !stereo_active())
        vk_framewarp_apply(cb, dst, g_sc_fmt, g_sc_ext.width, g_sc_ext.height, crumb, slot);
    // last: the image's layout, and the stage and access of its last write, as each step leaves it
    VkImageLayout last = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    VkPipelineStageFlags2 last_stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    VkAccessFlags2 last_write = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    // Capture clean game picture (before ImGui overlay) into Intel XeSS-FG, AMD Native FSR FG, or GPU optical-flow FG.
    int fg_ready = 0, fg_prev = -1, fg_cur = -1;
    if (g_xefg_mode) {
        vk_xefg_record_mv(cb, c, dst, last, last_stage, last_write, xf_slot, g_sc_ext.width, g_sc_ext.height, &xf_reset);
        __atomic_store_n(&g_fg_hist_ready, 0, __ATOMIC_RELAXED);
        last = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        last_stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        last_write = 0;
    } else if (g_sc_is_fsr_fg) {
        vk_fsr_fg_record_prepare(c, cb, dst, last, g_sc_fmt, g_sc_ext.width, g_sc_ext.height, to, explicit_frame,
                                 overlay, menu_is_open(), 0.0f, 0);
        __atomic_store_n(&g_fg_hist_ready, 0, __ATOMIC_RELAXED);
    } else if (!g_sc_dlssg && vk_fg_active_multiplier() > 1) {
        sync_barrier(cb, dst, last, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, last_stage, last_write,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        fg_ready = vk_fg_capture_record(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_sc_fmt,
                                        g_sc_ext.width, g_sc_ext.height, &fg_prev, &fg_cur);
        __atomic_store_n(&g_fg_hist_ready, fg_ready, __ATOMIC_RELAXED);
        last = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        last_stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        last_write = 0;
    } else {
        __atomic_store_n(&g_fg_hist_ready, 0, __ATOMIC_RELAXED);
    }
    g_last_overlay = overlay;
    if (overlay) {
        sync_barrier(cb, dst, last, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, last_stage, last_write,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        VkRenderingAttachmentInfo ca = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = dst_view,
                                        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                        .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
        VkRenderingInfo ri = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, g_sc_ext}, .layerCount = 1,
                              .colorAttachmentCount = 1, .pColorAttachments = &ca};
        vkCmdBeginRendering(cb, &ri);
        menu_overlay_draw(cb);
        vkCmdEndRendering(cb);
        last = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        last_stage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        last_write = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    }
    VkSemaphore leia_sem = VK_NULL_HANDLE;
    uint64_t leia_val = 0;
    if (leia) {   // ends this command buffer, has the picture woven and goes on in a second one
        sync_barrier(cb, dst, last, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, last_stage, last_write,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        VkSemaphoreSubmitInfo lw = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = g_acquire[slot],
                                    .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
        VkSemaphoreSubmitInfo ls = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                                    .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
        leia_record_in(cb, dst, &ls.semaphore, &ls.value);
        vkEndCommandBuffer(cb);
        VkCommandBufferSubmitInfo lc = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb};
        VkSubmitInfo2 lsi = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .waitSemaphoreInfoCount = 1, .pWaitSemaphoreInfos = &lw,
                             .commandBufferInfoCount = 1, .pCommandBufferInfos = &lc, .signalSemaphoreInfoCount = 1,
                             .pSignalSemaphoreInfos = &ls};
        vk_queue_lock();
        VkResult lr = vkQueueSubmit2(c->gfx_queue, 1, &lsi, VK_NULL_HANDLE);
        vk_queue_unlock();
        vk_device_fault_report(lr);
        leia_weave(&leia_sem, &leia_val);
        cb = g_cb_woven[slot];
        vkResetCommandBuffer(cb, 0);
        vkBeginCommandBuffer(cb, &bi);
        sync_barrier(cb, dst, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        leia_record_out(cb, dst);
        last = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        last_stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        last_write = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    }
    if (cap) {
        sync_barrier(cb, dst, last, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, last_stage, last_write,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferImageCopy bc = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                .imageExtent = {g_sc_ext.width, g_sc_ext.height, 1}};
        vkCmdCopyImageToBuffer(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_cap_buf, 1, &bc);
        last = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        last_stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        last_write = 0;
    }
    if (thumb) {
        if (last != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
            sync_barrier(cb, dst, last, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, last_stage, last_write,
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        last = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        last_stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        last_write = 0;
        record_thumb(cb, dst, slot);
    }
    if (g_sc_dlssg) vk_dlssg_on_blit(cb, g_sc_ext.width, g_sc_ext.height, menu_is_open());
    if (g_xefg_mode) {
        vk_xefg_record_release(cb, c, dst, last, last_stage, last_write, xf_slot);
    } else if (g_sc_is_fsr_fg) {
        // AMD FrameInterpolationSwapChainVK reads the replacement backbuffer in OF PrepareLuma and its
        // present-composition pass with FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ (SHADER_READ_ONLY_OPTIMAL).
        sync_barrier(cb, dst, last, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, last_stage, last_write,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    } else {
        sync_barrier(cb, dst, last, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, last_stage, last_write, VK_PIPELINE_STAGE_2_NONE, 0);
    }
    vk_crumb(cb, VK_CRUMB_PRESENT_END, crumb);
    if (timed) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_ts_pool, 2 * slot + 1);
    vkEndCommandBuffer(cb);

    VkSemaphoreSubmitInfo waits[2] = {0};
    uint32_t nw = 0;
    VkSemaphoreSubmitInfo sig = {0};
    if (g_xefg_mode) {
        if (xf_wait_val > 0 && xf_wait_sem) {
            waits[nw++] = (VkSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                                                  .semaphore = xf_wait_sem, .value = xf_wait_val,
                                                  .stageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                                                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT};
        }
        sig = (VkSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                                      .semaphore = xf_sig_sem, .value = xf_sig_val,
                                      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
    } else {
        waits[nw++] = (VkSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = g_acquire[slot],
                                              .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
        if (leia) waits[0].semaphore = leia_sem, waits[0].value = leia_val;   // the first half waited for the image
        if (g_sc_dlssg) {
            VkSemaphore isem = VK_NULL_HANDLE;
            uint64_t ival = 0;
            vk_dlssg_take_inputs_wait(&isem, &ival);
            if (isem)
                waits[nw++] = (VkSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = isem,
                                                      .value = ival, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
        }
        sig = (VkSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = g_render_done[idx],
                                      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
    }
    VkCommandBufferSubmitInfo cbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb};
    VkSubmitInfo2 si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                        .waitSemaphoreInfoCount = nw, .pWaitSemaphoreInfos = nw ? waits : NULL,
                        .commandBufferInfoCount = 1, .pCommandBufferInfos = &cbi, .signalSemaphoreInfoCount = 1,
                        .pSignalSemaphoreInfos = &sig};
    vk_queue_lock();
    VkResult sr = vkQueueSubmit2(c->gfx_queue, 1, &si, g_fence[slot]);
    vk_queue_unlock();
    if (sr == VK_SUCCESS) {
        g_ts_on[slot] = (uint8_t)timed;
        g_ts_is_fg[slot] = 0;
        uint64_t use_pid = explicit_pid ? explicit_pid : vk_reflex_current_present_id();
        float dt_ms = 16.67f;
        if (g_xefg_mode) {
            uint64_t now_ns = plat_now_ns();
            if (g_xefg_last_ns && now_ns > g_xefg_last_ns)
                dt_ms = (float)((now_ns - g_xefg_last_ns) / 1e6);
            g_xefg_last_ns = now_ns;
        }
        PendingFlip pf = {.idx = idx, .pid = use_pid, .xefg_mode = g_xefg_mode,
                          .xefg_slot = xf_slot, .xefg_sig_val = xf_sig_val,
                          .xefg_reset = xf_reset, .xefg_dt_ms = dt_ms};
        if (!defer || g_sc_is_fsr_fg) {
            present_flip_entry_locked(&pf);
        } else {
            g_pending_flips[g_pending_flip_n++] = pf;
            if (out) {
                out->ok = 1;
                out->sc_idx = idx;
                out->sc_gen = g_sc_gen;
                out->pid = use_pid;
                out->fg_ready = fg_ready;
                out->fg_prev = fg_prev;
                out->fg_cur = fg_cur;
                out->xefg_mode = g_xefg_mode;
                out->xefg_slot = xf_slot;
                out->xefg_sig_val = xf_sig_val;
                out->xefg_reset = xf_reset;
                out->xefg_dt_ms = dt_ms;
            }
        }
    } else {
        vk_device_fault_report(sr);
        rt_log("gfx: present submit failed (%d)", (int)sr);
    }
    g_frame++;
    if (cap) {
        vkWaitForFences(c->device, 1, &g_fence[slot], VK_TRUE, 5000000000ull);
        vmaInvalidateAllocation(c->vma, g_cap_alloc, 0, VK_WHOLE_SIZE);
        g_cap_w = (int)g_sc_ext.width;
        g_cap_h = (int)g_sc_ext.height;
        g_cap_valid = 1;
        if (menu_shot) save_capture(menu_shot);
    }
out:
    plat_rmutex_unlock(&g_pl);
}

void vk_present_image(VkImage src, VkImageLayout layout, VkFormat fmt, int w, int h, const int crop[4]) {
    present_image(src, layout, fmt, w, h, crop, 0, 0, 0, NULL);
}

void vk_present_blit(VkImage src, VkImageLayout layout, VkFormat fmt, int w, int h, const int crop[4]) {
    present_image(src, layout, fmt, w, h, crop, 1, 0, 0, NULL);
}

void vk_present_blit_ticket(VkImage src, VkImageLayout layout, VkFormat fmt, int w, int h, const int crop[4],
                            uint64_t pid, uint64_t frame, VkPresentTicket *out) {
    present_image(src, layout, fmt, w, h, crop, 1, pid, frame, out);
}

void vk_present_flip(void) {
    plat_rmutex_lock(&g_pl);
    flip_all_locked();
    plat_rmutex_unlock(&g_pl);
}

void vk_present_flip_ticket(const VkPresentTicket *t) {
    if (!t || !t->ok) return;
    plat_rmutex_lock(&g_pl);
    if ((g_sc || g_xefg_mode) && t->sc_gen == g_sc_gen) {
        int found = -1;
        for (int i = 0; i < g_pending_flip_n; i++) {
            int match = t->xefg_mode
                            ? (g_pending_flips[i].xefg_mode && g_pending_flips[i].xefg_slot == t->xefg_slot &&
                               g_pending_flips[i].xefg_sig_val == t->xefg_sig_val)
                            : (!g_pending_flips[i].xefg_mode && g_pending_flips[i].idx == t->sc_idx);
            if (match) { found = i; break; }
        }
        if (found >= 0) {
            PendingFlip pf = g_pending_flips[found];
            for (int i = found; i + 1 < g_pending_flip_n; i++) g_pending_flips[i] = g_pending_flips[i + 1];
            g_pending_flip_n--;
            present_flip_entry_locked(&pf);
        }
    }
    plat_rmutex_unlock(&g_pl);
}

// Synthesises and immediately presents an optical-flow interpolated frame at alpha in (0, 1) from (prev_slot -> cur_slot)
// while the real frame stays queued in g_pending_flips until vk_present_flip_ticket presents it.
static int present_fg_frame_locked(float alpha, int prev_slot, int cur_slot, int check_gen, uint64_t sc_gen) {
    VkCtx *c = vk_ctx();
    if (!c || g_sc_is_fsr_fg || g_xefg_mode || g_sc_dlssg) return 0;
    int ok = 0;
    if (!g_sc || wsys_minimized() || plat_cas32(&g_dirty, 0, 0) || !g_fg_hist_ready ||
        (check_gen && sc_gen != g_sc_gen) ||
        !vk_fg_can_interp(g_sc_ext.width, g_sc_ext.height) || g_sc_n < 3) return 0;

    unsigned slot = g_frame % FRAMES;
    if (vkWaitForFences(c->device, 1, &g_fence[slot], VK_TRUE, 1000000000ull) != VK_SUCCESS) return 0;
    present_ts_consume(c, slot);

    uint32_t idx = 0;
    VkResult r = sc_fns()->acquire(c->device, g_sc, 50000000ull, g_acquire[slot], VK_NULL_HANDLE, &idx);
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) plat_xchg32(&g_dirty, 1);
    vk_device_fault_report(r);
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) return 0;

    vkResetFences(c->device, 1, &g_fence[slot]);
    if (g_th_pending[slot]) {
        g_th_tag[g_th_pending[slot] % (uint64_t)g_th_n] = g_th_pending[slot];
        g_th_pending[slot] = 0;
    }

    VkCommandBuffer cb = g_cb[slot];
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(cb, &bi);
    if (!g_ts_state) g_ts_state = (g_ts_pool = vk_ts_pool(FRAMES, &g_ts_period)) ? 1 : -1;
    int fg_timed = g_ts_state > 0;
    if (fg_timed) {
        vkCmdResetQueryPool(cb, g_ts_pool, 2 * slot, 2);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_ts_pool, 2 * slot);
    }
    VkImage dst = g_sc_img[idx];
    sync_barrier(cb, dst, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
                 VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    ok = vk_fg_interp_record(cb, alpha, prev_slot, cur_slot, dst, g_sc_ext.width, g_sc_ext.height);
    if (!ok && !vk_fg_blit_cur_record(cb, cur_slot, dst, g_sc_ext.width, g_sc_ext.height)) {
        VkClearColorValue black = {.float32 = {0, 0, 0, 1}};
        VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &all);
    }
    VkImageLayout last = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    VkPipelineStageFlags2 last_stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    VkAccessFlags2 last_write = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    if (g_last_overlay && g_sc_view[idx]) {
        sync_barrier(cb, dst, last, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, last_stage, last_write,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        VkRenderingAttachmentInfo ca = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = g_sc_view[idx],
                                        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                        .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
        VkRenderingInfo ri = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, g_sc_ext}, .layerCount = 1,
                              .colorAttachmentCount = 1, .pColorAttachments = &ca};
        vkCmdBeginRendering(cb, &ri);
        menu_overlay_draw(cb);
        vkCmdEndRendering(cb);
        last = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        last_stage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        last_write = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    }
    sync_barrier(cb, dst, last, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, last_stage, last_write, VK_PIPELINE_STAGE_2_NONE, 0);
    if (fg_timed) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_ts_pool, 2 * slot + 1);
    vkEndCommandBuffer(cb);

    VkSemaphoreSubmitInfo wait = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = g_acquire[slot],
                                  .stageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT};
    VkSemaphoreSubmitInfo sig = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = g_render_done[idx],
                                 .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
    VkCommandBufferSubmitInfo cbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb};
    VkSubmitInfo2 si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .waitSemaphoreInfoCount = 1, .pWaitSemaphoreInfos = &wait,
                        .commandBufferInfoCount = 1, .pCommandBufferInfos = &cbi, .signalSemaphoreInfoCount = 1,
                        .pSignalSemaphoreInfos = &sig};
    vk_queue_lock();
    r = vkQueueSubmit2(c->gfx_queue, 1, &si, g_fence[slot]);
    vk_queue_unlock();
    if (r == VK_SUCCESS) {
        g_ts_on[slot] = (uint8_t)fg_timed;
        g_ts_is_fg[slot] = (uint8_t)fg_timed;
        VkPresentInfoKHR pi = {.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                               .waitSemaphoreCount = 1, .pWaitSemaphores = &g_render_done[idx],
                               .swapchainCount = 1, .pSwapchains = &g_sc, .pImageIndices = &idx};
        vk_queue_lock();
        VkResult pr = sc_fns()->present(c->gfx_queue, &pi);
        vk_queue_unlock();
        vk_device_fault_report(pr);
        if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR) plat_xchg32(&g_dirty, 1);
        if (ok) vk_fg_note_generated();
    } else {
        vk_device_fault_report(r);
        ok = 0;
    }
    g_frame++;
    return ok;
}

int vk_present_fg_frame(float alpha) {
    plat_rmutex_lock(&g_pl);
    int ok = present_fg_frame_locked(alpha, -1, -1, 0, 0);
    plat_rmutex_unlock(&g_pl);
    return ok;
}

int vk_present_fg_frame_ticket(float alpha, const VkPresentTicket *t) {
    if (!t || !t->ok || !t->fg_ready || t->fg_prev < 0 || t->fg_cur < 0) return 0;
    plat_rmutex_lock(&g_pl);
    int ok = present_fg_frame_locked(alpha, t->fg_prev, t->fg_cur, 1, t->sc_gen);
    plat_rmutex_unlock(&g_pl);
    return ok;
}

void gfx_window_resize(int cw, int chh) {
    gfx_window_start();
    wsys_resize(cw, chh);
    plat_rmutex_lock(&g_pl);
    create_swapchain();
    plat_rmutex_unlock(&g_pl);
}

// Called by vk_shutdown before the device goes away; the window and its thread stay.
void gfx_window_release_vk(void) {
    VkCtx *c = vk_ctx();
    plat_rmutex_lock(&g_pl);
    if (c && g_started) {
        vk_queue_lock();
        vkDeviceWaitIdle(c->device);
        vk_queue_unlock();
        g_pending_flip_n = 0;   // its blit is done (device idle); the swapchain goes away unpresented
        g_sc_gen++;
        vk_xefg_destroy_swapchain(c);
        g_xefg_mode = 0;
        menu_vk_release();
        leia_release(c);
        vk_framewarp_release();
        vk_fg_release();
        vk_upscale_release();
        vk_fsr_release();
        vk_color_release();
        free_capture();
        free_thumbs();
        for (int i = 0; i < FRAMES; i++) {
            vkDestroySemaphore(c->device, g_acquire[i], NULL);
            vkDestroyFence(c->device, g_fence[i], NULL);
        }
        destroy_active_swapchain_locked(c);
        vk_fsr_fg_release();
        if (g_pool) vkDestroyCommandPool(c->device, g_pool, NULL);
        if (g_ts_pool) { vkDestroyQueryPool(c->device, g_ts_pool, NULL); g_ts_pool = VK_NULL_HANDLE; }
        g_ts_state = 0;
        memset(g_ts_on, 0, sizeof g_ts_on);
        memset(g_ts_is_fg, 0, sizeof g_ts_is_fg);
        __atomic_store_n(&g_fg_gpu_ns, 0, __ATOMIC_RELAXED);
        sc_fns_reset();
        if (g_surface) {
            PFN_vkDestroySurfaceKHR d = (PFN_vkDestroySurfaceKHR)vk_dlss_instance_proc(c->instance, "vkDestroySurfaceKHR");
            (d ? d : vkDestroySurfaceKHR)(c->instance, g_surface, NULL);
        }
        if (g_reflex_sem) vkDestroySemaphore(c->device, g_reflex_sem, NULL);
        g_sc = VK_NULL_HANDLE; g_surface = VK_NULL_HANDLE; g_pool = VK_NULL_HANDLE; g_reflex_sem = VK_NULL_HANDLE; g_sc_n = 0;
        g_reflex_mode = -1;
        g_started = 0;     // the window and its thread stay; the next gfx_window_start makes a new surface
    }
    plat_rmutex_unlock(&g_pl);
}

void gfx_window_start(void) {
    plat_rmutex_lock(&g_start_lock);
    if (!g_started) {
        if (!vk_init()) rt_fatal("gfx: no usable Vulkan device (see the vk: lines above)");
        VkCtx *c = vk_ctx();
        static int opened;
        if (!opened && !(opened = wsys_open())) rt_fatal("gfx: window creation failed");
        g_surface = wsys_surface(c->instance);
        if (!g_surface) rt_fatal("gfx: no Vulkan surface for the window");

        VkCommandPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                       .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = c->gfx_family};
        vkCreateCommandPool(c->device, &pci, NULL, &g_pool);
        VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = g_pool,
                                          .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = FRAMES};
        vkAllocateCommandBuffers(c->device, &ai, g_cb);
        vkAllocateCommandBuffers(c->device, &ai, g_cb_woven);
        VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = VK_FENCE_CREATE_SIGNALED_BIT};
        VkSemaphoreCreateInfo semi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        for (int i = 0; i < FRAMES; i++) {
            vkCreateFence(c->device, &fi, NULL, &g_fence[i]);
            vkCreateSemaphore(c->device, &semi, NULL, &g_acquire[i]);
        }
        g_frame = 0;
        g_started = 1;
        plat_rmutex_lock(&g_pl);
        create_swapchain();
        plat_rmutex_unlock(&g_pl);
        int cw = 0, ch = 0;
        wsys_client_size(&cw, &ch);
        rt_log("gfx: window %dx%d at DPI %u, swapchain %ux%u format %d", cw, ch, gfx_window_dpi(), g_sc_ext.width,
               g_sc_ext.height, (int)g_sc_fmt);
    }
    plat_rmutex_unlock(&g_start_lock);
    vsync_ensure();
}
