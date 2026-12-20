// SteelTemple NVIDIA Streamline 2.14.16 Vulkan integration (DLSS 4/4.5 Super Resolution + DLSS-G MFG + Reflex/PCL).
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx.h"
#include "host.h"
#include "nvn_api.h"
#include "sl_shim.h"
#include "ui/menu.h"
#include "vk.h"
#include "vk_dlss.h"
#include "vk_fsr_fg.h"
#include "vk_xefg.h"
#include "stereo.h"

static struct {
    int wanted_sr, wanted_fg, started, ok;
    int have;
    VkDevice dev;
    uint32_t sl_gfx_queues, sl_compute_queues;
    uint32_t fg_max;          // numFramesToGenerateMax (1=2x, 3=4x, 5=6x)
    uint32_t fg_set;          // last frames sent to sl_shim_fg_set (~0u = never)
    uint32_t last_in_w, last_in_h, last_out_w, last_out_h;
    uint64_t eval_frames, last_eval_frame, nvn2_last_frame;
    uint64_t view_last_frame[2];   // the last frame each of eval_dlss_view's views was upscaled in
    volatile int nvn2_ever;
    volatile uint32_t nvn2_last_fid;
    volatile uint64_t fg_tagged_fid;
    volatile uint32_t fg_overlay_pres;
    volatile uint32_t fg_last_status;
    uint64_t fg_pres_sum, fg_pres_frames;
    int sl_reflex_mode;
    uint32_t sl_reflex_limit_us;
    // Fallback storage output image if UE5 out_color lacks STORAGE_BIT
    VkImage scratch_out;
    VmaAllocation scratch_alloc;
    VkImageView scratch_view;
    uint32_t scratch_w, scratch_h;
    VkFormat scratch_fmt;
} D = {.fg_set = ~0u, .sl_reflex_mode = -1, .sl_reflex_limit_us = ~0u};

static int dlss_third_party_fg_conflict(void) {
    // Streamline DLSS SR requires sl.common's vkQueuePresentKHR hook (presentCommon()) for per-frame tag GC.
    // AMD Native Vulkan FSR-FG (FGSWAPCHAIN_VK) and Intel XeSS-FG (DXGI) own presentation and bypass Streamline's
    // vkQueuePresentKHR; disable Streamline cleanly when those swapchain owners are selected at boot so AMD FSR /
    // Intel XeSS can handle native UE5 temporal SR with zero presentCommon() errors or leaks.
    return !vk_dlssg_wanted() && (vk_fsr_fg_wanted() || vk_xefg_wanted());
}

int vk_dlss_sr_wanted(void) {
    const char *up = cfg_value("NS2_UPSCALER");
    if (!up || strcmp(up, "dlss") != 0) return 0;
    if (dlss_third_party_fg_conflict()) return 0;
    return 1;
}

int vk_dlss_wanted(void) {
    return vk_dlss_sr_wanted() || vk_dlssg_wanted();
}

int vk_dlssg_wanted(void) {
    const char *fg = cfg_value("TOTK_FG_MODE");
    return fg && !strcmp(fg, "dlss_fg");
}

int vk_dlss_interposing(void) { return D.started; }

static int start_shim(void) {
    if (D.started) return 1;
#ifdef _WIN32
    wchar_t dir[MAX_PATH];
    DWORD n = GetModuleFileNameW(NULL, dir, MAX_PATH);
    while (n && dir[n - 1] != L'\\' && dir[n - 1] != L'/') n--;
    if (!n) return 0;
    dir[n - 1] = 0;
#else
    wchar_t dir[2] = L"";
#endif
    int fg = vk_dlssg_wanted();
    if (!sl_shim_init(dir, fg)) return 0;
    D.started = 1;
    return 1;
}

void vk_dlss_pre_instance(const VkExtensionProperties *avail, uint32_t n_avail, const char **ext, uint32_t *n_ext,
                          uint32_t cap) {
    const char *up = cfg_value("NS2_UPSCALER");
    if (up && !strcmp(up, "dlss") && dlss_third_party_fg_conflict()) {
        rt_log("dlss: Streamline DLSS SR disabled while %s owns the swapchain (bypasses Streamline presentCommon()); "
               "falling back temporal SR cleanly to %s",
               vk_fsr_fg_wanted() ? "AMD FSR-FG" : "Intel XeSS-FG",
               vk_fsr_fg_wanted() ? "AMD FSR 4/3.1" : "Intel XeSS 2");
    }
    D.wanted_sr = vk_dlss_sr_wanted();
    D.wanted_fg = vk_dlssg_wanted();
    if (!D.wanted_sr && !D.wanted_fg) return;
    if (!start_shim()) return;
    const char *const *ie = NULL;
    uint32_t ni = 0;
    if (!sl_shim_instance_extensions(&ie, &ni)) return;
    for (uint32_t i = 0; i < ni; i++) {
        int sup = 0;
        for (uint32_t a = 0; a < n_avail && !sup; a++) sup = !strcmp(avail[a].extensionName, ie[i]);
        if (!sup) continue;
        int have = 0;
        for (uint32_t k = 0; k < *n_ext && !have; k++) have = !strcmp(ext[k], ie[i]);
        if (!have && *n_ext < cap) {
            ext[(*n_ext)++] = ie[i];
            rt_log("dlss: instance extension %s for Streamline", ie[i]);
        }
    }
}

void vk_dlss_pre_device(uint32_t vendor, const VkExtensionProperties *avail, uint32_t n_avail, const char **ext,
                        uint32_t *n_ext, uint32_t cap, uint32_t *extra_queues) {
    *extra_queues = 0;
    D.sl_gfx_queues = 0;
    D.sl_compute_queues = 0;
    if (!vk_dlss_wanted()) return;
    if (vendor != 0x10de) {
        rt_log("dlss: non-NVIDIA GPU (vendor %#x): Streamline DLSS unavailable, falling back to FSR 1.0", vendor);
        vk_dlss_abort_pre_device();
        return;
    }
    if (!start_shim()) return;
    const char *const *de = NULL, *const *ie = NULL;
    uint32_t nd = 0, ni = 0, gq = 0, cq = 0;
    if (!sl_shim_requirements(avail, n_avail, &de, &nd, &ie, &ni, &gq, &cq)) {
        vk_dlss_abort_pre_device();
        return;
    }
    if (gq + cq > 15) {
        rt_log("dlss: Streamline requested %u+%u queues: too many, unavailable", gq, cq);
        vk_dlss_abort_pre_device();
        return;
    }
    uint32_t orig_n = *n_ext;
    for (uint32_t i = 0; i < nd; i++) {
        if (!strcmp(de[i], "VK_EXT_buffer_device_address")) continue;   // core 1.2 KHR already enabled
        int have = 0;
        for (uint32_t k = 0; k < *n_ext; k++) have |= !strcmp(ext[k], de[i]);
        if (have) continue;
        if (*n_ext >= cap) {
            *n_ext = orig_n;
            vk_dlss_abort_pre_device();
            return;
        }
        ext[(*n_ext)++] = de[i];
    }
    D.sl_gfx_queues = gq;
    D.sl_compute_queues = cq;
    *extra_queues = gq + cq;
    if (gq || cq) rt_log("dlss: reserving %u graphics + %u compute queues for Streamline", gq, cq);
}

void vk_dlss_abort_pre_device(void) {
    if (!D.started) return;
    D.started = 0;
    D.sl_gfx_queues = 0;
    D.sl_compute_queues = 0;
    sl_shim_shutdown();
}

void vk_dlss_post_device(VkInstance inst, VkPhysicalDevice phys, VkDevice dev, uint32_t gfx_family,
                         uint32_t gfx_queue_count) {
    if (!D.started) return;
    D.dev = dev;
    uint32_t gfx_idx = (D.sl_gfx_queues > 0 && 1 < gfx_queue_count) ? 1 : 0;
    uint32_t cmp_idx = (D.sl_compute_queues > 0 && 1 + D.sl_gfx_queues < gfx_queue_count) ? (1 + D.sl_gfx_queues) : 0;
    D.have = sl_shim_set_vulkan(inst, phys, dev, gfx_family, gfx_idx, gfx_family, cmp_idx);
    D.ok = (D.have & SL_SHIM_DLSS) != 0;
    if (D.have & SL_SHIM_FG) {
        uint32_t mx = 0;
        if (sl_shim_fg_state(&mx, NULL, NULL, NULL)) D.fg_max = mx;
        rt_log("dlss: Streamline DLSS Frame Generation ready (up to %ux on this GPU)", D.fg_max + 1);
    }
}

static void free_scratch(VkCtx *c) {
    if (!c || !c->device) return;
    if (D.scratch_view || D.scratch_out) {
        vk_queue_lock();
        vkDeviceWaitIdle(c->device);
        vk_queue_unlock();
    }
    if (D.scratch_view) { vkDestroyImageView(c->device, D.scratch_view, NULL); D.scratch_view = VK_NULL_HANDLE; }
    if (D.scratch_out && c->vma) { vmaDestroyImage(c->vma, D.scratch_out, D.scratch_alloc); D.scratch_out = VK_NULL_HANDLE; D.scratch_alloc = NULL; }
    D.scratch_w = D.scratch_h = 0;
    D.scratch_fmt = VK_FORMAT_UNDEFINED;
}

void vk_dlss_shutdown(VkCtx *c) {
    sl_shim_shutdown();
    if (c) free_scratch(c);
    memset(&D, 0, sizeof D);
    D.fg_set = ~0u;
    D.sl_reflex_mode = -1;
    D.sl_reflex_limit_us = ~0u;
}

// Route swapchain device calls (especially vkQueuePresentKHR -> sl.common presentCommon()) through Streamline
// whenever Streamline is interposing, while keeping surface creation native unless DLSS-G is active.
PFN_vkVoidFunction vk_dlss_proc(const char *name) {
    return (D.started && D.dev) ? sl_shim_device_proc(D.dev, name) : NULL;
}

PFN_vkVoidFunction vk_dlss_instance_proc(VkInstance inst, const char *name) {
    return (D.have & SL_SHIM_FG) ? sl_shim_instance_proc(inst, name) : NULL;
}

int vk_dlss_available(void) { return D.ok; }
int vk_dlssg_available(void) { return (D.have & SL_SHIM_FG) != 0; }
int vk_dlssg_reflex(void) { return (D.have & SL_SHIM_REFLEX) != 0; }
uint32_t vk_dlssg_max_mult(void) { return (D.have & SL_SHIM_FG) ? (D.fg_max ? D.fg_max + 1 : 2) : 0; }

uint32_t vk_dlssg_frames(void) {
    // Not in 3D: it reads one view's depth and motion for the whole picture, which holds two.
    if (!(D.have & SL_SHIM_FG) || !vk_dlssg_wanted() || stereo_active()) return 0;
    const char *ms = cfg_value("TOTK_FG_MULT");
    int m = (ms && *ms) ? atoi(ms) : 2;
    if (m < 2) m = 2;
    uint32_t n = (uint32_t)(m - 1);
    if (D.fg_max && n > D.fg_max) n = D.fg_max;
    return n;
}

void vk_dlssg_before_swapchain(void) {
    if (!(D.have & SL_SHIM_FG)) return;
    sl_shim_fg_loaded(vk_dlssg_frames() > 0);
}

void vk_dlssg_take_inputs_wait(VkSemaphore *sem, uint64_t *val) {
    if (sem) *sem = VK_NULL_HANDLE;
    if (val) *val = 0;
    if (!(D.have & SL_SHIM_FG)) return;
    sl_shim_fg_inputs_take(sem, val);
}

void vk_dlss_reflex_frame_start(uint32_t frame_id) {
    if (!(D.have & SL_SHIM_REFLEX)) return;
    const char *v = cfg_value("TOTK_REFLEX");
    int m = !strcmp(v, "boost") ? 2 : !strcmp(v, "on") ? 1 : 0;
    if (!m && vk_dlssg_frames() > 0) m = 1;   // DLSS-G requires Reflex ON
    uint32_t limit_us = 0;
    uint32_t dg_run = vk_dlssg_running();
    const char *pm = cfg_value("NS2_VK_PRESENT");
    int is_fifo = (!pm || !*pm || !strcmp(pm, "fifo"));
    if (dg_run > 1 && (!pm || strcmp(pm, "immediate") != 0)) {
        double hz = gfx_window_refresh_hz();
        double base_lim = frame_step_limit_hz();
        // Notebook §8.4.4: Under FIFO V-Sync when base_fps * dg_run <= display_hz (e.g. 60 * 2 = 120 on 120 Hz WOLED),
        // keep frameLimitUs = 0 so FIFO locks tear-free at 120.0 Hz without 58/60 Hz Reflex beat spikes (OLED flicker).
        int needs_vrr_cap = (!is_fifo) || (base_lim <= 0.0) || (base_lim * (double)dg_run > hz + 0.5);
        if (needs_vrr_cap && hz >= 30.0) {
            double out_fps = hz - (hz * hz) / 3600.0;
            if (out_fps >= 24.0) limit_us = (uint32_t)(1000000.0 / out_fps + 0.5);
        }
    }
    if (m != D.sl_reflex_mode || limit_us != D.sl_reflex_limit_us) {
        if (sl_shim_reflex_mode(m, limit_us)) {
            if (limit_us && dg_run > 1)
                rt_log("reflex: Streamline Reflex -> %s (VRR cap %.1f fps / %.1f base at %.1f Hz)",
                       m == 2 ? "ON + BOOST" : m ? "ON" : "OFF",
                       1e6 / (double)limit_us, 1e6 / (double)limit_us / (double)dg_run, gfx_window_refresh_hz());
            else
                rt_log("reflex: Streamline Reflex -> %s (no frame cap)", m == 2 ? "ON + BOOST" : m ? "ON" : "OFF");
            D.sl_reflex_mode = m;
            D.sl_reflex_limit_us = limit_us;
        }
    }
    // Notebook §3.3: game-thread Streamline slReflexSleep coordinates directly with sl.dlss_g (~5-9 ms latency).
    sl_shim_reflex_sleep(frame_id);
    sl_shim_pcl_marker(SL_PCL_SIM_START, frame_id);
}

void vk_dlss_pcl_marker(int marker, uint32_t frame_id) {
    if (!(D.have & SL_SHIM_REFLEX)) return;
    sl_shim_pcl_marker(marker, frame_id);
}

uint32_t vk_dlssg_running(void) {
    return (D.fg_set == ~0u || !D.fg_set) ? 0 : D.fg_set + 1;
}

uint32_t vk_dlssg_take_presented(void) {
    return __atomic_exchange_n(&D.fg_overlay_pres, 0, __ATOMIC_ACQ_REL);
}

uint32_t vk_dlssg_last_status(void) {
    return __atomic_load_n(&D.fg_last_status, __ATOMIC_RELAXED);
}

void vk_dlssg_on_blit(VkCommandBuffer cb, uint32_t sw_w, uint32_t sw_h, int menu_open) {
    if (!(D.have & SL_SHIM_FG) || !cb) return;
    uint64_t tfid = __atomic_load_n(&D.fg_tagged_fid, __ATOMIC_ACQUIRE);
    uint32_t fid = (uint32_t)vk_reflex_current_present_id();
    int tagged = tfid > 0 && (tfid >= fid || (fid - tfid) <= 2);
    uint32_t want = (!menu_open && tagged && D.last_in_w > 0 && D.last_in_h > 0) ? vk_dlssg_frames() : 0;
    if (!want && D.fg_set != 0) {
        int32_t rect[4] = {0, 0, (int32_t)sw_w, (int32_t)sw_h};
        sl_shim_fg_clear_tags(cb, fid ? fid : 1u, sw_w, sw_h, rect);
    }
}

void vk_dlssg_on_present(uint32_t sw_w, uint32_t sw_h, uint32_t num_back_buffers, int menu_open, uint32_t frame_id) {
    if (!(D.have & SL_SHIM_FG)) return;
    uint64_t tfid = __atomic_load_n(&D.fg_tagged_fid, __ATOMIC_ACQUIRE);
    int tagged = tfid > 0 && (tfid >= frame_id || (frame_id - tfid) <= 2);
    uint32_t want = (!menu_open && tagged && D.last_in_w > 0 && D.last_in_h > 0) ? vk_dlssg_frames() : 0;
    if (want != D.fg_set) {
        uint32_t mw = D.last_in_w ? D.last_in_w : sw_w;
        uint32_t mh = D.last_in_h ? D.last_in_h : sw_h;
        if (sl_shim_fg_set(want, mw, mh, sw_w, sw_h, num_back_buffers)) {
            D.fg_set = want;
            rt_log("dlss: Streamline DLSS-G -> %s (%ux)", want ? "ACTIVE" : "PAUSED/OFF", want + 1);
        }
    }
    if (!want) {
        __atomic_store_n(&D.fg_overlay_pres, 0, __ATOMIC_RELEASE);
    }
}

void vk_dlssg_post_present(void) {
    if (!(D.have & SL_SHIM_FG) || D.fg_set == ~0u || !D.fg_set) return;
    uint32_t mx = 0, st = 0, pres = 0, side = 0;
    if (!sl_shim_fg_state(&mx, &st, &pres, &side)) return;
    if (mx) D.fg_max = mx;
    __atomic_store_n(&D.fg_last_status, st, __ATOMIC_RELAXED);
    if (pres > 0) __atomic_add_fetch(&D.fg_overlay_pres, pres, __ATOMIC_RELEASE);
    D.fg_pres_sum += pres;
    D.fg_pres_frames++;
    if (D.fg_pres_frames == 60 || D.fg_pres_frames == 180 || (D.fg_pres_frames % 600) == 0) {
        double ratio = D.fg_pres_frames ? (double)D.fg_pres_sum / (double)D.fg_pres_frames : 0.0;
        rt_log("dlss: DLSS-G %ux state: status=%#x, Streamline presented %llu frames across %llu game frames (%.2fx, max=%ux, last_pres=%u)",
               D.fg_set + 1, st, (unsigned long long)D.fg_pres_sum, (unsigned long long)D.fg_pres_frames,
               ratio, D.fg_max ? D.fg_max + 1 : 0, pres);
        if (D.fg_pres_frames >= 600) {
            D.fg_pres_sum = 0;
            D.fg_pres_frames = 0;
        }
    }
    if (st != 0) {
        static uint32_t last_st;
        if (st != last_st) {
            last_st = st;
            rt_log("dlss: DLSS-G status=%#x (1=lowres 2=noReflex 4=HDR 8=consts)", st);
        }
    }
}

typedef struct {
    VkDevice dev;
    VkImageView views[4];
    int n;
} EvalViews;

static void free_eval_views(void *arg) {
    EvalViews *ev = arg;
    for (int i = 0; i < ev->n; i++)
        if (ev->views[i]) vkDestroyImageView(ev->dev, ev->views[i], NULL);
    free(ev);
}

static VkImageView make_2d_view(VkDevice dev, const VkTexImage *ti, int depth_only) {
    if (!ti || !ti->image) return VK_NULL_HANDLE;
    VkImageAspectFlags asp = depth_only ? VK_IMAGE_ASPECT_DEPTH_BIT : (ti->aspect & VK_IMAGE_ASPECT_DEPTH_BIT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT);
    VkImageViewCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = ti->image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = ti->format,
        .subresourceRange = {asp, 0, 1, 0, 1},
    };
    VkImageView v = VK_NULL_HANDLE;
    if (vkCreateImageView(dev, &vi, NULL, &v) != VK_SUCCESS) return VK_NULL_HANDLE;
    return v;
}

static int ensure_scratch(VkCtx *c, uint32_t w, uint32_t h, VkFormat fmt) {
    if (D.scratch_out && D.scratch_w == w && D.scratch_h == h && D.scratch_fmt == fmt) return 1;
    free_scratch(c);
    VkImageCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = {w, h, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ci, &ai, &D.scratch_out, &D.scratch_alloc, NULL) != VK_SUCCESS) return 0;
    VkImageViewCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = D.scratch_out,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    if (vkCreateImageView(c->device, &vi, NULL, &D.scratch_view) != VK_SUCCESS) { free_scratch(c); return 0; }
    D.scratch_w = w; D.scratch_h = h; D.scratch_fmt = fmt;
    return 1;
}

static int dlss_mode_for_ratio(uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h) {
    if (in_w >= out_w && in_h >= out_h) return 0;   // DLAA
    double r = (double)out_w / (double)in_w;
    if (r <= 1.05) return 0;   // DLAA
    if (r <= 1.60) return 1;   // Quality (~1.5x)
    if (r <= 1.85) return 2;   // Balanced (~1.7x)
    if (r <= 2.50) return 3;   // Performance (~2.0x)
    return 4;                  // Ultra Performance (~3.0x)
}

static int dlss_model_from_cfg(void) {
    const char *m = cfg_value("TOTK_DLSS_MODEL");
    if (!m || !*m || !strcmp(m, "auto")) return 3;
    if (!strcmp(m, "cnn") || !strcmp(m, "F") || !strcmp(m, "f")) return 0;
    if (!strcmp(m, "transformer") || !strcmp(m, "K") || !strcmp(m, "k") || !strcmp(m, "J") || !strcmp(m, "j")) return 1;
    if (!strcmp(m, "transformer2") || !strcmp(m, "M") || !strcmp(m, "m") || !strcmp(m, "L") || !strcmp(m, "l")) return 2;
    return 2;
}

static void set_identity4(float m[16]) {
    memset(m, 0, 16 * sizeof(float));
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

int vk_dlss_eval_nvn2(VkCommandBuffer cb, const p_eval_dlss *p, uint64_t fence) {
    if (!D.ok || !cb || !p || !p->in_color || !p->out_color || !p->depth || !p->mv) return 0;
    VkCtx *c = vk_ctx();
    if (!c) return 0;
    const VkTexImage *in_p = vk_texture_get(p->in_color);
    const VkTexImage *out_p = vk_texture_get(p->out_color);
    const VkTexImage *dep_p = vk_texture_get(p->depth);
    const VkTexImage *mv_p = vk_texture_get(p->mv);
    if (!in_p || !out_p || !dep_p || !mv_p) return 0;
    VkTexImage in_i = *in_p, out_i = *out_p, dep_i = *dep_p, mv_i = *mv_p;
    if (!in_i.image || !out_i.image || !dep_i.image || !mv_i.image) return 0;

    uint32_t in_w = p->in_w ? p->in_w : in_i.width;
    uint32_t in_h = p->in_h ? p->in_h : in_i.height;
    uint32_t out_w = p->out_w ? p->out_w : out_i.width;
    uint32_t out_h = p->out_h ? p->out_h : out_i.height;
    if (in_w > in_i.width) in_w = in_i.width;
    if (in_h > in_i.height) in_h = in_i.height;
    if (out_w > out_i.width) out_w = out_i.width;
    if (out_h > out_i.height) out_h = out_i.height;
    if (in_w < 32 || in_h < 32 || out_w < 32 || out_h < 32) return 0;
    if (!__atomic_exchange_n(&D.nvn2_ever, 1, __ATOMIC_ACQ_REL)) {
        // Hand permanent Streamline ownership to the replay thread after draining any in-flight boot present CB.
        vk_present_drain();
    }
    uint64_t cur_frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1;
    int view = eval_dlss_view(p);
    if (D.view_last_frame[view] == cur_frame) return 0;   // secondary pass in same game frame: blit fallback keeps common consts clean
    if (!view && D.view_last_frame[1] && cur_frame > D.view_last_frame[1] + 120) {   // 3D was turned off
        vk_queue_lock();
        vkDeviceWaitIdle(c->device);
        vk_queue_unlock();
        sl_shim_free_view(1);
        D.view_last_frame[1] = 0;
    }
    uint32_t fidx = (uint32_t)vk_reflex_current_present_id();
    if (!fidx) fidx = (uint32_t)cur_frame;
    if (!fidx) fidx = 1;
    if (view && D.nvn2_last_frame == cur_frame) fidx = (uint32_t)D.last_eval_frame;   // the second eye of the same frame
    else if (fidx <= (uint32_t)D.last_eval_frame) fidx = (uint32_t)D.last_eval_frame + 1;

    EvalViews *ev = calloc(1, sizeof *ev);
    if (!ev) return 0;
    ev->dev = c->device;
    VkImageView in_v = make_2d_view(c->device, &in_i, 0);
    VkImageView dep_v = make_2d_view(c->device, &dep_i, 1);
    VkImageView mv_v = make_2d_view(c->device, &mv_i, 0);
    if (in_v) ev->views[ev->n++] = in_v;
    if (dep_v) ev->views[ev->n++] = dep_v;
    if (mv_v) ev->views[ev->n++] = mv_v;

    int use_scratch = !(out_i.usage & VK_IMAGE_USAGE_STORAGE_BIT);
    VkImage dst_img = out_i.image;
    VkImageView dst_v = VK_NULL_HANDLE;
    uint32_t dst_usage = out_i.usage;
    if (use_scratch) {
        if (!ensure_scratch(c, out_w, out_h, out_i.format)) { free_eval_views(ev); return 0; }
        dst_img = D.scratch_out;
        dst_v = D.scratch_view;
        dst_usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        VkImageMemoryBarrier2 ib = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = D.scratch_out, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib};
        vkCmdPipelineBarrier2(cb, &dep);
    } else {
        dst_v = make_2d_view(c->device, &out_i, 0);
        if (dst_v) ev->views[ev->n++] = dst_v;
    }

    if (!in_v || !dst_v || !dep_v || !mv_v) {
        free_eval_views(ev);
        return 0;
    }

    // Full memory barrier before Streamline compute execution.
    VkMemoryBarrier2 mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
    };
    VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &dep);

    SlShimFrame f;
    memset(&f, 0, sizeof f);
    f.frame_index = fidx;
    f.reset = p->history_reset ? 1 : 0;
    f.mode = dlss_mode_for_ratio(in_w, in_h, out_w, out_h);
    f.model = dlss_model_from_cfg();
    f.in_w = in_w; f.in_h = in_h;
    f.out_w = out_w; f.out_h = out_h;
    f.hdr = in_i.format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
            in_i.format == VK_FORMAT_R16G16B16A16_SFLOAT ||
            in_i.format == VK_FORMAT_R32G32B32A32_SFLOAT;
    f.depth_inverted = vk_exec_depth_is_inverted(dep_i.image);
    f.mv_dilated = 0;
    f.mv_scale[0] = (p->mv_scale_x != 0.0f ? p->mv_scale_x : 1.0f) / (float)in_w;
    f.mv_scale[1] = (p->mv_scale_y != 0.0f ? p->mv_scale_y : 1.0f) / (float)in_h;
    f.pre_exposure = p->pre_exposure > 0.0f ? p->pre_exposure : 1.0f;
    f.jitter[0] = p->jitter_x;
    f.jitter[1] = p->jitter_y;
    set_identity4(f.view_to_clip);
    set_identity4(f.clip_to_view);
    set_identity4(f.clip_to_prev_clip);
    set_identity4(f.prev_clip_to_clip);
    set_identity4(f.identity);
    f.cam_up[1] = 1.0f; f.cam_right[0] = 1.0f; f.cam_fwd[2] = 1.0f;
    f.near_plane = 0.1f; f.far_plane = 10000.0f;
    f.fov = 1.0471975f; f.aspect = (float)out_w / (float)out_h;
    f.color_in = (SlShimImage){in_i.image, in_v, in_i.format, in_i.width, in_i.height, in_i.usage};
    f.viewport = (uint32_t)view;
    f.color_x = p->in_x; f.color_y = p->in_y;
    f.depth_x = p->depth_x; f.depth_y = p->depth_y;
    f.mv_x = p->mv_x; f.mv_y = p->mv_y;
    if (use_scratch) {
        f.color_out = (SlShimImage){dst_img, dst_v, out_i.format, out_w, out_h, dst_usage};
    } else {
        f.color_out = (SlShimImage){dst_img, dst_v, out_i.format, out_i.width, out_i.height, dst_usage};
        f.out_x = p->out_x; f.out_y = p->out_y;
    }
    f.depth = (SlShimImage){dep_i.image, dep_v, dep_i.format, dep_i.width, dep_i.height, dep_i.usage};
    f.mvec = (SlShimImage){mv_i.image, mv_v, mv_i.format, mv_i.width, mv_i.height, mv_i.usage};
    f.fg = (vk_dlssg_frames() > 0 && !menu_is_open()) ? 1 : 0;

    // Drain the async command recorder thread IMMEDIATELY before Streamline records directly into `cb` (two threads
    // must never record into the same VkCommandBuffer concurrently).
    rec_drain();
    int ok = sl_shim_evaluate(cb, &f);
    vkCmdPipelineBarrier2(cb, &dep);

    if (ok && use_scratch) {
        VkImageCopy cp = {
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .dstOffset = {(int32_t)p->out_x, (int32_t)p->out_y, 0},
            .extent = {out_w, out_h, 1},
        };
        vkCmdCopyImage(cb, D.scratch_out, VK_IMAGE_LAYOUT_GENERAL, out_i.image, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
        vkCmdPipelineBarrier2(cb, &dep);
    }

    vk_completion_add(fence, free_eval_views, ev);

    if (ok) {
        vk_texture_gpu_written_level(p->out_color, 0);
        D.last_in_w = in_w; D.last_in_h = in_h;
        D.last_out_w = out_w; D.last_out_h = out_h;
        D.eval_frames++;
        D.last_eval_frame = fidx;
        D.nvn2_last_frame = D.view_last_frame[view] = cur_frame;
        __atomic_store_n(&D.nvn2_last_fid, fidx, __ATOMIC_RELEASE);
        if (f.fg) __atomic_store_n(&D.fg_tagged_fid, fidx, __ATOMIC_RELEASE);
        static int said[2];
        if (!said[view]++ || (D.eval_frames % 600) == 0) {
            rt_log("dlss: NVIDIA Streamline DLSS active (view %d at %u,%u, %ux%u -> %ux%u, fmt=%d, invZ=%d, frames=%llu)",
                   view, p->in_x, p->in_y, in_w, in_h, out_w, out_h, (int)in_i.format, f.depth_inverted, (unsigned long long)D.eval_frames);
        }
    }
    return ok;
}

int vk_dlss_tag_fg_nvn2(VkCommandBuffer cb, const p_eval_dlss *p, uint64_t fence) {
    if (!(D.have & SL_SHIM_FG) || !vk_dlssg_frames() || menu_is_open() || !cb || !p || !p->depth || !p->mv) return 0;
    VkCtx *c = vk_ctx();
    if (!c) return 0;
    const VkTexImage *dep_p = vk_texture_get(p->depth);
    const VkTexImage *mv_p = vk_texture_get(p->mv);
    const VkTexImage *out_p = p->out_color ? vk_texture_get(p->out_color) : NULL;
    if (!dep_p || !mv_p) return 0;
    VkTexImage dep_i = *dep_p, mv_i = *mv_p;
    if (!dep_i.image || !mv_i.image) return 0;
    uint32_t in_w = p->in_w ? p->in_w : dep_i.width;
    uint32_t in_h = p->in_h ? p->in_h : dep_i.height;
    uint32_t out_w = p->out_w ? p->out_w : (out_p ? out_p->width : in_w);
    uint32_t out_h = p->out_h ? p->out_h : (out_p ? out_p->height : in_h);
    if (in_w < 32 || in_h < 32 || out_w < 32 || out_h < 32) return 0;
    if (!__atomic_exchange_n(&D.nvn2_ever, 1, __ATOMIC_ACQ_REL)) {
        vk_present_drain();
    }
    uint64_t cur_frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1;
    if (D.nvn2_last_frame == cur_frame) return 0;
    uint32_t fidx = (uint32_t)vk_reflex_current_present_id();
    if (!fidx) fidx = (uint32_t)cur_frame;
    if (!fidx) fidx = 1;
    if (fidx <= (uint32_t)D.last_eval_frame) fidx = (uint32_t)D.last_eval_frame + 1;

    EvalViews *ev = calloc(1, sizeof *ev);
    if (!ev) return 0;
    ev->dev = c->device;
    VkImageView dep_v = make_2d_view(c->device, &dep_i, 1);
    VkImageView mv_v = make_2d_view(c->device, &mv_i, 0);
    if (dep_v) ev->views[ev->n++] = dep_v;
    if (mv_v) ev->views[ev->n++] = mv_v;
    if (!dep_v || !mv_v) { free_eval_views(ev); return 0; }

    SlShimFrame f;
    memset(&f, 0, sizeof f);
    f.frame_index = fidx;
    f.reset = p->history_reset ? 1 : 0;
    f.in_w = in_w; f.in_h = in_h; f.out_w = out_w; f.out_h = out_h;
    f.depth_inverted = vk_exec_depth_is_inverted(dep_i.image);
    f.mv_scale[0] = (p->mv_scale_x != 0.0f ? p->mv_scale_x : 1.0f) / (float)in_w;
    f.mv_scale[1] = (p->mv_scale_y != 0.0f ? p->mv_scale_y : 1.0f) / (float)in_h;
    f.jitter[0] = p->jitter_x; f.jitter[1] = p->jitter_y;
    set_identity4(f.view_to_clip); set_identity4(f.clip_to_view);
    set_identity4(f.clip_to_prev_clip); set_identity4(f.prev_clip_to_clip); set_identity4(f.identity);
    f.cam_up[1] = 1.0f; f.cam_right[0] = 1.0f; f.cam_fwd[2] = 1.0f;
    f.near_plane = 0.1f; f.far_plane = 10000.0f;
    f.fov = 1.0471975f; f.aspect = (float)out_w / (float)out_h;
    f.depth = (SlShimImage){dep_i.image, dep_v, dep_i.format, dep_i.width, dep_i.height, dep_i.usage};
    f.mvec = (SlShimImage){mv_i.image, mv_v, mv_i.format, mv_i.width, mv_i.height, mv_i.usage};
    f.depth_x = p->depth_x; f.depth_y = p->depth_y;
    f.mv_x = p->mv_x; f.mv_y = p->mv_y;
    f.fg = 1;
    rec_drain();
    int ok = sl_shim_tag_fg_nvn2(cb, &f);
    vk_completion_add(fence, free_eval_views, ev);
    if (ok) {
        D.last_in_w = in_w; D.last_in_h = in_h;
        D.last_out_w = out_w; D.last_out_h = out_h;
        D.last_eval_frame = fidx;
        D.nvn2_last_frame = cur_frame;
        __atomic_store_n(&D.nvn2_last_fid, fidx, __ATOMIC_RELEASE);
        __atomic_store_n(&D.fg_tagged_fid, fidx, __ATOMIC_RELEASE);
    }
    return ok;
}

int vk_dlss_nvn2_recent(void) {
    uint64_t cur = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1;
    return D.nvn2_last_frame > 0 && cur >= D.nvn2_last_frame && (cur - D.nvn2_last_frame) <= 2;
}

int vk_dlss_nvn2_for_frame(uint32_t frame_id) {
    if (frame_id > 0) {
        uint32_t last_fid = __atomic_load_n(&D.nvn2_last_fid, __ATOMIC_ACQUIRE);
        if (last_fid > 0) return last_fid == frame_id;
    }
    return vk_dlss_nvn2_recent();
}

int vk_dlss_eval_present(VkCommandBuffer cb, VkImage in_img, VkImageView in_v, VkFormat in_fmt, uint32_t in_w,
                         uint32_t in_h, VkImage out_img, VkImageView out_v, VkFormat out_fmt, uint32_t out_w,
                         uint32_t out_h, VkImage dep_img, VkImageView dep_v, VkImage mv_img, VkImageView mv_v,
                         int reset, int tag_fg, uint32_t frame_id) {
    if (__atomic_load_n(&D.nvn2_ever, __ATOMIC_ACQUIRE)) return 0;
    if (!D.ok || !cb || !in_img || !in_v || !out_img || !out_v || !dep_img || !dep_v || !mv_img || !mv_v) return 0;
    if (in_w < 32 || in_h < 32 || out_w < 32 || out_h < 32) return 0;
    uint32_t fidx = frame_id ? frame_id : (uint32_t)vk_reflex_current_present_id();
    if (!fidx) fidx = 1;
    if (fidx <= (uint32_t)D.last_eval_frame) fidx = (uint32_t)D.last_eval_frame + 1;

    VkMemoryBarrier2 mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
    };
    VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &dep);

    SlShimFrame f;
    memset(&f, 0, sizeof f);
    f.frame_index = fidx;
    f.reset = (reset || D.eval_frames == 0) ? 1 : 0;
    f.mode = dlss_mode_for_ratio(in_w, in_h, out_w, out_h);
    f.model = dlss_model_from_cfg();
    f.in_w = in_w; f.in_h = in_h;
    f.out_w = out_w; f.out_h = out_h;
    f.hdr = (in_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || in_fmt == VK_FORMAT_R16G16B16A16_SFLOAT) ? 1 : 0;
    f.depth_inverted = 1;
    f.mv_dilated = 0;
    f.mv_scale[0] = 1.0f / (float)in_w;
    f.mv_scale[1] = 1.0f / (float)in_h;
    f.mv_invalid = 65504.0f;
    f.pre_exposure = 1.0f;
    f.bb_rect[0] = 0; f.bb_rect[1] = 0; f.bb_rect[2] = (int32_t)out_w; f.bb_rect[3] = (int32_t)out_h;
    set_identity4(f.view_to_clip); set_identity4(f.clip_to_view);
    set_identity4(f.clip_to_prev_clip); set_identity4(f.prev_clip_to_clip); set_identity4(f.identity);
    f.cam_up[1] = 1.0f; f.cam_right[0] = 1.0f; f.cam_fwd[2] = 1.0f;
    f.near_plane = 0.1f; f.far_plane = 10000.0f;
    f.fov = 1.0471975f; f.aspect = (float)out_w / (float)out_h;
    uint32_t iu = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    uint32_t ou = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    uint32_t du = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    uint32_t mu = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    f.color_in = (SlShimImage){in_img, in_v, in_fmt, in_w, in_h, iu};
    f.color_out = (SlShimImage){out_img, out_v, out_fmt, out_w, out_h, ou};
    f.depth = (SlShimImage){dep_img, dep_v, VK_FORMAT_D32_SFLOAT, in_w, in_h, du};
    f.mvec = (SlShimImage){mv_img, mv_v, VK_FORMAT_R16G16_SFLOAT, in_w, in_h, mu};
    f.fg = (tag_fg && vk_dlssg_frames() > 0 && !menu_is_open()) ? 1 : 0;

    int ok = sl_shim_evaluate(cb, &f);
    vkCmdPipelineBarrier2(cb, &dep);
    if (ok) {
        D.last_in_w = in_w; D.last_in_h = in_h;
        D.last_out_w = out_w; D.last_out_h = out_h;
        D.eval_frames++;
        D.last_eval_frame = fidx;
        if (f.fg) __atomic_store_n(&D.fg_tagged_fid, fidx, __ATOMIC_RELEASE);
        if (D.eval_frames == 1 || (D.eval_frames % 600) == 0) {
            rt_log("dlss: NVIDIA Streamline DLSS active (present-stage %ux%u -> %ux%u, mode=%d, frames=%llu)",
                   in_w, in_h, out_w, out_h, f.mode, (unsigned long long)D.eval_frames);
        }
    }
    return ok;
}

int vk_dlss_tag_fg_present(VkCommandBuffer cb, VkImage dep_img, VkImageView dep_v, VkImage mv_img, VkImageView mv_v,
                           uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h, int reset, uint32_t frame_id) {
    if (__atomic_load_n(&D.nvn2_ever, __ATOMIC_ACQUIRE)) return 0;
    if (!(D.have & SL_SHIM_FG) || !vk_dlssg_frames() || menu_is_open() || !cb || !dep_img || !dep_v || !mv_img || !mv_v)
        return 0;
    if (in_w < 32 || in_h < 32 || out_w < 32 || out_h < 32) return 0;
    uint32_t fidx = frame_id ? frame_id : (uint32_t)vk_reflex_current_present_id();
    if (!fidx) fidx = 1;
    if (fidx <= (uint32_t)D.last_eval_frame) fidx = (uint32_t)D.last_eval_frame + 1;

    SlShimFrame f;
    memset(&f, 0, sizeof f);
    f.frame_index = fidx;
    f.reset = reset ? 1 : 0;
    f.in_w = in_w; f.in_h = in_h; f.out_w = out_w; f.out_h = out_h;
    f.depth_inverted = 1;
    f.mv_scale[0] = 1.0f / (float)in_w;
    f.mv_scale[1] = 1.0f / (float)in_h;
    f.mv_invalid = 65504.0f;
    f.bb_rect[0] = 0; f.bb_rect[1] = 0; f.bb_rect[2] = (int32_t)out_w; f.bb_rect[3] = (int32_t)out_h;
    set_identity4(f.view_to_clip); set_identity4(f.clip_to_view);
    set_identity4(f.clip_to_prev_clip); set_identity4(f.prev_clip_to_clip); set_identity4(f.identity);
    f.cam_up[1] = 1.0f; f.cam_right[0] = 1.0f; f.cam_fwd[2] = 1.0f;
    f.near_plane = 0.1f; f.far_plane = 10000.0f;
    f.fov = 1.0471975f; f.aspect = (float)out_w / (float)out_h;
    uint32_t du = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    uint32_t mu = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    f.depth = (SlShimImage){dep_img, dep_v, VK_FORMAT_D32_SFLOAT, in_w, in_h, du};
    f.mvec = (SlShimImage){mv_img, mv_v, VK_FORMAT_R16G16_SFLOAT, in_w, in_h, mu};
    f.fg = 1;
    int ok = sl_shim_tag_fg_nvn2(cb, &f);
    if (ok) {
        D.last_in_w = in_w; D.last_in_h = in_h;
        D.last_out_w = out_w; D.last_out_h = out_h;
        D.last_eval_frame = fidx;
        __atomic_store_n(&D.fg_tagged_fid, fidx, __ATOMIC_RELEASE);
    }
    return ok;
}
