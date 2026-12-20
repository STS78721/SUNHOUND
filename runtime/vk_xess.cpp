// SteelTemple Intel XeSS 2 (libxess.dll 2.0.2+) Vulkan Super Resolution integration.
// Plugs directly into UE5's native NVN2 EvaluateDlss path (linear HDR scene color + reverse-Z depth + motion vectors + jitter)
// before the HUD is rendered.
#include "vk_xess.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "xess/xess.h"
#include "xess/xess_vk.h"

extern "C" {
#include "cfg.h"
#include "host.h"
#include "nvn_api.h"
#include "vk.h"
#include "vk_dlss.h"
#include "vk_xefg.h"
}

namespace {

// What XeSS keeps for one view. In 3D each eye needs its own, or one eye's history would be blended into the other.
struct XessView {
    xess_context_handle_t ctx = nullptr;
    uint32_t ctx_ow = 0, ctx_oh = 0;
    xess_quality_settings_t ctx_qual = XESS_QUALITY_SETTING_QUALITY;
    bool ctx_hdr = false;
    bool ctx_inv_z = true;
    uint64_t eval_frames = 0;
    uint64_t last_eval_frame = 0;
};

struct XessState : XessView {   // the base holds the view in use, `other` the one that is not
    XessView other;
    int view = 0;
    void select(int v) {
        if (v != view) std::swap(static_cast<XessView &>(*this), other), view = v;
    }
    std::mutex mu;
    bool tried = false;
    bool ok = false;
    bool inst_ok = false;
    bool dev_ext_ok = false;
    bool dev_feat_ok = false;
    bool failed = false;

    HMODULE lib = nullptr;
    decltype(&xessGetVersion) fn_version = nullptr;
    decltype(&xessVKGetRequiredInstanceExtensions) fn_inst_ext = nullptr;
    decltype(&xessVKGetRequiredDeviceExtensions) fn_dev_ext = nullptr;
    decltype(&xessVKGetRequiredDeviceFeatures) fn_dev_feat = nullptr;
    decltype(&xessVKCreateContext) fn_create = nullptr;
    decltype(&xessVKInit) fn_init = nullptr;
    decltype(&xessVKExecute) fn_exec = nullptr;
    decltype(&xessDestroyContext) fn_destroy = nullptr;
    decltype(&xessSetVelocityScale) fn_vel_scale = nullptr;
    decltype(&xessSetJitterScale) fn_jit_scale = nullptr;
    decltype(&xessSetLoggingCallback) fn_log = nullptr;
    decltype(&xessGetIntelXeFXVersion) fn_xefx = nullptr;

    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;

    char ver_str[32] = {};

    VkImage scratch_out = VK_NULL_HANDLE;
    VmaAllocation scratch_alloc = nullptr;
    VkImageView scratch_view = VK_NULL_HANDLE;
    uint32_t scratch_w = 0, scratch_h = 0;
    VkFormat scratch_fmt = VK_FORMAT_UNDEFINED;

    uint64_t nvn2_last_frame = 0;
    std::atomic<bool> nvn2_ever{false};
};

XessState &X() {
    static XessState *s = new XessState();
    return *s;
}

const char *xess_err(xess_result_t r) {
    switch (r) {
    case XESS_RESULT_SUCCESS: return "success";
    case XESS_RESULT_WARNING_OLD_DRIVER: return "old driver";
    case XESS_RESULT_ERROR_UNSUPPORTED_DEVICE: return "unsupported device";
    case XESS_RESULT_ERROR_UNSUPPORTED_DRIVER: return "unsupported driver";
    case XESS_RESULT_ERROR_INVALID_ARGUMENT: return "invalid argument";
    case XESS_RESULT_ERROR_DEVICE_OUT_OF_MEMORY: return "out of VRAM";
    case XESS_RESULT_ERROR_DEVICE: return "device error";
    case XESS_RESULT_ERROR_UNSUPPORTED: return "unsupported";
    default: return "error";
    }
}

void on_xess_log(const char *msg, xess_logging_level_t lvl) {
    if (lvl >= XESS_LOGGING_LEVEL_ERROR)
        rt_log("xess: Intel error: %s", msg ? msg : "");
    else if (std::getenv("YATMB_XESS_DEBUG") || std::getenv("NS2_XESS_DEBUG"))
        rt_log("xess: Intel warn: %s", msg ? msg : "");
}

std::string exe_dir_str() {
    char path[MAX_PATH] = {};
    DWORD n = GetModuleFileNameA(nullptr, path, MAX_PATH);
    while (n && path[n - 1] != '\\' && path[n - 1] != '/') n--;
    if (n > 0) path[n - 1] = 0;
    return std::string(path);
}

bool load_locked(XessState &x) {
    if (x.tried) return x.ok;
    x.tried = true;

    std::vector<std::string> dirs;
    if (const char *e = std::getenv("YATMB_XESS_DIR"); e && *e) dirs.emplace_back(e);
    if (const char *e = std::getenv("NS2_XESS_DIR"); e && *e) dirs.emplace_back(e);
    if (const char *e = std::getenv("TOTK_XESS_DIR"); e && *e) dirs.emplace_back(e);
    const std::string ex = exe_dir_str();
    if (!ex.empty()) {
        dirs.push_back(ex);
        dirs.push_back(ex + "\\bin");
    }

    std::string searched;
    for (const std::string &d : dirs) {
        if (!searched.empty()) searched += ", ";
        searched += d;
        const std::string p = d + "\\libxess.dll";
        if (GetFileAttributesA(p.c_str()) == INVALID_FILE_ATTRIBUTES) continue;
        x.lib = LoadLibraryExA(p.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!x.lib) {
            rt_log("xess: failed to load %s (win32 err %lu)", p.c_str(), (unsigned long)GetLastError());
            continue;
        }
        rt_log("xess: loaded %s", p.c_str());
        break;
    }
    if (!x.lib) {
        rt_log("xess: libxess.dll not found in [%s]", searched.c_str());
        return false;
    }

    auto sym = [&](const char *n) { return reinterpret_cast<void *>(GetProcAddress(x.lib, n)); };
    x.fn_version = (decltype(x.fn_version))sym("xessGetVersion");
    x.fn_inst_ext = (decltype(x.fn_inst_ext))sym("xessVKGetRequiredInstanceExtensions");
    x.fn_dev_ext = (decltype(x.fn_dev_ext))sym("xessVKGetRequiredDeviceExtensions");
    x.fn_dev_feat = (decltype(x.fn_dev_feat))sym("xessVKGetRequiredDeviceFeatures");
    x.fn_create = (decltype(x.fn_create))sym("xessVKCreateContext");
    x.fn_init = (decltype(x.fn_init))sym("xessVKInit");
    x.fn_exec = (decltype(x.fn_exec))sym("xessVKExecute");
    x.fn_destroy = (decltype(x.fn_destroy))sym("xessDestroyContext");
    x.fn_vel_scale = (decltype(x.fn_vel_scale))sym("xessSetVelocityScale");
    x.fn_jit_scale = (decltype(x.fn_jit_scale))sym("xessSetJitterScale");
    x.fn_log = (decltype(x.fn_log))sym("xessSetLoggingCallback");
    x.fn_xefx = (decltype(x.fn_xefx))sym("xessGetIntelXeFXVersion");

    if (!x.fn_version || !x.fn_inst_ext || !x.fn_dev_ext || !x.fn_dev_feat || !x.fn_create || !x.fn_init ||
        !x.fn_exec || !x.fn_destroy || !x.fn_vel_scale || !x.fn_jit_scale) {
        rt_log("xess: libxess.dll missing Vulkan entry points (need XeSS 1.3+/2.0+)");
        return false;
    }
    xess_version_t v{};
    if (x.fn_version(&v) == XESS_RESULT_SUCCESS) {
        std::snprintf(x.ver_str, sizeof x.ver_str, "%u.%u.%u", v.major, v.minor, v.patch);
        rt_log("xess: Intel XeSS %s ready", x.ver_str);
    }
    x.ok = true;
    return true;
}

int promoted_to(VkStructureType t) {
    switch (t) {
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES: return 1;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES: return 2;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES: return 3;
    default: return 0;
    }
}

void destroy_ctx_locked(XessState &x) {
    if (!x.ctx) return;
    if (x.dev) {
        vk_queue_lock();
        vkDeviceWaitIdle(x.dev);
        vk_queue_unlock();
    }
    x.fn_destroy(x.ctx);
    x.ctx = nullptr;
    x.ctx_ow = x.ctx_oh = 0;
}

void free_scratch_locked(XessState &x, VkCtx *c) {
    if (!c || !c->device) return;
    if (x.scratch_view || x.scratch_out) {
        vk_queue_lock();
        vkDeviceWaitIdle(c->device);
        vk_queue_unlock();
    }
    if (x.scratch_view) {
        vkDestroyImageView(c->device, x.scratch_view, nullptr);
        x.scratch_view = VK_NULL_HANDLE;
    }
    if (x.scratch_out && c->vma) {
        vmaDestroyImage(c->vma, x.scratch_out, x.scratch_alloc);
        x.scratch_out = VK_NULL_HANDLE;
        x.scratch_alloc = nullptr;
    }
    x.scratch_w = x.scratch_h = 0;
    x.scratch_fmt = VK_FORMAT_UNDEFINED;
}

bool ensure_scratch_locked(XessState &x, VkCtx *c, uint32_t w, uint32_t h, VkFormat fmt) {
    if (x.scratch_out && x.scratch_w == w && x.scratch_h == h && x.scratch_fmt == fmt) return true;
    free_scratch_locked(x, c);
    VkImageCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateImage(c->vma, &ci, &ai, &x.scratch_out, &x.scratch_alloc, nullptr) != VK_SUCCESS) return false;
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = x.scratch_out;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(c->device, &vi, nullptr, &x.scratch_view) != VK_SUCCESS) {
        free_scratch_locked(x, c);
        return false;
    }
    x.scratch_w = w;
    x.scratch_h = h;
    x.scratch_fmt = fmt;
    return true;
}

struct XessViews {
    VkDevice dev;
    VkImageView views[4];
    int n;
};

void free_xess_views(void *arg) {
    auto *v = static_cast<XessViews *>(arg);
    for (int i = 0; i < v->n; i++)
        if (v->views[i]) vkDestroyImageView(v->dev, v->views[i], nullptr);
    std::free(v);
}

VkImageView make_2d_view(VkDevice dev, const VkTexImage *ti, bool depth_only) {
    if (!ti || !ti->image) return VK_NULL_HANDLE;
    VkImageAspectFlags asp = depth_only
                                 ? VK_IMAGE_ASPECT_DEPTH_BIT
                                 : ((ti->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                                             : VK_IMAGE_ASPECT_COLOR_BIT);
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = ti->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = ti->format;
    vi.subresourceRange = {asp, 0, 1, 0, 1};
    VkImageView out = VK_NULL_HANDLE;
    if (vkCreateImageView(dev, &vi, nullptr, &out) != VK_SUCCESS) return VK_NULL_HANDLE;
    return out;
}

VkImageMemoryBarrier2 img_barrier(VkImage img, VkImageAspectFlags asp, VkAccessFlags2 src, VkAccessFlags2 dst,
                                  VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier2 b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.srcAccessMask = src;
    b.dstAccessMask = dst;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {asp, 0, 1, 0, 1};
    return b;
}

bool ensure_ctx_locked_qual(XessState &x, uint32_t ow, uint32_t oh, bool hdr, bool inv_z, xess_quality_settings_t qual) {
    if (x.ctx && x.ctx_ow == ow && x.ctx_oh == oh && x.ctx_qual == qual && x.ctx_hdr == hdr && x.ctx_inv_z == inv_z)
        return true;
    destroy_ctx_locked(x);

    const auto t0 = std::chrono::steady_clock::now();
    xess_result_t r = x.fn_create(x.inst, x.phys, x.dev, &x.ctx);
    if (r != XESS_RESULT_SUCCESS || !x.ctx) {
        rt_log("xess: xessVKCreateContext failed (%d: %s)", (int)r, xess_err(r));
        x.ctx = nullptr;
        x.failed = true;
        return false;
    }
    if (x.fn_log) x.fn_log(x.ctx, XESS_LOGGING_LEVEL_WARNING, &on_xess_log);

    xess_vk_init_params_t ip{};
    ip.outputResolution = {ow, oh};
    ip.qualitySetting = qual;
    ip.initFlags = (inv_z ? (uint32_t)XESS_INIT_FLAG_INVERTED_DEPTH : 0u) |
                   (uint32_t)(hdr ? XESS_INIT_FLAG_ENABLE_AUTOEXPOSURE : XESS_INIT_FLAG_LDR_INPUT_COLOR);
    r = x.fn_init(x.ctx, &ip);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (r != XESS_RESULT_SUCCESS) {
        rt_log("xess: xessVKInit failed (%d: %s, %ux%u, qual=%d, hdr=%d, invZ=%d)", (int)r, xess_err(r), ow, oh,
               (int)qual, (int)hdr, (int)inv_z);
        x.fn_destroy(x.ctx);
        x.ctx = nullptr;
        x.failed = true;
        return false;
    }
    x.fn_vel_scale(x.ctx, 1.0f, 1.0f);
    x.fn_jit_scale(x.ctx, 1.0f, 1.0f);
    x.ctx_ow = ow;
    x.ctx_oh = oh;
    x.ctx_qual = qual;
    x.ctx_hdr = hdr;
    x.ctx_inv_z = inv_z;

    if (x.fn_xefx) {
        xess_version_t fx{};
        if (x.fn_xefx(x.ctx, &fx) == XESS_RESULT_SUCCESS && (fx.major || fx.minor || fx.patch))
            rt_log("xess: Intel XeFX %u.%u.%u (XMX hardware path)", fx.major, fx.minor, fx.patch);
    }
    rt_log("xess: Intel XeSS %s context ready (%ux%u, qual=%d, hdr=%d, invZ=%d, %.1f ms)", x.ver_str, ow, oh, (int)qual,
           (int)hdr, (int)inv_z, ms);
    return true;
}

xess_quality_settings_t xess_quality_for_ratio(uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h) {
    if (in_w >= out_w && in_h >= out_h) return XESS_QUALITY_SETTING_AA;
    double r = (double)out_w / (double)in_w;
    if (r <= 1.05) return XESS_QUALITY_SETTING_AA;
    if (r <= 1.38) return XESS_QUALITY_SETTING_ULTRA_QUALITY;
    if (r <= 1.60) return XESS_QUALITY_SETTING_QUALITY;
    if (r <= 1.85) return XESS_QUALITY_SETTING_BALANCED;
    if (r <= 2.25) return XESS_QUALITY_SETTING_PERFORMANCE;
    return XESS_QUALITY_SETTING_ULTRA_PERFORMANCE;
}

}  // namespace

extern "C" {

int vk_xess_wanted(void) {
    const char *up = cfg_value("NS2_UPSCALER");
    if (!up) return 0;
    if (!std::strcmp(up, "xess")) return 1;
    // When DLSS SR is paired with Intel XeSS-FG, Streamline yields DXGI ownership cleanly;
    // run native UE5 Intel XeSS 2 temporal SR automatically alongside Intel XeSS-FG.
    if (!std::strcmp(up, "dlss") && !vk_dlss_interposing() && vk_xefg_wanted()) return 1;
    return 0;
}

int vk_xess_available(void) {
    XessState &x = X();
    return (x.ok && x.inst_ok && x.dev_ext_ok && x.dev_feat_ok && !x.failed) ? 1 : 0;
}

const char *vk_xess_version_str(void) {
    XessState &x = X();
    return (vk_xess_available() && x.ver_str[0]) ? x.ver_str : "";
}

void vk_xess_pre_instance(const VkExtensionProperties *avail, uint32_t n_avail, const char **ext, uint32_t *n_ext,
                          uint32_t cap, uint32_t api_version) {
    if (!vk_xess_wanted() || !avail || !ext || !n_ext) return;
    XessState &x = X();
    std::lock_guard<std::mutex> lk(x.mu);
    if (!load_locked(x)) return;
    uint32_t n = 0, min_api = 0;
    const char *const *names = nullptr;
    xess_result_t r = x.fn_inst_ext(&n, &names, &min_api);
    if (r != XESS_RESULT_SUCCESS) {
        rt_log("xess: xessVKGetRequiredInstanceExtensions failed (%d: %s)", (int)r, xess_err(r));
        return;
    }
    if (min_api > api_version) {
        rt_log("xess: requires Vulkan %u.%u, instance is %u.%u", VK_API_VERSION_MAJOR(min_api),
               VK_API_VERSION_MINOR(min_api), VK_API_VERSION_MAJOR(api_version), VK_API_VERSION_MINOR(api_version));
        return;
    }
    for (uint32_t i = 0; i < n && names; i++) {
        if (!names[i]) continue;
        bool sup = false, have = false;
        for (uint32_t a = 0; a < n_avail && !sup; a++) sup = !std::strcmp(avail[a].extensionName, names[i]);
        for (uint32_t k = 0; k < *n_ext && !have; k++) have = !std::strcmp(ext[k], names[i]);
        if (!sup) {
            rt_log("xess: missing required instance extension %s", names[i]);
            return;
        }
        if (!have && *n_ext < cap) {
            ext[(*n_ext)++] = names[i];
            rt_log("xess: instance extension %s", names[i]);
        }
    }
    x.inst_ok = true;
}

void vk_xess_pre_device(VkInstance inst, VkPhysicalDevice phys, const VkExtensionProperties *avail, uint32_t n_avail,
                        const char **ext, uint32_t *n_ext, uint32_t cap) {
    if (!vk_xess_wanted() || !inst || !phys || !avail || !ext || !n_ext) return;
    XessState &x = X();
    std::lock_guard<std::mutex> lk(x.mu);
    if (!x.ok || !x.inst_ok) return;
    uint32_t n = 0;
    const char *const *names = nullptr;
    xess_result_t r = x.fn_dev_ext(inst, phys, &n, &names);
    if (r != XESS_RESULT_SUCCESS) {
        rt_log("xess: xessVKGetRequiredDeviceExtensions failed (%d: %s)", (int)r, xess_err(r));
        return;
    }
    for (uint32_t i = 0; i < n && names; i++) {
        if (!names[i]) continue;
        bool sup = false, have = false;
        for (uint32_t a = 0; a < n_avail && !sup; a++) sup = !std::strcmp(avail[a].extensionName, names[i]);
        for (uint32_t k = 0; k < *n_ext && !have; k++) have = !std::strcmp(ext[k], names[i]);
        if (!sup) {
            rt_log("xess: GPU lacks required device extension %s", names[i]);
            return;
        }
        if (!have && *n_ext < cap) {
            ext[(*n_ext)++] = names[i];
            rt_log("xess: device extension %s", names[i]);
        }
    }
    x.dev_ext_ok = true;
}

void vk_xess_device_features(VkInstance inst, VkPhysicalDevice phys, void **first_pnext) {
    if (!vk_xess_wanted() || !inst || !phys || !first_pnext || !*first_pnext) return;
    XessState &x = X();
    std::lock_guard<std::mutex> lk(x.mu);
    if (!x.ok || !x.inst_ok || !x.dev_ext_ok) return;
    void *chain = *first_pnext;
    xess_result_t r = x.fn_dev_feat(inst, phys, &chain);
    if (r != XESS_RESULT_SUCCESS || !chain) {
        rt_log("xess: xessVKGetRequiredDeviceFeatures failed (%d: %s)", (int)r, xess_err(r));
        return;
    }
    bool core[4] = {};
    VkPhysicalDeviceVulkan12Features *v12 = nullptr;
    VkPhysicalDeviceVulkan13Features *v13 = nullptr;
    for (auto *b = (VkBaseOutStructure *)chain; b; b = b->pNext) {
        if (b->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES) core[1] = true;
        if (b->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES && !v12)
            v12 = (VkPhysicalDeviceVulkan12Features *)b;
        if (b->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES && !v13)
            v13 = (VkPhysicalDeviceVulkan13Features *)b;
    }
    core[2] = v12 != nullptr;
    core[3] = v13 != nullptr;
    std::vector<VkStructureType> seen;
    VkBaseOutStructure *prev = nullptr;
    for (auto *b = (VkBaseOutStructure *)chain; b;) {
        VkBaseOutStructure *next = b->pNext;
        bool drop = std::find(seen.begin(), seen.end(), b->sType) != seen.end() || core[promoted_to(b->sType)];
        if (b->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES && v12) {
            const auto *f = (const VkPhysicalDeviceShaderFloat16Int8Features *)b;
            v12->shaderFloat16 |= f->shaderFloat16;
            v12->shaderInt8 |= f->shaderInt8;
        }
        if (b->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES && v13) {
            v13->shaderIntegerDotProduct |=
                ((const VkPhysicalDeviceShaderIntegerDotProductFeatures *)b)->shaderIntegerDotProduct;
        }
        if (drop) {
            if (prev) prev->pNext = next;
            else chain = next;
        } else {
            seen.push_back(b->sType);
            prev = b;
        }
        b = next;
    }
    *first_pnext = chain;
    x.dev_feat_ok = true;
}

void vk_xess_post_device(VkInstance inst, VkPhysicalDevice phys, VkDevice dev) {
    XessState &x = X();
    std::lock_guard<std::mutex> lk(x.mu);
    x.inst = inst;
    x.phys = phys;
    x.dev = dev;
}

void vk_xess_shutdown(VkCtx *c) {
    XessState &x = X();
    std::lock_guard<std::mutex> lk(x.mu);
    for (int v = 1; v >= 0; v--) x.select(v), destroy_ctx_locked(x);
    free_scratch_locked(x, c);
    x.inst = VK_NULL_HANDLE;
    x.phys = VK_NULL_HANDLE;
    x.dev = VK_NULL_HANDLE;
}

int vk_xess_eval_nvn2(VkCommandBuffer cb, const p_eval_dlss *p, uint64_t fence) {
    if (!vk_xess_wanted() || !cb || !p || !p->in_color || !p->out_color || !p->depth || !p->mv) return 0;
    VkCtx *c = vk_ctx();
    if (!c || !c->device) return 0;

    XessState &x = X();
    if (!x.nvn2_ever.exchange(true, std::memory_order_acq_rel)) {
        // Hand permanent context ownership to the replay thread after draining any in-flight present_main CB.
        vk_present_drain();
    }
    std::lock_guard<std::mutex> lk(x.mu);
    if (!x.ok || !x.inst_ok || !x.dev_ext_ok || !x.dev_feat_ok || x.failed) return 0;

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

    uint64_t fidx = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1;
    const int view = eval_dlss_view(p);
    x.select(view);
    if (!view && x.other.ctx && fidx > x.other.last_eval_frame + 120) {   // 3D was turned off
        x.select(1);
        destroy_ctx_locked(x);
        x.select(0);
    }
    if (fidx <= x.last_eval_frame) return 0;

    bool hdr = in_i.format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
               in_i.format == VK_FORMAT_R16G16B16A16_SFLOAT ||
               in_i.format == VK_FORMAT_R32G32B32A32_SFLOAT;
    bool inv_z = vk_exec_depth_is_inverted(dep_i.image) != 0;
    xess_quality_settings_t qual = xess_quality_for_ratio(in_w, in_h, out_w, out_h);
    if (!ensure_ctx_locked_qual(x, out_w, out_h, hdr, inv_z, qual)) return 0;

    auto *ev = static_cast<XessViews *>(std::calloc(1, sizeof(XessViews)));
    if (!ev) return 0;
    ev->dev = c->device;
    VkImageView in_v = make_2d_view(c->device, &in_i, false);
    VkImageView dep_v = make_2d_view(c->device, &dep_i, true);
    VkImageView mv_v = make_2d_view(c->device, &mv_i, false);
    if (in_v) ev->views[ev->n++] = in_v;
    if (dep_v) ev->views[ev->n++] = dep_v;
    if (mv_v) ev->views[ev->n++] = mv_v;

    bool use_scratch = !(out_i.usage & VK_IMAGE_USAGE_STORAGE_BIT);
    VkImage dst_img = out_i.image;
    VkImageView dst_v = VK_NULL_HANDLE;
    if (use_scratch) {
        if (!ensure_scratch_locked(x, c, out_w, out_h, out_i.format)) {
            free_xess_views(ev);
            return 0;
        }
        dst_img = x.scratch_out;
        dst_v = x.scratch_view;
    } else {
        dst_v = make_2d_view(c->device, &out_i, false);
        if (dst_v) ev->views[ev->n++] = dst_v;
    }
    if (!in_v || !dep_v || !mv_v || !dst_v) {
        free_xess_views(ev);
        return 0;
    }

    float mvx = p->mv_scale_x != 0.0f ? p->mv_scale_x : 1.0f;
    float mvy = p->mv_scale_y != 0.0f ? p->mv_scale_y : 1.0f;
    x.fn_vel_scale(x.ctx, mvx, mvy);

    VkImageAspectFlags dep_asp = dep_i.aspect ? dep_i.aspect : VK_IMAGE_ASPECT_DEPTH_BIT;
    constexpr VkAccessFlags2 kAny = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkImageMemoryBarrier2 pre[4] = {
        img_barrier(in_i.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        img_barrier(dep_i.image, dep_asp, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        img_barrier(mv_i.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        img_barrier(dst_img, VK_IMAGE_ASPECT_COLOR_BIT, kAny, kAny,
                    use_scratch ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL),
    };
    VkDependencyInfo pre_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    pre_dep.imageMemoryBarrierCount = 4;
    pre_dep.pImageMemoryBarriers = pre;
    vkCmdPipelineBarrier2(cb, &pre_dep);

    xess_vk_execute_params_t ep{};
    ep.colorTexture = {in_v, in_i.image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, in_i.format, in_i.width, in_i.height};
    ep.velocityTexture = {mv_v, mv_i.image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, mv_i.format, mv_i.width, mv_i.height};
    ep.depthTexture = {dep_v, dep_i.image, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}, dep_i.format, dep_i.width, dep_i.height};
    ep.outputTexture = {dst_v, dst_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, out_i.format,
                        use_scratch ? out_w : out_i.width, use_scratch ? out_h : out_i.height};
    ep.jitterOffsetX = p->jitter_x;
    ep.jitterOffsetY = p->jitter_y;
    ep.exposureScale = p->pre_exposure > 0.0f ? p->pre_exposure : 1.0f;
    ep.resetHistory = (p->history_reset || x.eval_frames == 0) ? 1u : 0u;
    ep.inputWidth = in_w;
    ep.inputHeight = in_h;
    ep.inputColorBase = {p->in_x, p->in_y};
    ep.inputDepthBase = {p->depth_x, p->depth_y};
    ep.inputMotionVectorBase = {p->mv_x, p->mv_y};
    if (!use_scratch) ep.outputColorBase = {p->out_x, p->out_y};

    // Drain async command recorder IMMEDIATELY before Intel XeSS records directly into cb (after pre_dep which
    // vk_rec.h queues onto the recorder thread — two threads must NEVER record into cb concurrently).
    rec_drain();
    xess_result_t r = x.fn_exec(x.ctx, cb, &ep);

    VkImageMemoryBarrier2 post[4] = {
        img_barrier(in_i.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_2_SHADER_READ_BIT, kAny,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
        img_barrier(dep_i.image, dep_asp, VK_ACCESS_2_SHADER_READ_BIT, kAny,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
        img_barrier(mv_i.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_2_SHADER_READ_BIT, kAny,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
        img_barrier(dst_img, VK_IMAGE_ASPECT_COLOR_BIT, kAny, kAny,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL),
    };
    VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    post_dep.imageMemoryBarrierCount = 4;
    post_dep.pImageMemoryBarriers = post;
    vkCmdPipelineBarrier2(cb, &post_dep);

    vk_completion_add(fence, free_xess_views, ev);

    if (r != XESS_RESULT_SUCCESS) {
        static int errs = 0;
        if (errs++ < 5) rt_log("xess: xessVKExecute failed (%d: %s)", (int)r, xess_err(r));
        return 0;
    }

    if (use_scratch) {
        VkImageCopy cp{};
        cp.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.dstOffset = {(int32_t)p->out_x, (int32_t)p->out_y, 0};
        cp.extent = {out_w, out_h, 1};
        vkCmdCopyImage(cb, x.scratch_out, VK_IMAGE_LAYOUT_GENERAL, out_i.image, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.dstAccessMask = kAny;
        VkDependencyInfo md{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        md.memoryBarrierCount = 1;
        md.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cb, &md);
    }

    vk_texture_gpu_written_level(p->out_color, 0);
    x.eval_frames++;
    x.last_eval_frame = fidx;
    x.nvn2_last_frame = fidx;
    if (x.eval_frames == 1 || (x.eval_frames % 600) == 0) {
        rt_log("xess: Intel XeSS %s active (%ux%u -> %ux%u, fmt=%d, dep_fmt=%d, invZ=%d, frames=%llu)", x.ver_str,
               in_w, in_h, out_w, out_h, (int)in_i.format, (int)dep_i.format, (int)inv_z,
               (unsigned long long)x.eval_frames);
    }
    return 1;
}

int vk_xess_nvn2_recent(void) {
    XessState &x = X();
    uint64_t cur = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1;
    return x.nvn2_last_frame > 0 && cur >= x.nvn2_last_frame && (cur - x.nvn2_last_frame) <= 2;
}

int vk_xess_eval_present(VkCommandBuffer cb, VkImage in_img, VkImageView in_v, VkFormat in_fmt, uint32_t in_w,
                         uint32_t in_h, VkImage out_img, VkImageView out_v, VkFormat out_fmt, uint32_t out_w,
                         uint32_t out_h, VkImage dep_img, VkImageView dep_v, VkImage mv_img, VkImageView mv_v,
                         int reset, uint32_t frame_id) {
    if (!vk_xess_wanted() || !cb || !in_img || !in_v || !out_img || !out_v || !dep_img || !dep_v || !mv_img || !mv_v)
        return 0;
    if (in_w < 32 || in_h < 32 || out_w < 32 || out_h < 32) return 0;
    VkCtx *c = vk_ctx();
    if (!c || !c->device) return 0;

    XessState &x = X();
    if (x.nvn2_ever.load(std::memory_order_acquire)) return 0;
    std::lock_guard<std::mutex> lk(x.mu);
    if (!x.ok || !x.inst_ok || !x.dev_ext_ok || !x.dev_feat_ok || x.failed) return 0;

    uint64_t fidx = frame_id ? (uint64_t)frame_id : (__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1);
    if (fidx <= x.last_eval_frame) fidx = x.last_eval_frame + 1;

    bool hdr = (in_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || in_fmt == VK_FORMAT_R16G16B16A16_SFLOAT);
    xess_quality_settings_t qual = xess_quality_for_ratio(in_w, in_h, out_w, out_h);
    if (!ensure_ctx_locked_qual(x, out_w, out_h, hdr, true, qual)) return 0;

    x.fn_vel_scale(x.ctx, 1.0f, 1.0f);

    constexpr VkAccessFlags2 kAny = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkImageMemoryBarrier2 pre[4] = {
        img_barrier(in_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        img_barrier(dep_img, VK_IMAGE_ASPECT_DEPTH_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        img_barrier(mv_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        img_barrier(out_img, VK_IMAGE_ASPECT_COLOR_BIT, kAny, kAny,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL),
    };
    VkDependencyInfo pre_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    pre_dep.imageMemoryBarrierCount = 4;
    pre_dep.pImageMemoryBarriers = pre;
    vkCmdPipelineBarrier2(cb, &pre_dep);

    xess_vk_execute_params_t ep{};
    ep.colorTexture = {in_v, in_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, in_fmt, in_w, in_h};
    ep.velocityTexture = {mv_v, mv_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, VK_FORMAT_R16G16_SFLOAT, in_w, in_h};
    ep.depthTexture = {dep_v, dep_img, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}, VK_FORMAT_D32_SFLOAT, in_w, in_h};
    ep.outputTexture = {out_v, out_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, out_fmt, out_w, out_h};
    ep.jitterOffsetX = 0.0f;
    ep.jitterOffsetY = 0.0f;
    ep.exposureScale = 1.0f;
    ep.resetHistory = (reset || x.eval_frames == 0) ? 1u : 0u;
    ep.inputWidth = in_w;
    ep.inputHeight = in_h;

    xess_result_t r = x.fn_exec(x.ctx, cb, &ep);

    VkImageMemoryBarrier2 post[4] = {
        img_barrier(in_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_2_SHADER_READ_BIT, kAny,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
        img_barrier(dep_img, VK_IMAGE_ASPECT_DEPTH_BIT, VK_ACCESS_2_SHADER_READ_BIT, kAny,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
        img_barrier(mv_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_2_SHADER_READ_BIT, kAny,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
        img_barrier(out_img, VK_IMAGE_ASPECT_COLOR_BIT, kAny, kAny,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL),
    };
    VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    post_dep.imageMemoryBarrierCount = 4;
    post_dep.pImageMemoryBarriers = post;
    vkCmdPipelineBarrier2(cb, &post_dep);

    if (r != XESS_RESULT_SUCCESS) {
        static int errs = 0;
        if (errs++ < 5) rt_log("xess: present xessVKExecute failed (%d: %s)", (int)r, xess_err(r));
        return 0;
    }

    x.eval_frames++;
    x.last_eval_frame = fidx;
    if (x.eval_frames == 1 || (x.eval_frames % 600) == 0) {
        rt_log("xess: Intel XeSS %s active (present-stage %ux%u -> %ux%u, frames=%llu)", x.ver_str,
               in_w, in_h, out_w, out_h, (unsigned long long)x.eval_frames);
    }
    return 1;
}

}  // extern "C"

#else  // Non-Windows: Intel publishes no Linux XeSS binary

extern "C" {
int vk_xess_wanted(void) { return 0; }
int vk_xess_available(void) { return 0; }
const char *vk_xess_version_str(void) { return ""; }
void vk_xess_pre_instance(const VkExtensionProperties *a, uint32_t na, const char **e, uint32_t *ne, uint32_t c, uint32_t v) {
    (void)a; (void)na; (void)e; (void)ne; (void)c; (void)v;
}
void vk_xess_pre_device(VkInstance i, VkPhysicalDevice p, const VkExtensionProperties *a, uint32_t na, const char **e,
                        uint32_t *ne, uint32_t c) {
    (void)i; (void)p; (void)a; (void)na; (void)e; (void)ne; (void)c;
}
void vk_xess_device_features(VkInstance i, VkPhysicalDevice p, void **f) { (void)i; (void)p; (void)f; }
void vk_xess_post_device(VkInstance i, VkPhysicalDevice p, VkDevice d) { (void)i; (void)p; (void)d; }
void vk_xess_shutdown(VkCtx *c) { (void)c; }
int vk_xess_eval_nvn2(VkCommandBuffer cb, const p_eval_dlss *p, uint64_t f) { (void)cb; (void)p; (void)f; return 0; }
int vk_xess_nvn2_recent(void) { return 0; }
int vk_xess_eval_present(VkCommandBuffer cb, VkImage ii, VkImageView iv, VkFormat ifmt, uint32_t iw, uint32_t ih,
                         VkImage oi, VkImageView ov, VkFormat ofmt, uint32_t ow, uint32_t oh, VkImage di,
                         VkImageView dv, VkImage mi, VkImageView mv, int r, uint32_t fid) {
    (void)cb; (void)ii; (void)iv; (void)ifmt; (void)iw; (void)ih; (void)oi; (void)ov; (void)ofmt; (void)ow; (void)oh;
    (void)di; (void)dv; (void)mi; (void)mv; (void)r; (void)fid;
    return 0;
}
}

#endif
