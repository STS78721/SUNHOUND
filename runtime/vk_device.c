// Vulkan instance, physical device choice, logical device, VMA, timeline semaphore and the validation messenger.
// Ported from LAS Recomp, runtime/nvn/vulkan/device.c:33-330
// (https://github.com/peiikai/LASRecomp @ da35b83a9611d046a9a681aae668d7085954d37f, MIT, Copyright (c) 2026 Peiikai),
// without SDL. The VMA implementation is runtime/vk_vma.cpp (VMA is C++ only).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cfg.h"
#include "game_profile.h"
#include "host.h"
#include "vk.h"
#include "vk_dlss.h"
#include "vk_dlssnr.h"
#include "vk_framewarp.h"
#include "vk_fsr4.h"
#include "vk_fsr_fg.h"
#include "vk_temporal.h"
#include "vk_xefg.h"
#include "vk_xess.h"
#include "platform/platform.h"
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <vulkan/vulkan_win32.h>
#endif

static VkCtx g_vk;
static int g_ready;
static PlatMutex g_lock = PLAT_MUTEX_INIT;

static VKAPI_ATTR VkBool32 VKAPI_CALL debug_cb(VkDebugUtilsMessageSeverityFlagBitsEXT sev, VkDebugUtilsMessageTypeFlagsEXT type,
                                               const VkDebugUtilsMessengerCallbackDataEXT *d, void *user) {
    (void)type, (void)user;
    int err = (sev & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0;
    if (err) plat_inc32(&g_vk.validation_errors);
    static volatile int32_t logged;
    if (plat_inc32(&logged) <= 500) rt_log("vk validation %s: %s", err ? "error" : "warning", d->pMessage);
    return VK_FALSE;
}

static int has_ext(const VkExtensionProperties *e, uint32_t n, const char *name) {
    for (uint32_t i = 0; i < n; i++) if (!strcmp(e[i].extensionName, name)) return 1;
    return 0;
}

static int layer_present(const char *name) {
    uint32_t n = 0;
    vkEnumerateInstanceLayerProperties(&n, NULL);
    VkLayerProperties *l = calloc(n ? n : 1, sizeof *l);
    vkEnumerateInstanceLayerProperties(&n, l);
    int found = 0;
    for (uint32_t i = 0; i < n; i++) if (!strcmp(l[i].layerName, name)) found = 1;
    free(l);
    return found;
}

// Mesa's drivers (RADV on Linux and the Steam Deck) keep a shader cache of their own beside our pipeline cache, by
// default in ~/.cache and up to 1 GB: about 35 MB in a minute of the title screen. A Deck's /home is small and the game
// usually sits on the SD card, so unless MESA_SHADER_CACHE_DIR names a folder, it goes to mesa-cache beside the exe.
static void mesa_cache_beside_exe(void) {
    char dir[PLAT_PATH_MAX * 2];
    if (plat_getenv("MESA_SHADER_CACHE_DIR", dir, sizeof dir)) return;
    int len = plat_exe_path(dir, sizeof dir - 16);
    char *cut = len ? plat_last_sep(dir) : NULL;
    if (!cut) return;
    strcpy(cut + 1, "mesa-cache");
    plat_setenv("MESA_SHADER_CACHE_DIR", dir);
}

static int create_instance(void) {
    mesa_cache_beside_exe();
    const char *ext[48];
    uint32_t n_ext = (uint32_t)gfx_window_vk_extensions(ext, 16);
    uint32_t ni = 0;
    vkEnumerateInstanceExtensionProperties(NULL, &ni, NULL);
    VkExtensionProperties *ip = calloc(ni ? ni : 1, sizeof *ip);
    if (ip) vkEnumerateInstanceExtensionProperties(NULL, &ni, ip);
    uint32_t inst_ver = VK_API_VERSION_1_3;
    const char *vk14_env = cfg_get("TOTK_VK14");
    int allow_vk14 = !vk14_env || !*vk14_env || atoi(vk14_env) != 0;
    if (allow_vk14) {
        PFN_vkEnumerateInstanceVersion enum_ver =
            (PFN_vkEnumerateInstanceVersion)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion");
        uint32_t loader_ver = VK_API_VERSION_1_3;
        if (enum_ver && enum_ver(&loader_ver) == VK_SUCCESS && loader_ver >= VK_API_VERSION_1_4)
            inst_ver = VK_API_VERSION_1_4;
    }
    // HDR10 surface formats are only listed with this one (gfx_present.c)
    if (ip && has_ext(ip, ni, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME))
        ext[n_ext++] = VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME;
    vk_dlss_pre_instance(ip, ni, ext, &n_ext, 46);
    vk_xess_pre_instance(ip, ni, ext, &n_ext, 46, inst_ver);
#ifdef _WIN32
    if (ip && has_ext(ip, ni, VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME)) {
        int have = 0;
        for (uint32_t k = 0; k < n_ext; k++)
            if (!strcmp(ext[k], VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME)) have = 1;
        if (!have && n_ext < 46) {
            ext[n_ext++] = VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME;
            g_vk.has_get_surface_caps2 = 1;
        } else if (have) {
            g_vk.has_get_surface_caps2 = 1;
        }
    }
#endif
    const char *layers[] = {"VK_LAYER_KHRONOS_validation"};
    int validate = cfg_bool("TOTK_VK_VALIDATION");
    if (validate && !layer_present(layers[0])) {
        rt_log("vk: TOTK_VK_VALIDATION set but %s is not installed; continuing without", layers[0]);
        validate = 0;
    }
    // The checkpoints also want debug utils, for the device address binding messenger (vk_crumbs.c).
    int utils = validate;
    const char *ck = cfg_get("TOTK_GPU_CHECKPOINTS");
    if (!utils && ck && !strcmp(ck, "1") && ip)
        utils = has_ext(ip, ni, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    free(ip);
    if (utils) ext[n_ext++] = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
    g_vk.debug_utils = utils;
    g_vk.api_version = inst_ver;
    const char *app_name = game_profile()->display_name;
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                             .pApplicationName = (app_name && *app_name) ? app_name : "Universal NS2-to-PC",
                             .pEngineName = "Universal NS2-to-PC", .apiVersion = inst_ver};
    VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
                               .enabledExtensionCount = n_ext, .ppEnabledExtensionNames = ext,
                               .enabledLayerCount = validate ? 1 : 0, .ppEnabledLayerNames = layers};
    rdoc_init();
    VkResult r = vkCreateInstance(&ci, NULL, &g_vk.instance);
    if (r != VK_SUCCESS) {
        rt_log("vk: vkCreateInstance failed (%d); is a Vulkan 1.3 driver installed?", (int)r);
        vk_dlss_abort_pre_device();
        return 0;
    }
    g_vk.validation = validate;
    if (validate) {
        PFN_vkCreateDebugUtilsMessengerEXT f =
            (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(g_vk.instance, "vkCreateDebugUtilsMessengerEXT");
        VkDebugUtilsMessengerCreateInfoEXT mi = {
            .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
            .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
            .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
            .pfnUserCallback = debug_cb};
        if (f) f(g_vk.instance, &mi, NULL, &g_vk.messenger);
    }
    return 1;
}

static const char *const k_required_ext[] = {
    VK_KHR_SWAPCHAIN_EXTENSION_NAME, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME, VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME,
    VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME};

// Name of the first missing required extension, or NULL.
static const char *missing_required(VkPhysicalDevice pd) {
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(pd, NULL, &n, NULL);
    VkExtensionProperties *e = calloc(n ? n : 1, sizeof *e);
    vkEnumerateDeviceExtensionProperties(pd, NULL, &n, e);
    const char *miss = NULL;
    for (size_t i = 0; i < sizeof k_required_ext / sizeof *k_required_ext && !miss; i++)
        if (!has_ext(e, n, k_required_ext[i])) miss = k_required_ext[i];
    free(e);
    return miss;
}

// Graphics+compute family that can present to the window.
static uint32_t find_gfx_family(VkPhysicalDevice pd, const VkQueueFamilyProperties *qp, uint32_t nq) {
    for (uint32_t i = 0; i < nq; i++)
        if ((qp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) &&
            gfx_window_vk_presentable(g_vk.instance, pd, i))
            return i;
    return UINT32_MAX;
}

static int name_has(const char *s, const char *sub) {
    for (size_t n = strlen(sub); *s; s++)
        if (!strncasecmp(s, sub, n)) return 1;
    return 0;
}

// Video memory of the GPU the game will most likely run on, before the renderer exists: the one TOTK_GPU_NAME or
// TOTK_GPU_INDEX picks, else the largest of the discrete GPUs. 0 when there is none. An instance of its own answers it.
uint64_t vk_vram_bytes_early(void) {
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_1};
    VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkInstance inst;
    if (vkCreateInstance(&ci, NULL, &inst) != VK_SUCCESS) return 0;
    VkPhysicalDevice pd[16];
    uint32_t n = 16;
    if (vkEnumeratePhysicalDevices(inst, &n, pd) < 0) n = 0;   // VK_INCOMPLETE keeps the first 16
    const char *e = cfg_get("TOTK_GPU_INDEX"), *name = cfg_get("TOTK_GPU_NAME");
    int want = e && *e ? atoi(e) : -1;
    int has_name = name && *name && strcasecmp(name, "auto") != 0;
    uint64_t best = 0;
    for (int pass = 0; pass < 2 && !best; pass++) {
        for (uint32_t i = 0; i < n; i++) {
            VkPhysicalDeviceProperties p;
            VkPhysicalDeviceMemoryProperties m;
            vkGetPhysicalDeviceProperties(pd[i], &p);
            if (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) continue;
            if (pass == 0) {
                if (has_name) {
                    if (!name_has(p.deviceName, name)) continue;
                } else if (want >= 0 && (int)i != want) {
                    continue;
                }
            }
            vkGetPhysicalDeviceMemoryProperties(pd[i], &m);
            for (uint32_t h = 0; h < m.memoryHeapCount; h++)
                if ((m.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && m.memoryHeaps[h].size > best)
                    best = m.memoryHeaps[h].size;
        }
    }
    vkDestroyInstance(inst, NULL);
    return best;
}

// First discrete GPU with Vulkan 1.3, the required extensions and a graphics+present queue; TOTK_GPU_NAME
// (case-insensitive substring, prioritized over a stale index across launcher/Lutris GPU reordering) or
// TOTK_GPU_INDEX overrides, with clean fallback to the best usable GPU when a saved override no longer matches.
static int pick_device(void) {
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(g_vk.instance, &n, NULL);
    if (!n) { rt_log("vk: no Vulkan device"); return 0; }
    VkPhysicalDevice *pd = calloc(n, sizeof *pd);
    vkEnumeratePhysicalDevices(g_vk.instance, &n, pd);
    const char *e = cfg_get("TOTK_GPU_INDEX");   // no fixed default: the best device when unset
    int want = e && *e ? atoi(e) : -1;
    const char *name = cfg_get("TOTK_GPU_NAME");
    int has_name = name && *name && strcasecmp(name, "auto") != 0;
    int best = -1, best_score = -1;
    VkPhysicalDeviceProperties best_p = {0};
    int auto_best = -1, auto_score = -1;
    VkPhysicalDeviceProperties auto_p = {0};
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pd[i], &p);
        rt_log("vk: gpu %u: %s (type %d, api %u.%u.%u)", i, p.deviceName, (int)p.deviceType, VK_API_VERSION_MAJOR(p.apiVersion),
               VK_API_VERSION_MINOR(p.apiVersion), VK_API_VERSION_PATCH(p.apiVersion));
        if (p.apiVersion < VK_API_VERSION_1_3) { rt_log("vk: gpu %u skipped: Vulkan below 1.3", i); continue; }
        const char *miss = missing_required(pd[i]);
        if (miss) { rt_log("vk: gpu %u skipped: missing extension %s", i, miss); continue; }
        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd[i], &nq, NULL);
        VkQueueFamilyProperties *qp = calloc(nq ? nq : 1, sizeof *qp);
        vkGetPhysicalDeviceQueueFamilyProperties(pd[i], &nq, qp);
        uint32_t fam = find_gfx_family(pd[i], qp, nq);
        free(qp);
        if (fam == UINT32_MAX) { rt_log("vk: gpu %u skipped: no graphics+compute+present queue family", i); continue; }
        int base_score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3
                       : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2 : 1;
        // Track the best automatic fallback candidate across all usable GPUs.
        int auto_dup = auto_best >= 0 && base_score == auto_score && p.vendorID == auto_p.vendorID &&
                       p.deviceID == auto_p.deviceID;
        if (base_score > auto_score || (auto_dup && p.driverVersion > auto_p.driverVersion)) {
            auto_score = base_score; auto_best = (int)i; auto_p = p;
        }
        // Apply explicit user filter: gpu_name takes priority over gpu_index so changing Vulkan enumeration order
        // (e.g. direct launch vs Lutris/PRIME) still selects the named GPU instead of failing startup.
        if (has_name) {
            if (!name_has(p.deviceName, name)) continue;
        } else if (want >= 0 && (int)i != want) {
            continue;
        }
        int score = base_score;
        if (has_name) score += 200 + ((int)i == want ? 10 : 0);
        else if ((int)i == want) score += 100;
        // The loader lists the same GPU twice when an old driver's ICD json is left behind, and the old driver can come
        // first. On a tie in score between entries with the same vendor and device ID, the newer driverVersion wins.
        // Follows ocarina-recomp runtime/vk_device.c (Hookshot, ef4c2b0), at 14566bd, GPL-3.0.
        int dup = best >= 0 && score == best_score && p.vendorID == best_p.vendorID && p.deviceID == best_p.deviceID;
        if (dup) rt_log("vk: gpu %u and gpu %d are the same GPU (leftover driver); keeping the newer driver",
                        i, best);
        if (score > best_score || (dup && p.driverVersion > best_p.driverVersion)) {
            best_score = score; best = (int)i; best_p = p;
        }
    }
    if (best < 0 && auto_best >= 0) {
        if (has_name)
            rt_log("vk: no usable gpu matches TOTK_GPU_NAME=%s; falling back to gpu %d (%s)", name, auto_best, auto_p.deviceName);
        else if (want >= 0)
            rt_log("vk: TOTK_GPU_INDEX=%d is not usable; falling back to gpu %d (%s)", want, auto_best, auto_p.deviceName);
        best = auto_best;
    }
    if (best < 0) {
        if (has_name) rt_log("vk: no usable gpu matches TOTK_GPU_NAME=%s (see above)", name);
        else if (want >= 0) rt_log("vk: TOTK_GPU_INDEX=%d is not usable (see above)", want);
        else rt_log("vk: no device with Vulkan 1.3 and the required extensions (see above)");
        free(pd);
        return 0;
    }
    if (has_name && want >= 0 && best != want) {
        rt_log("vk: gpu_name=\"%s\" matched gpu %d (overriding stale gpu_index=%d)", name, best, want);
    }
    g_vk.phys = pd[best];
    g_vk.device_index = best;
    free(pd);
    vkGetPhysicalDeviceProperties(g_vk.phys, &g_vk.props);
    vkGetPhysicalDeviceMemoryProperties(g_vk.phys, &g_vk.mem_props);
    {
        VkPhysicalDeviceIDProperties idp = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 idp2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &idp};
        vkGetPhysicalDeviceProperties2(g_vk.phys, &idp2);
        if (idp.deviceLUIDValid) {
            memcpy(g_vk.device_luid, idp.deviceLUID, sizeof g_vk.device_luid);
            g_vk.device_luid_valid = 1;
        }
        uint64_t best_vram_mib = 0;
        for (uint32_t h = 0; h < g_vk.mem_props.memoryHeapCount && h < VK_MAX_MEMORY_HEAPS; h++) {
            if (g_vk.mem_props.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                uint64_t mib = g_vk.mem_props.memoryHeaps[h].size >> 20;
                if (mib > best_vram_mib) best_vram_mib = mib;
            }
        }
        g_vk.device_local_mib = best_vram_mib;
    }
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(g_vk.phys, &nq, NULL);
    VkQueueFamilyProperties *qp = calloc(nq ? nq : 1, sizeof *qp);
    vkGetPhysicalDeviceQueueFamilyProperties(g_vk.phys, &nq, qp);
    g_vk.gfx_family = find_gfx_family(g_vk.phys, qp, nq);
    g_vk.xfer_family = g_vk.gfx_family;
    g_vk.compute_family = g_vk.gfx_family;
    g_vk.present_family = g_vk.gfx_family;
    g_vk.acquire_family = g_vk.gfx_family;
    for (uint32_t i = 0; i < nq; i++)   // a family that does transfer only (async DMA engine)
        if ((qp[i].queueFlags & VK_QUEUE_TRANSFER_BIT) && !(qp[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) {
            g_vk.xfer_family = i;
            break;
        }
    for (uint32_t i = 0; i < nq; i++)   // a dedicated compute family (async compute engine)
        if ((qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            g_vk.compute_family = i;
            break;
        }
    free(qp);
    g_vk.gpu_is_nvidia = g_vk.props.vendorID == 0x10de;
    // Pascal (GP10x: 0x15f0..0x1d80, e.g. GTX 1070 Ti 0x1b82) and Maxwell (GM20x: 0x1340..0x17ff) lack Turing+'s
    // UR0..UR63 uniform register file (SM 7.5+ starts at deviceID 0x1e00), so >256-thread lifted UE5 compute shaders
    // can exceed the 65,536-register CTA budget and fault Pascal hardware (Xid 13 SKEDCHECK19_CTA_REGISTER_CONSUMPTION).
    g_vk.gpu_is_nvidia_pre_turing = g_vk.gpu_is_nvidia && g_vk.props.deviceID < 0x1e00;
    {
        const char *pg = cfg_get("TOTK_PASCAL_CTA_GUARD");
        g_vk.pascal_cta_guard = (pg && *pg) ? (atoi(pg) != 0) : g_vk.gpu_is_nvidia_pre_turing;
    }
    g_vk.gpu_is_rtx50 = g_vk.gpu_is_nvidia &&
                        (strstr(g_vk.props.deviceName, "RTX 50") != NULL || g_vk.props.deviceID >= 0x2b00);
    g_vk.gpu_is_rtx40_plus = g_vk.gpu_is_rtx50 ||
                             (g_vk.gpu_is_nvidia &&
                              (strstr(g_vk.props.deviceName, "RTX 40") != NULL || g_vk.props.deviceID >= 0x2600));
    g_vk.gpu_is_rx9000 = g_vk.props.vendorID == 0x1002 &&
                         (strstr(g_vk.props.deviceName, "RX 90") != NULL || strstr(g_vk.props.deviceName, "RX90") != NULL);
    g_vk.gpu_is_intel = g_vk.props.vendorID == 0x8086;
    g_vk.gpu_is_intel_arc = g_vk.gpu_is_intel &&
                            (strstr(g_vk.props.deviceName, "Arc") != NULL ||
                             strstr(g_vk.props.deviceName, "ARC") != NULL ||
                             strstr(g_vk.props.deviceName, "Battlemage") != NULL ||
                             strstr(g_vk.props.deviceName, "Alchemist") != NULL);
    rt_log("vk: using gpu %d: %s (vram=%llu MiB, nvidia=%d, rtx40+=%d, rtx50=%d, rx9000=%d, intel=%d, intel_arc=%d)", best,
           g_vk.props.deviceName, (unsigned long long)g_vk.device_local_mib, g_vk.gpu_is_nvidia, g_vk.gpu_is_rtx40_plus,
           g_vk.gpu_is_rtx50, g_vk.gpu_is_rx9000, g_vk.gpu_is_intel, g_vk.gpu_is_intel_arc);
    vk_mem_class_log(&g_vk.props, &g_vk.mem_props);
    return 1;
}

typedef struct {
    VkPhysicalDeviceFeatures2 f2;
    VkPhysicalDeviceVulkan11Features f11;
    VkPhysicalDeviceVulkan12Features f12;
    VkPhysicalDeviceVulkan13Features f13;
    VkPhysicalDeviceVulkan14Features f14;
    VkPhysicalDeviceDepthClipControlFeaturesEXT clip;
    VkPhysicalDeviceCustomBorderColorFeaturesEXT cbc;
    VkPhysicalDeviceExtendedDynamicStateFeaturesEXT eds;
    VkPhysicalDeviceExtendedDynamicState2FeaturesEXT eds2;
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3;
    VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT vids;
    VkPhysicalDeviceConditionalRenderingFeaturesEXT cond;
    VkPhysicalDeviceTransformFeedbackFeaturesEXT xfb;
    VkPhysicalDeviceProvokingVertexFeaturesEXT pv;
    VkPhysicalDeviceRobustness2FeaturesEXT rob2;
    VkPhysicalDeviceFaultFeaturesEXT fault;
    VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT fsi;
    VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT gpl;
    VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT fbl;
    VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR lr;
    VkPhysicalDevicePresentIdFeaturesKHR pid;
    VkPhysicalDeviceAddressBindingReportFeaturesEXT abr;
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pei;
    VkPhysicalDeviceImageCompressionControlFeaturesEXT icc;
    VkPhysicalDeviceDepthBiasControlFeaturesEXT dbc;
#ifdef VK_KHR_compute_shader_derivatives
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR csd;
#endif
#ifdef VK_KHR_cooperative_matrix
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop;
#endif
#ifdef VK_AMD_device_coherent_memory
    VkPhysicalDeviceCoherentMemoryFeaturesAMD amd_coh;
#endif
} FeatureChain;

static int create_device(void) {
    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(g_vk.phys, NULL, &ne, NULL);
    VkExtensionProperties *ep = calloc(ne ? ne : 1, sizeof *ep);
    vkEnumerateDeviceExtensionProperties(g_vk.phys, NULL, &ne, ep);
    const char *ext[96];
    uint32_t n_ext = 0;
    for (size_t i = 0; i < sizeof k_required_ext / sizeof *k_required_ext; i++) ext[n_ext++] = k_required_ext[i];

    FeatureChain *c = calloc(1, sizeof *c);
    void **tail = &c->f2.pNext;
#define CHAIN(member, stype) do { c->member.sType = stype; *tail = &c->member; tail = &c->member.pNext; } while (0)
    int use_vk14 = g_vk.api_version >= VK_API_VERSION_1_4 && g_vk.props.apiVersion >= VK_API_VERSION_1_4;
    if (!use_vk14) g_vk.api_version = VK_API_VERSION_1_3;
    c->f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    CHAIN(f11, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
    CHAIN(f12, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
    CHAIN(f13, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
    if (use_vk14) CHAIN(f14, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES);
    CHAIN(clip, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT);
#define OPTIONAL_EXT(flag, name, member, stype) do { \
        if (has_ext(ep, ne, name)) { g_vk.flag = 1; ext[n_ext++] = name; CHAIN(member, stype); } } while (0)
    OPTIONAL_EXT(has_custom_border_color, VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME, cbc, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT);
    OPTIONAL_EXT(has_eds, VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME, eds, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT);
    OPTIONAL_EXT(has_eds2, VK_EXT_EXTENDED_DYNAMIC_STATE_2_EXTENSION_NAME, eds2, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT);
    OPTIONAL_EXT(has_eds3, VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME, eds3, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT);
    OPTIONAL_EXT(has_vertex_input_dynamic_state, VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME, vids, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT);
    OPTIONAL_EXT(has_conditional_rendering, VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME, cond, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT);
    OPTIONAL_EXT(has_transform_feedback, VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME, xfb, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT);
    OPTIONAL_EXT(has_provoking_vertex, VK_EXT_PROVOKING_VERTEX_EXTENSION_NAME, pv, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT);
    OPTIONAL_EXT(has_robustness2, VK_EXT_ROBUSTNESS_2_EXTENSION_NAME, rob2, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT);
    OPTIONAL_EXT(has_device_fault, VK_EXT_DEVICE_FAULT_EXTENSION_NAME, fault, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT);
    // Ryujinx's SPIR-V declares fragment shader interlock whenever the host reports it (vk_pipeline.c spirv_fixup).
    OPTIONAL_EXT(has_fragment_shader_interlock, VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME, fsi,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT);
    // Without this, a depth image's compression metadata is stored past the NVN allocation. Binding that image
    // scribbles the next texture (blue court, blocked grass); refusing the bind leaves the depth private so every
    // other view of that storage samples empty.
    OPTIONAL_EXT(has_image_compression_control, VK_EXT_IMAGE_COMPRESSION_CONTROL_EXTENSION_NAME, icc,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT);
    // Orchid SetDepthBias2 FORCE_UNORM: Maxwell polygon-offset units are depth-format dependent. Re-enabled without
    // the f147c11 provisional OQ seed / D24→D32F rescale that washed the court; verify washout gate after side link.
    OPTIONAL_EXT(has_depth_bias_control, VK_EXT_DEPTH_BIAS_CONTROL_EXTENSION_NAME, dbc,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT);
    // Feedback loops (vk.h VkCtx.feedback): the layout, and barriers inside dynamic rendering
    int has_fbl = 0, has_lr = 0;
    if (has_ext(ep, ne, VK_EXT_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_EXTENSION_NAME) &&
        (use_vk14 || has_ext(ep, ne, VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME))) {
        has_fbl = has_lr = 1;
        ext[n_ext++] = VK_EXT_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_EXTENSION_NAME;
        CHAIN(fbl, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT);
        if (!use_vk14) {
            ext[n_ext++] = VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME;
            CHAIN(lr, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR);
        }
    }
    if (has_ext(ep, ne, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) { g_vk.has_memory_budget = 1; ext[n_ext++] = VK_EXT_MEMORY_BUDGET_EXTENSION_NAME; }
    if (has_ext(ep, ne, VK_EXT_HDR_METADATA_EXTENSION_NAME)) { g_vk.has_hdr_metadata = 1; ext[n_ext++] = VK_EXT_HDR_METADATA_EXTENSION_NAME; }
    // GPU breadcrumbs for a lost device (vk_crumbs.c): AMD's drivers and RADV report it.
    if (has_ext(ep, ne, VK_AMD_BUFFER_MARKER_EXTENSION_NAME)) { g_vk.has_buffer_marker = 1; ext[n_ext++] = VK_AMD_BUFFER_MARKER_EXTENSION_NAME; }
    if (has_ext(ep, ne, VK_KHR_PRESENT_ID_EXTENSION_NAME) && has_ext(ep, ne, "VK_NV_low_latency2")) {
        g_vk.has_nv_reflex = 1;
        ext[n_ext++] = VK_KHR_PRESENT_ID_EXTENSION_NAME;
        ext[n_ext++] = "VK_NV_low_latency2";
        CHAIN(pid, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR);
    }
    if (has_ext(ep, ne, "VK_AMD_anti_lag")) {
        g_vk.has_amd_antilag = 1;
        ext[n_ext++] = "VK_AMD_anti_lag";
    }
#ifdef _WIN32
    if (has_ext(ep, ne, "VK_KHR_external_memory_win32")) {
        g_vk.has_ext_mem_win32 = 1;
        ext[n_ext++] = "VK_KHR_external_memory_win32";
    }
    if (has_ext(ep, ne, "VK_KHR_external_semaphore_win32")) {
        g_vk.has_ext_sem_win32 = 1;
        ext[n_ext++] = "VK_KHR_external_semaphore_win32";
    }
#endif
#ifdef VK_KHR_compute_shader_derivatives
    if (has_ext(ep, ne, "VK_KHR_compute_shader_derivatives")) {
        ext[n_ext++] = "VK_KHR_compute_shader_derivatives";
        CHAIN(csd, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR);
    } else if (has_ext(ep, ne, "VK_NV_compute_shader_derivatives")) {
        ext[n_ext++] = "VK_NV_compute_shader_derivatives";
        CHAIN(csd, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_NV);
    }
#endif
#ifdef VK_KHR_cooperative_matrix
    if (has_ext(ep, ne, "VK_KHR_cooperative_matrix")) {
        ext[n_ext++] = "VK_KHR_cooperative_matrix";
        CHAIN(coop, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR);
    }
#endif
#ifdef VK_AMD_device_coherent_memory
    if (has_ext(ep, ne, "VK_AMD_device_coherent_memory")) {
        ext[n_ext++] = "VK_AMD_device_coherent_memory";
        CHAIN(amd_coh, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD);
    }
#endif
#ifdef _WIN32
    if (g_vk.has_get_surface_caps2 && has_ext(ep, ne, VK_EXT_FULL_SCREEN_EXCLUSIVE_EXTENSION_NAME)) {
        g_vk.has_full_screen_exclusive = 1;
        ext[n_ext++] = VK_EXT_FULL_SCREEN_EXCLUSIVE_EXTENSION_NAME;
    }
#endif
    // NVIDIA's counterpart, opt-in because every pipeline bind then carries a checkpoint command.
    {
        const char *e = cfg_get("TOTK_GPU_CHECKPOINTS");
        if (e && !strcmp(e, "1") && has_ext(ep, ne, VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME)) {
            g_vk.has_nv_checkpoints = 1;
            ext[n_ext++] = VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME;
            // Which VAs the driver maps and unmaps, to name the memory a fault address falls in (vk_crumbs.c).
            if (g_vk.debug_utils && has_ext(ep, ne, VK_EXT_DEVICE_ADDRESS_BINDING_REPORT_EXTENSION_NAME)) {
                g_vk.has_address_binding_report = 1;
                ext[n_ext++] = VK_EXT_DEVICE_ADDRESS_BINDING_REPORT_EXTENSION_NAME;
                CHAIN(abr, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ADDRESS_BINDING_REPORT_FEATURES_EXT);
            }
            // The driver's compiled code size and ISA per pipeline, to map a faulting shader binary to our stages.
            OPTIONAL_EXT(has_pipeline_exec_info, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME, pei,
                         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR);
        }
        // Also enable VK_KHR_pipeline_executable_properties on Pascal/pre-Turing NVIDIA (or TOTK_PASCAL_CTA_GUARD=1)
        // so compute_create() can inspect exact driver Register Count on >256-thread compute shaders before dispatch.
        if (!g_vk.has_pipeline_exec_info && g_vk.pascal_cta_guard) {
            OPTIONAL_EXT(has_pipeline_exec_info, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME, pei,
                         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR);
        }
    }
    // Graphics pipeline library: chained last so it can be dropped again when vk_caps_gpl declines it.
    void **gpl_link = NULL;
    if (has_ext(ep, ne, VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME) && has_ext(ep, ne, VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME)) {
        ext[n_ext++] = VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME;
        ext[n_ext++] = VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME;
        gpl_link = tail;
        CHAIN(gpl, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT);
    }

    // The driver fills the chain with what it supports; the same chain then enables all of it (robustBufferAccess
    // stays on: guest shaders index constant buffers freely and out-of-range reads must stay harmless).
    vkGetPhysicalDeviceFeatures2(g_vk.phys, &c->f2);
    vk_caps_driver(g_vk.phys);
    vk_caps_features(&c->f2.features);
    c->f2.features.robustBufferAccess = VK_TRUE;
    if (g_vk.has_robustness2) {
        c->rob2.robustBufferAccess2 = VK_TRUE;
        c->rob2.nullDescriptor = VK_TRUE;
    }
    if (gpl_link) {
        VkPhysicalDeviceGraphicsPipelineLibraryPropertiesEXT gp = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &gp};
        vkGetPhysicalDeviceProperties2(g_vk.phys, &p2);
        if (!vk_caps_gpl(&c->gpl, &gp)) { *gpl_link = NULL; n_ext -= 2; }
    }
    const VkPhysicalDeviceFeatures *h = &c->f2.features;
    const char *miss = NULL;
    if (!c->f12.timelineSemaphore) miss = "timelineSemaphore";
    else if (!c->f13.dynamicRendering) miss = "dynamicRendering";
    else if (!c->f13.synchronization2) miss = "synchronization2";
    else if (!h->shaderStorageImageWriteWithoutFormat) miss = "shaderStorageImageWriteWithoutFormat";
    else if (!c->clip.depthClipControl) miss = "depthClipControl";
    else if (!h->shaderInt64) miss = "shaderInt64";
    else if (!h->samplerAnisotropy) miss = "samplerAnisotropy";
    else if (!h->independentBlend) miss = "independentBlend";
    else if (!h->geometryShader) miss = "geometryShader";
    else if (!h->textureCompressionBC) miss = "textureCompressionBC";
    if (miss) { rt_log("vk: required feature missing on %s: %s", g_vk.props.deviceName, miss); free(ep); free(c); return 0; }
    if (!c->fault.deviceFault) g_vk.has_device_fault = 0;   // vkGetDeviceFaultInfoEXT needs the feature, not just the extension
    if (g_vk.has_image_compression_control && !c->icc.imageCompressionControl) g_vk.has_image_compression_control = 0;
    rt_log("vk: image compression control %s", g_vk.has_image_compression_control ? "on" : "off");
    if (g_vk.has_depth_bias_control &&
        !(c->dbc.depthBiasControl && c->dbc.leastRepresentableValueForceUnormRepresentation))
        g_vk.has_depth_bias_control = 0;
    rt_log("vk: depth bias control %s", g_vk.has_depth_bias_control ? "FORCE_UNORM" : "off");
    if (g_vk.has_address_binding_report && !c->abr.reportAddressBinding) g_vk.has_address_binding_report = 0;
    if (g_vk.has_pipeline_exec_info && !c->pei.pipelineExecutableInfo) g_vk.has_pipeline_exec_info = 0;
    if (g_vk.pascal_cta_guard) {
        rt_log("vk: Pascal/pre-Turing CTA register guard on (exec_info=%d, budget=65536 regs/CTA)",
               g_vk.has_pipeline_exec_info);
    }
    if (g_vk.has_nv_reflex && !c->pid.presentId) g_vk.has_nv_reflex = 0;
    g_vk.has_buffer_device_address = c->f12.bufferDeviceAddress;
    g_vk.has_astc_ldr = h->textureCompressionASTC_LDR;
    g_vk.has_depth_bounds = h->depthBounds;
    if (use_vk14) {
        c->f14.pipelineProtectedAccess = VK_FALSE;
        g_vk.has_maintenance5 = c->f14.maintenance5;
        g_vk.has_maintenance6 = c->f14.maintenance6;
        g_vk.has_host_image_copy = c->f14.hostImageCopy;
        g_vk.has_index_type_uint8 = c->f14.indexTypeUint8;
    }
    {
        const char *e = cfg_get("TOTK_FEEDBACK");
        int lr_ok = use_vk14 ? (int)c->f14.dynamicRenderingLocalRead : (has_lr && c->lr.dynamicRenderingLocalRead);
        int layout_ok = has_fbl && lr_ok && c->fbl.attachmentFeedbackLoopLayout;
        // Under RADV the feedback layout is not the default: an RX 6600 hung (ring gfx timeout, no page fault) on the
        // first frame that used it; TOTK_FEEDBACK=layout opts back in.
        int layout_wanted = e && !strcmp(e, "layout") ? 1 : !vk_caps.radv;
        g_vk.feedback = e && !strcmp(e, "0") ? VK_FEEDBACK_OFF
                      : layout_ok && layout_wanted && !(e && !strcmp(e, "restart")) ? VK_FEEDBACK_LAYOUT : VK_FEEDBACK_RESTART;
        rt_log("vk: feedback loops: %s (attachmentFeedbackLoopLayout %d, dynamicRenderingLocalRead %d)",
               g_vk.feedback == VK_FEEDBACK_LAYOUT ? "feedback layout + by-region barrier"
               : g_vk.feedback == VK_FEEDBACK_RESTART ? "pass restart + full barrier" : "off (TOTK_FEEDBACK=0)",
               has_fbl && c->fbl.attachmentFeedbackLoopLayout, lr_ok);
    }

    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(g_vk.phys, &nqf, NULL);
    VkQueueFamilyProperties *qfp = calloc(nqf ? nqf : 1, sizeof *qfp);
    vkGetPhysicalDeviceQueueFamilyProperties(g_vk.phys, &nqf, qfp);
    uint32_t gfx_qcap = (g_vk.gfx_family < nqf) ? qfp[g_vk.gfx_family].queueCount : 1;
    uint32_t comp_qcap = (g_vk.compute_family != g_vk.gfx_family && g_vk.compute_family < nqf) ? qfp[g_vk.compute_family].queueCount : 0;
    int comp_presentable = (comp_qcap > 0) && (qfp[g_vk.compute_family].queueFlags & VK_QUEUE_TRANSFER_BIT) &&
                           gfx_window_vk_presentable(g_vk.instance, g_vk.phys, g_vk.compute_family);
    free(qfp);

    uint32_t gfx_base_qcount = gfx_qcap >= 4 ? 4 : gfx_qcap >= 3 ? 3 : gfx_qcap >= 2 ? 2 : 1;
    uint32_t comp_qcount = 0;
    if (comp_qcap > 0) {
        if (gfx_base_qcount == 1 && comp_presentable && comp_qcap >= 3) comp_qcount = 3;
        else if (gfx_base_qcount == 1 && comp_presentable && comp_qcap >= 2) comp_qcount = 2;
        else comp_qcount = 1;
    }

    static const float prios[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    VkDeviceQueueCreateInfo qi[3] = {
        {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = g_vk.gfx_family, .queueCount = gfx_base_qcount,
         .pQueuePriorities = prios}};
    uint32_t nqi = 1;
    if (g_vk.xfer_family != g_vk.gfx_family) {
        qi[nqi++] = (VkDeviceQueueCreateInfo){.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                              .queueFamilyIndex = g_vk.xfer_family, .queueCount = 1, .pQueuePriorities = prios};
    }
    if (comp_qcount > 0) {
        qi[nqi++] = (VkDeviceQueueCreateInfo){.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                              .queueFamilyIndex = g_vk.compute_family, .queueCount = comp_qcount,
                                              .pQueuePriorities = prios};
    }
    vk_dlssnr_pre_device(g_vk.props.vendorID, ep, ne, ext, &n_ext, (uint32_t)(sizeof ext / sizeof *ext));
    uint32_t sl_queues = 0;
    vk_fsr4_pre_device(ep, ne, ext, &n_ext, (uint32_t)(sizeof ext / sizeof *ext));
    vk_xess_pre_device(g_vk.instance, g_vk.phys, ep, ne, ext, &n_ext, (uint32_t)(sizeof ext / sizeof *ext));
    vk_xess_device_features(g_vk.instance, g_vk.phys, &c->f2.pNext);
    uint32_t pre_sl_n_ext = n_ext;
    vk_dlss_pre_device(g_vk.props.vendorID, ep, ne, ext, &n_ext, (uint32_t)(sizeof ext / sizeof *ext), &sl_queues);
    free(ep);
    if (sl_queues) {
        uint32_t max_q = gfx_qcap < 16 ? gfx_qcap : 16;
        if (1 + sl_queues <= max_q) {
            uint32_t with_fg = 1 + sl_queues + 3;
            qi[0].queueCount = with_fg <= max_q ? with_fg : (1 + sl_queues);
        } else {
            rt_log("vk: Streamline asks for %u queues, graphics family has %u", sl_queues, gfx_qcap);
        }
    }
    VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &c->f2, .queueCreateInfoCount = nqi,
                             .pQueueCreateInfos = qi, .enabledExtensionCount = n_ext, .ppEnabledExtensionNames = ext};
    VkResult r = vkCreateDevice(g_vk.phys, &di, NULL, &g_vk.device);
    if (r != VK_SUCCESS && (n_ext > pre_sl_n_ext || sl_queues > 0)) {
        rt_log("vk: vkCreateDevice with Streamline failed (%d): retrying without DLSS", (int)r);
        vk_dlss_abort_pre_device();
        di.enabledExtensionCount = pre_sl_n_ext;
        sl_queues = 0;
        qi[0].queueCount = gfx_base_qcount;
        r = vkCreateDevice(g_vk.phys, &di, NULL, &g_vk.device);
    }
    free(c);
    if (r != VK_SUCCESS) { rt_log("vk: vkCreateDevice failed (%d)", (int)r); return 0; }
    if (g_vk.has_depth_bias_control) {
        g_vk.cmd_set_depth_bias2 =
            (PFN_vkCmdSetDepthBias2EXT)vkGetDeviceProcAddr(g_vk.device, "vkCmdSetDepthBias2EXT");
        if (!g_vk.cmd_set_depth_bias2) g_vk.has_depth_bias_control = 0;
    }
    vkGetDeviceQueue(g_vk.device, g_vk.gfx_family, 0, &g_vk.gfx_queue);
    if (g_vk.xfer_family != g_vk.gfx_family) vkGetDeviceQueue(g_vk.device, g_vk.xfer_family, 0, &g_vk.xfer_queue);
    else { g_vk.xfer_queue = g_vk.gfx_queue; g_vk.xfer_shared = 1; }
    // Dedicated present / acquire / async-compute queues for AMD native Vulkan FSR Frame Generation (zero gfx_queue contention).
    uint32_t fg_qbase = (vk_dlss_interposing() && sl_queues > 0 && 1 + sl_queues <= qi[0].queueCount) ? (1 + sl_queues) : 1;
    if (fg_qbase < qi[0].queueCount) {
        g_vk.present_family = g_vk.gfx_family;
        vkGetDeviceQueue(g_vk.device, g_vk.gfx_family, fg_qbase, &g_vk.present_queue);
    } else if (comp_qcount >= 2 && comp_presentable) {
        g_vk.present_family = g_vk.compute_family;
        vkGetDeviceQueue(g_vk.device, g_vk.compute_family, 1, &g_vk.present_queue);
    } else {
        g_vk.present_family = g_vk.gfx_family;
        g_vk.present_queue = g_vk.gfx_queue;
    }
    if (fg_qbase + 1 < qi[0].queueCount) {
        g_vk.acquire_family = g_vk.gfx_family;
        vkGetDeviceQueue(g_vk.device, g_vk.gfx_family, fg_qbase + 1, &g_vk.acquire_queue);
    } else if (comp_qcount >= 3 && comp_presentable) {
        g_vk.acquire_family = g_vk.compute_family;
        vkGetDeviceQueue(g_vk.device, g_vk.compute_family, 2, &g_vk.acquire_queue);
    } else {
        g_vk.acquire_family = g_vk.gfx_family;
        g_vk.acquire_queue = g_vk.gfx_queue;
    }
    if (comp_qcount >= 1) {
        vkGetDeviceQueue(g_vk.device, g_vk.compute_family, 0, &g_vk.compute_queue);
    } else if (fg_qbase + 2 < qi[0].queueCount) {
        g_vk.compute_family = g_vk.gfx_family;
        vkGetDeviceQueue(g_vk.device, g_vk.gfx_family, fg_qbase + 2, &g_vk.compute_queue);
    } else {
        g_vk.compute_family = g_vk.gfx_family;
        g_vk.compute_queue = g_vk.gfx_queue;
    }
    vk_dlss_post_device(g_vk.instance, g_vk.phys, g_vk.device, g_vk.gfx_family, qi[0].queueCount);
    vk_fsr4_post_device(g_vk.phys, g_vk.device);
    vk_fsr_fg_post_device(g_vk.phys, g_vk.device);
    vk_xess_post_device(g_vk.instance, g_vk.phys, g_vk.device);
    // Golden Rule §3.1: sl.interposer.dll wraps VkDevice without hooking vkCopyMemoryToImage.
    if (vk_dlss_interposing() && g_vk.has_host_image_copy) {
        g_vk.has_host_image_copy = 0;
        rt_log("vk: Vulkan 1.4 host_image_copy off while NVIDIA Streamline interposes Vulkan");
    }

    VkPhysicalDeviceExternalMemoryHostPropertiesEXT emh = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &emh};
    vkGetPhysicalDeviceProperties2(g_vk.phys, &p2);
    g_vk.min_imported_host_alignment = (uint32_t)emh.minImportedHostPointerAlignment;
    if (g_vk.has_host_image_copy) {
        g_vk.copy_memory_to_image = (PFN_vkCopyMemoryToImage)vkGetDeviceProcAddr(g_vk.device, "vkCopyMemoryToImage");
        g_vk.copy_image_to_memory = (PFN_vkCopyImageToMemory)vkGetDeviceProcAddr(g_vk.device, "vkCopyImageToMemory");
        g_vk.transition_image_layout = (PFN_vkTransitionImageLayout)vkGetDeviceProcAddr(g_vk.device, "vkTransitionImageLayout");
        VkPhysicalDeviceHostImageCopyProperties hicp = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES};
        VkPhysicalDeviceProperties2 hp2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &hicp};
        vkGetPhysicalDeviceProperties2(g_vk.phys, &hp2);
        int gen_dst = 0, gen_src = 0;
        VkImageLayout *dl = hicp.copyDstLayoutCount ? calloc(hicp.copyDstLayoutCount, sizeof *dl) : NULL;
        VkImageLayout *sl = hicp.copySrcLayoutCount ? calloc(hicp.copySrcLayoutCount, sizeof *sl) : NULL;
        if (dl || sl) {
            hicp.pCopyDstLayouts = dl;
            hicp.pCopySrcLayouts = sl;
            vkGetPhysicalDeviceProperties2(g_vk.phys, &hp2);
            for (uint32_t i = 0; dl && i < hicp.copyDstLayoutCount; i++)
                if (dl[i] == VK_IMAGE_LAYOUT_GENERAL) { gen_dst = 1; break; }
            for (uint32_t i = 0; sl && i < hicp.copySrcLayoutCount; i++)
                if (sl[i] == VK_IMAGE_LAYOUT_GENERAL) { gen_src = 1; break; }
            free(dl);
            free(sl);
        }
        if (!g_vk.copy_memory_to_image || !g_vk.transition_image_layout || !gen_dst)
            g_vk.has_host_image_copy = 0;
        // On discrete GPUs without full Resizable BAR (e.g. 214-256 MiB BAR on RTX 2060/3080) or when
        // identicalMemoryTypeRequirements is VK_FALSE, adding VK_IMAGE_USAGE_HOST_TRANSFER_BIT removes
        // DEVICE_LOCAL VRAM from image memory types and spills UE5 render targets/textures into system RAM
        // over PCIe (collapsing FPS to ~8-16 fps). Gate host_image_copy to UMA/iGPUs and full-ReBAR GPUs.
        if (g_vk.has_host_image_copy) {
            VkPhysicalDeviceMemoryProperties mp;
            vkGetPhysicalDeviceMemoryProperties(g_vk.phys, &mp);
            uint64_t rebar_mib = 0;
            for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
                VkMemoryPropertyFlags fl = mp.memoryTypes[i].propertyFlags;
                if ((fl & (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) ==
                    (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
                    uint64_t mib = mp.memoryHeaps[mp.memoryTypes[i].heapIndex].size >> 20;
                    if (mib > rebar_mib) rebar_mib = mib;
                }
            }
            int is_discrete = (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
            int ident_mem = (hicp.identicalMemoryTypeRequirements != VK_FALSE);
            int hc_want = !is_discrete || (ident_mem && rebar_mib >= 512);
            const char *hc_env = cfg_get("TOTK_VK14_HOST_COPY");
            if (hc_env && *hc_env) hc_want = (*hc_env != '0');
            if (!hc_want) {
                g_vk.has_host_image_copy = 0;
                rt_log("vk: Vulkan 1.4 host_image_copy off on discrete GPU (rebar=%llu MiB, identical_mem=%d): keeping images in fast DEVICE_LOCAL VRAM",
                       (unsigned long long)rebar_mib, ident_mem);
            }
        }
        // vkCopyImageToMemory performs direct CPU reads from VRAM: fast on UMA/integrated GPUs,
        // but uncached PCIe reads on discrete GPUs stall on multi-MiB readbacks.
        int rb_want = (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
        const char *rb_env = cfg_get("TOTK_VK14_HOST_READBACK");
        if (rb_env && *rb_env) rb_want = (*rb_env != '0');
        if (g_vk.has_host_image_copy && gen_src && g_vk.copy_image_to_memory && rb_want)
            g_vk.has_host_image_copy_src = 1;
    }
    if (g_vk.api_version >= VK_API_VERSION_1_4)
        rt_log("vk: Vulkan 1.4 fast-path active (maintenance5=%d, maintenance6=%d, host_image_copy=%d, host_readback=%d, index_type_uint8=%d)",
               g_vk.has_maintenance5, g_vk.has_maintenance6, g_vk.has_host_image_copy,
               g_vk.has_host_image_copy_src, g_vk.has_index_type_uint8);
    vk_caps_init(&g_vk);

    int low_vram = (g_vk.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
                    g_vk.device_local_mib > 0 && g_vk.device_local_mib <= 6144);
    VmaAllocatorCreateInfo ai = {.physicalDevice = g_vk.phys, .device = g_vk.device, .instance = g_vk.instance,
                                 .vulkanApiVersion = g_vk.api_version,
                                 .preferredLargeHeapBlockSize = low_vram ? (64ull << 20) : 0,
                                 .flags = (g_vk.has_buffer_device_address ? VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT : 0) |
                                          (g_vk.has_memory_budget ? VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT : 0),
                                 .pDeviceMemoryCallbacks = vk_headroom_callbacks()};
    if (low_vram)
        rt_log("vk: low-VRAM discrete GPU (%llu MiB): using 64 MiB VMA heap blocks for finer VRAM reclamation",
               (unsigned long long)g_vk.device_local_mib);
    if ((r = vmaCreateAllocator(&ai, &g_vk.vma)) != VK_SUCCESS) { rt_log("vk: vmaCreateAllocator failed (%d)", (int)r); return 0; }

    VkSemaphoreTypeCreateInfo st = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
                                    .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE, .initialValue = 0};
    VkSemaphoreCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &st};
    if ((r = vkCreateSemaphore(g_vk.device, &si, NULL, &g_vk.timeline)) != VK_SUCCESS) {
        rt_log("vk: timeline semaphore creation failed (%d)", (int)r);
        return 0;
    }
    vk_crumbs_init(&g_vk);
    return 1;
}

static long g_errors_total;     // outlives the device so the probe can print it after vk_shutdown

static void destroy_all(void) {
    gfx_window_release_vk();
    if (g_vk.device) vkDeviceWaitIdle(g_vk.device);
    if (g_vk.device) vk_framewarp_release();
    if (g_vk.device) vk_temporal_shutdown(&g_vk);
    if (g_vk.device) vk_fsr_fg_release();
    if (g_vk.device) vk_xefg_shutdown(&g_vk);
    if (g_vk.device) vk_fsr4_shutdown(&g_vk);
    if (g_vk.device) vk_xess_shutdown(&g_vk);
    if (g_vk.device) vk_dlssnr_shutdown(&g_vk);
    if (g_vk.device) vk_dlss_shutdown(&g_vk);
    if (g_vk.device) vk_clear_shutdown(g_vk.device);
    if (g_vk.device) vk_astc_release();
    if (g_vk.device) vk_crumbs_release();
    if (g_vk.timeline) vkDestroySemaphore(g_vk.device, g_vk.timeline, NULL);
    vk_headroom_stop();
    if (g_vk.vma) vmaDestroyAllocator(g_vk.vma);
    if (g_vk.device) vkDestroyDevice(g_vk.device, NULL);
    if (g_vk.messenger) {
        PFN_vkDestroyDebugUtilsMessengerEXT f =
            (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(g_vk.instance, "vkDestroyDebugUtilsMessengerEXT");
        if (f) f(g_vk.instance, g_vk.messenger, NULL);
    }
    if (g_vk.instance) vkDestroyInstance(g_vk.instance, NULL);
    g_errors_total += g_vk.validation_errors;
    memset(&g_vk, 0, sizeof g_vk);
}

long vk_validation_errors_total(void) { return g_errors_total + (g_ready ? g_vk.validation_errors : 0); }

int vk_init(void) {
    plat_mutex_lock(&g_lock);
    if (!g_ready) {
        memset(&g_vk, 0, sizeof g_vk);
        if (create_instance() && pick_device() && create_device()) { g_ready = 1; vk_headroom_start(); }
        else destroy_all();
    }
    int ok = g_ready;
    plat_mutex_unlock(&g_lock);
    return ok;
}

void vk_shutdown(void) {
    plat_mutex_lock(&g_lock);
    if (g_ready) { destroy_all(); g_ready = 0; }
    plat_mutex_unlock(&g_lock);
}

VkCtx *vk_ctx(void) { return g_ready ? &g_vk : NULL; }

static const char *fault_address_type(VkDeviceFaultAddressTypeEXT t) {
    switch (t) {
    case VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT: return "none";
    case VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT: return "read invalid";
    case VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT: return "write invalid";
    case VK_DEVICE_FAULT_ADDRESS_TYPE_EXECUTE_INVALID_EXT: return "execute invalid";
    case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_UNKNOWN_EXT: return "instruction pointer (unknown)";
    case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_INVALID_EXT: return "instruction pointer (invalid)";
    case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_FAULT_EXT: return "instruction pointer (fault)";
    default: return "unknown type";
    }
}

// The query runs once per process. Threads that hit the loss at the same time wait on the lock until it is logged, so
// none of them reaches its rt_fatal and ends the process before the report is written.
void vk_device_fault_report(VkResult r) {
    static PlatMutex lock = PLAT_MUTEX_INIT;
    static int done;
    if (r != VK_ERROR_DEVICE_LOST) return;
    plat_mutex_lock(&lock);
    if (done) { plat_mutex_unlock(&lock); return; }
    done = 1;
    vk_crumbs_report();
    VkCtx *c = vk_ctx();
    if (c && c->vma) {   // how full each heap was: a fault under memory pressure reads differently
        VmaBudget b[VK_MAX_MEMORY_HEAPS];
        vmaGetHeapBudgets(c->vma, b);
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(c->phys, &mp);
        for (uint32_t i = 0; i < mp.memoryHeapCount; i++)
            rt_log("vk: device lost: heap %u usage %llu MiB of budget %llu MiB (VMA blocks %llu MiB)", i,
                   (unsigned long long)(b[i].usage >> 20), (unsigned long long)(b[i].budget >> 20),
                   (unsigned long long)(b[i].statistics.blockBytes >> 20));
    }
    PFN_vkGetDeviceFaultInfoEXT get =
        c && c->has_device_fault ? (PFN_vkGetDeviceFaultInfoEXT)vkGetDeviceProcAddr(c->device, "vkGetDeviceFaultInfoEXT")
                                 : NULL;
    if (!get) {
        rt_log("vk: device lost; no fault report (VK_EXT_device_fault %s)", c && c->has_device_fault ? "has no entry point"
                                                                                                    : "not enabled");
        plat_mutex_unlock(&lock);
        return;
    }
    VkDeviceFaultCountsEXT n = {.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
    VkResult q = get(c->device, &n, NULL);
    VkDeviceFaultAddressInfoEXT *ai = calloc(n.addressInfoCount + 1, sizeof *ai);
    VkDeviceFaultVendorInfoEXT *vi = calloc(n.vendorInfoCount + 1, sizeof *vi);
    VkDeviceFaultInfoEXT info = {.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT, .pAddressInfos = ai, .pVendorInfos = vi};
    uint64_t binary = n.vendorBinarySize;
    // The vendor binary is fetched only under DKB_GPU_CHECKPOINTS=1 and within a sane size; otherwise its size alone is
    // logged. Per the spec the first call returns sizes and the second fills the data pointers.
    void *bin = NULL;
    if (vk_checkpoints_on() && binary > 0 && binary <= (64ull << 20)) bin = malloc((size_t)binary);
    n.vendorBinarySize = bin ? binary : 0;
    info.pVendorBinaryData = bin;
    if (q == VK_SUCCESS && ai && vi) q = get(c->device, &n, &info);
    if (bin && (q == VK_SUCCESS || q == VK_INCOMPLETE)) {
        // Best effort: any failure here is a log line only. The dump can hold derived shader code, so it stays in the
        // local logs folder next to dkb.log and is never attached to reports.
        const VkDeviceFaultVendorBinaryHeaderVersionOneEXT *h = bin;
        if (n.vendorBinarySize >= sizeof *h)
            rt_log("vk: device fault binary header: vendor %#x device %#x driver %#x app name offset %u app version %#x "
                   "engine version %#x api version %#x", h->vendorID, h->deviceID, h->driverVersion, h->applicationNameOffset,
                   h->applicationVersion, h->engineVersion, h->apiVersion);
        const char *lp = rt_log_path();
        char path[PLAT_PATH_MAX * 3 + 48];
        const char *cut = lp ? strrchr(lp, '/') : NULL;
        if (cut) {
            snprintf(path, sizeof path, "%.*s/%s-fault-%llu.bin", (int)(cut - lp), lp, game_profile()->short_name,
                     (unsigned long long)time(NULL));
            if (plat_file_write_atomic(path, bin, (size_t)n.vendorBinarySize))
                rt_log("vk: device fault binary saved: %s (%llu bytes)", path, (unsigned long long)n.vendorBinarySize);
            else rt_log("vk: device fault binary: cannot write %s", path);
        } else rt_log("vk: device fault binary not saved (no log file)");
    }
    free(bin);
    if (q != VK_SUCCESS && q != VK_INCOMPLETE) {
        rt_log("vk: device lost; vkGetDeviceFaultInfoEXT failed (%d)", (int)q);
    } else {
        rt_log("vk: device fault: \"%s\" (%u address infos, %u vendor infos, vendor binary %llu bytes)", info.description,
               n.addressInfoCount, n.vendorInfoCount, (unsigned long long)binary);
        // The faulting access lies in the precision-aligned range around the reported address.
        for (uint32_t i = 0; i < n.addressInfoCount; i++)
        {
            rt_log("vk: device fault address %u: %s at %#llx, precision %#llx", i, fault_address_type(ai[i].addressType),
                   (unsigned long long)ai[i].reportedAddress, (unsigned long long)ai[i].addressPrecision);
            vk_crumbs_report_address(ai[i].reportedAddress);
        }
        for (uint32_t i = 0; i < n.vendorInfoCount; i++)
            rt_log("vk: device fault vendor info %u: \"%s\" code %#llx data %#llx", i, vi[i].description,
                   (unsigned long long)vi[i].vendorFaultCode, (unsigned long long)vi[i].vendorFaultData);
    }
    free(ai);
    free(vi);
    plat_mutex_unlock(&lock);
}

int vk_selftest(void) {
    if (!vk_init()) return 1;
    VkCtx *c = &g_vk;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 64 << 10,
                             .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
    VmaAllocationCreateInfo aci = {.usage = VMA_MEMORY_USAGE_AUTO, .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT};
    VkBuffer buf;
    VmaAllocation alloc;
    VkResult r = vmaCreateBuffer(c->vma, &bi, &aci, &buf, &alloc, NULL);
    if (r != VK_SUCCESS) { rt_log("vk selftest: vmaCreateBuffer failed (%d)", (int)r); return 2; }
    vmaDestroyBuffer(c->vma, buf, alloc);

    VkSemaphoreSignalInfo sig = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, .semaphore = c->timeline, .value = 1};
    if ((r = vkSignalSemaphore(c->device, &sig)) != VK_SUCCESS) { rt_log("vk selftest: vkSignalSemaphore failed (%d)", (int)r); return 3; }
    uint64_t value = 1;
    VkSemaphoreWaitInfo wi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, .semaphoreCount = 1, .pSemaphores = &c->timeline,
                              .pValues = &value};
    if ((r = vkWaitSemaphores(c->device, &wi, 1000000000ull)) != VK_SUCCESS) { rt_log("vk selftest: vkWaitSemaphores failed (%d)", (int)r); return 4; }
    uint64_t now = 0;
    vkGetSemaphoreCounterValue(c->device, c->timeline, &now);
    if (now != 1) { rt_log("vk selftest: timeline value %llu, expected 1", (unsigned long long)now); return 5; }
    return 0;
}

// --probe-vkdevice (host.h)
int probe_vkdevice(void) {
    int rc = vk_selftest();
    VkCtx *c = vk_ctx();
    if (rc || !c) { printf("probe-vkdevice: FAILED (selftest %d)\n", rc ? rc : 1); vk_shutdown(); return 1; }
    uint32_t v = c->props.apiVersion;
    printf("probe-vkdevice: device %d \"%s\" api %u.%u.%u, gfx queue family %u, transfer family %u%s, host import alignment %#x\n",
           c->device_index, c->props.deviceName, VK_API_VERSION_MAJOR(v), VK_API_VERSION_MINOR(v), VK_API_VERSION_PATCH(v),
           c->gfx_family, c->xfer_family, c->xfer_shared ? " (shared queue)" : "", c->min_imported_host_alignment);
    printf("probe-vkdevice: optional: custom_border=%d eds=%d eds2=%d eds3=%d vertex_input=%d cond_render=%d xfb=%d provoking=%d "
           "robustness2=%d fault=%d budget=%d bda=%d interlock=%d validation=%d\n",
           c->has_custom_border_color, c->has_eds, c->has_eds2, c->has_eds3, c->has_vertex_input_dynamic_state,
           c->has_conditional_rendering, c->has_transform_feedback, c->has_provoking_vertex, c->has_robustness2,
           c->has_device_fault, c->has_memory_budget, c->has_buffer_device_address, c->has_fragment_shader_interlock,
           c->validation);
    vk_shutdown();
    printf("probe-vkdevice: %s (validation errors %ld)\n", g_errors_total ? "FAILED" : "passed", g_errors_total);
    return g_errors_total ? 1 : 0;
}
int vk_gpu_is_nvidia(void) { return g_ready && g_vk.gpu_is_nvidia; }
int vk_gpu_is_rtx40_plus(void) { return g_ready && g_vk.gpu_is_rtx40_plus; }
int vk_gpu_is_rtx50(void) { return g_ready && g_vk.gpu_is_rtx50; }
int vk_gpu_is_rx9000(void) { return g_ready && g_vk.gpu_is_rx9000; }
int vk_gpu_is_intel(void) { return g_ready && g_vk.gpu_is_intel; }
int vk_gpu_is_intel_arc(void) { return g_ready && g_vk.gpu_is_intel_arc; }
int vk_has_amd_antilag(void) { return g_ready && g_vk.has_amd_antilag; }
