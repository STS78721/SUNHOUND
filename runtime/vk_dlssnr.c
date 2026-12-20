// DLSS 5 Neural Rendering; vk_dlssnr.h says what it is. The NGX core (_nvngx.dll) comes with the NVIDIA driver and
// exports the NVSDK_NGX_* entry points; it loads nvngx_dlssnr.dll from the directory given at init and checks its
// signature. The restated NGX interface (names, ids, layouts, the parameter object's vtable order, the order of
// Init_ProjectID's arguments) follows RetroArch's libretro-common/gfx/nvidia/ngx_loader.c, and what the feature is
// created and evaluated with follows its gfx/common/vulkan_ngx.c (GPL-3.0-or-later). Notice of the first:
//
// Copyright (C) 2010-2026 The RetroArch team
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
// documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
// rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
// permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright
// notice and this permission notice shall be included in all copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
// WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
// COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
// OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// The model takes display-like colour, so the engine's linear scene is coded before it and decoded after it
// (shaders/dlssnr_codec.comp). Everything but the state runs on the replay thread.
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "dlssnr_codec_spv.h"
#include "host.h"
#include "nvn_api.h"
#include "platform/platform.h"
#include "vk.h"
#include "vk_dlss.h"
#include "vk_dlssnr.h"

#ifndef _WIN32

DlssNrState vk_dlssnr_state(void) { return DLSSNR_NO_FILE; }
void vk_dlssnr_pre_device(uint32_t vendor, const VkExtensionProperties *avail, uint32_t n_avail, const char **ext,
                          uint32_t *n_ext, uint32_t cap) {
    (void)vendor, (void)avail, (void)n_avail, (void)ext, (void)n_ext, (void)cap;
}
void vk_dlssnr_shutdown(VkCtx *c) { (void)c; }
void vk_dlssnr_eval_nvn2(VkCommandBuffer cb, const p_eval_dlss *p, uint64_t fence) { (void)cb, (void)p, (void)fence; }

#else

// ---- the NGX interface
#define NGX_OK(r) (((unsigned)(r) & 0xfff00000u) != 0xbad00000u)
#define NGX_API_VERSION 0x15
#define NGX_FEATURE_NR 18
#define NGX_PROJECT_ID "5b1f6f0e-6c0a-4f5e-9d57-2f3b8c7d1e46"   // ours; NGX only wants a GUID
#define NGX_ENGINE_VERSION "1.0"

typedef struct NgxParam NgxParam;
typedef struct NgxHandle NgxHandle;
typedef struct {
    const wchar_t *const *path;
    unsigned npath;
    void *internal;
    void (*log)(const char *msg, int level, int feature);
    int log_level;
    unsigned char log_only_here;
} NgxCommon;
typedef struct {
    void *view, *image;
    VkImageSubresourceRange range;
    int format;
    unsigned width, height;
    int type;                   // 0: an image view
    unsigned char read_write;
} NgxResource;

static struct {
    int (*init)(const char *, int, const char *, const wchar_t *, void *, void *, void *, int, const NgxCommon *);
    int (*init_ext)(const char *, int, const char *, const wchar_t *, void *, void *, void *, void *, void *, int,
                    const NgxCommon *);
    int (*shutdown1)(void *, int *);
    int (*caps)(NgxParam **);
    int (*alloc_params)(NgxParam **);
    int (*free_params)(NgxParam *);
    int (*create)(void *, void *, int, NgxParam *, NgxHandle **);
    int (*release)(NgxHandle *);
    int (*eval)(void *, const NgxHandle *, NgxParam *, void *);
} G;

// The parameter object is a C++ one; MSVC lays the overloads of Set, then of Get, out in reverse order of declaration.
static void *slot(NgxParam *p, int i) { return (*(void ***)p)[i]; }
static void set_ptr(NgxParam *p, const char *k, void *v) { ((void (*)(NgxParam *, const char *, void *))slot(p, 0))(p, k, v); }
static void set_u(NgxParam *p, const char *k, unsigned v) { ((void (*)(NgxParam *, const char *, unsigned))slot(p, 4))(p, k, v); }
static void set_f(NgxParam *p, const char *k, float v) { ((void (*)(NgxParam *, const char *, float))slot(p, 6))(p, k, v); }
static int get_i(NgxParam *p, const char *k, int *v) { return ((int (*)(NgxParam *, const char *, int *))slot(p, 11))(p, k, v); }

// ---- state
typedef struct {
    unsigned preset, style, intensity, structure, tone;   // the last three in percent
} Tuning;

typedef struct Feature {
    struct Feature *next;
    NgxHandle *handle;
    VkImage img[2];             // the coded scene (later the decoded result), the model's output
    VmaAllocation alloc[2];
    VkImageView view[2];
    uint32_t w, h;
    Tuning tune;
    volatile int gpu_done;      // set on the completion thread once the GPU is past the last frame that used it
} Feature;

static struct {
    volatile int state;
    int exts, tried, ok, own_init;
    wchar_t dir[MAX_PATH];
    const wchar_t *paths[1];
    NgxParam *caps, *params;
    Feature *cur, *retired;
    Tuning pending;
    int pending_frames, reset;
    uint64_t frames;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
    VkSampler sampler;
} N;

// A changed slider makes a new feature, which stalls; it waits until the value has held this many frames.
#define SETTLE_FRAMES 30

DlssNrState vk_dlssnr_state(void) { return (DlssNrState)__atomic_load_n(&N.state, __ATOMIC_RELAXED); }
static void set_state(DlssNrState s) { __atomic_store_n(&N.state, (int)s, __ATOMIC_RELAXED); }
static int wanted(void) { return !strcmp(cfg_value("NS2_DLSS5"), "on"); }

static void fail(const char *what, int r) {
    rt_log("dlss5: %s failed (%#x)%s", what, (unsigned)r,
           (unsigned)r == 0xbad0000cu || (unsigned)r == 0xbad00001u || (unsigned)r == 0xbad00012u
               ? ": this GPU or NVIDIA driver does not have DLSS 5 Neural Rendering" : "");
    set_state(DLSSNR_FAILED);
}

void vk_dlssnr_pre_device(uint32_t vendor, const VkExtensionProperties *avail, uint32_t n_avail, const char **ext,
                          uint32_t *n_ext, uint32_t cap) {
    N.exts = 0;
    DWORD n = GetModuleFileNameW(NULL, N.dir, MAX_PATH);
    while (n && N.dir[n - 1] != L'\\' && N.dir[n - 1] != L'/') n--;
    if (!n) return;
    N.dir[n - 1] = 0;
    wchar_t file[MAX_PATH + 32];
    wcscpy(file, N.dir);
    wcscat(file, L"\\nvngx_dlssnr.dll");
    if (GetFileAttributesW(file) == INVALID_FILE_ATTRIBUTES) {
        if (wanted()) rt_log("dlss5: no nvngx_dlssnr.dll beside the executable; Neural Rendering is off");
        return;
    }
    if (vendor != 0x10de) { set_state(DLSSNR_NO_GPU); return; }
    static const char *const need[] = {"VK_NVX_binary_import", "VK_NVX_image_view_handle", "VK_KHR_push_descriptor"};
    for (unsigned i = 0; i < sizeof need / sizeof *need; i++) {
        int sup = 0, have = 0;
        for (uint32_t a = 0; a < n_avail && !sup; a++) sup = !strcmp(avail[a].extensionName, need[i]);
        for (uint32_t k = 0; k < *n_ext && !have; k++) have = !strcmp(ext[k], need[i]);
        if (!sup || (!have && *n_ext >= cap)) {
            rt_log("dlss5: no %s on this device; Neural Rendering is off", need[i]);
            set_state(DLSSNR_NO_GPU);
            return;
        }
        if (!have) ext[(*n_ext)++] = need[i];
    }
    N.exts = 1;
    set_state(DLSSNR_READY);
    rt_log("dlss5: nvngx_dlssnr.dll found beside the executable");
}

static HMODULE load_core_in(const wchar_t *dir) {
    static const wchar_t *const names[] = {L"_nvngx.dll", L"nvngx.dll"};
    wchar_t path[MAX_PATH + 32];
    for (int i = 0; i < 2; i++) {
        if (wcslen(dir) >= MAX_PATH) return NULL;
        wcscpy(path, dir);
        wcscat(path, L"\\");
        wcscat(path, names[i]);
        HMODULE m = LoadLibraryW(path);
        if (m) return m;
    }
    return NULL;
}

// The driver's NGX core: where its registry keys point (its driver store directory), else System32.
static HMODULE load_core(void) {
    static const wchar_t *const keys[][2] = {
        {L"System\\CurrentControlSet\\Services\\nvlddmkm\\Parameters\\NGXCore", L"NGXPath"},
        {L"System\\CurrentControlSet\\Services\\nvlddmkm\\NGXCore", L"NGXPath"},
        {L"SOFTWARE\\NVIDIA Corporation\\Global\\NGXCore", L"FullPath"}};
    for (unsigned i = 0; i < sizeof keys / sizeof *keys; i++) {
        wchar_t dir[MAX_PATH];
        DWORD len = sizeof dir;
        HKEY k;
        if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, keys[i][0], 0, KEY_READ, &k) != ERROR_SUCCESS) continue;
        DWORD type = 0;
        LONG r = RegQueryValueExW(k, keys[i][1], NULL, &type, (BYTE *)dir, &len);
        RegCloseKey(k);
        if (r != ERROR_SUCCESS || type != REG_SZ || len < sizeof *dir || len > sizeof dir - sizeof *dir) continue;
        dir[len / sizeof *dir] = 0;
        HMODULE m = load_core_in(dir);
        if (m) return m;
    }
    wchar_t sys[MAX_PATH];
    UINT n = GetSystemDirectoryW(sys, MAX_PATH);
    return n && n < MAX_PATH ? load_core_in(sys) : NULL;
}

static void ngx_log(const char *msg, int level, int feature) {
    (void)level, (void)feature;
    size_t n = strlen(msg);
    while (n && (msg[n - 1] == '\n' || msg[n - 1] == '\r')) n--;
    rt_log("ngx: %.*s", (int)(n > 400 ? 400 : n), msg);
}

static int init_codec(VkCtx *c) {
    N.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    if (!N.push) return 0;
    VkDescriptorSetLayoutBinding b[3];
    for (uint32_t i = 0; i < 3; i++)
        b[i] = (VkDescriptorSetLayoutBinding){
            .binding = i, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 3, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 20};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &N.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                   .codeSize = sizeof dlssnr_codec_spv, .pCode = dlssnr_codec_spv};
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(c->device, &dci, NULL, &N.dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &li, NULL, &N.layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &N.sampler) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS)
        return 0;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = N.layout};
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &N.pipe);
    vkDestroyShaderModule(c->device, m, NULL);
    return r == VK_SUCCESS;
}

static int init(VkCtx *c) {
    N.tried = 1;
    HMODULE m = load_core();
    if (!m) {
        rt_log("dlss5: the NVIDIA driver's NGX core (_nvngx.dll) was not found");
        set_state(DLSSNR_FAILED);
        return 0;
    }
#define GET(f, name) (*(FARPROC *)&G.f = GetProcAddress(m, "NVSDK_NGX_VULKAN_" name))
    GET(init_ext, "Init_ProjectID_Ext");
    if (!GET(init, "Init_ProjectID") || !GET(shutdown1, "Shutdown1") || !GET(caps, "GetCapabilityParameters") ||
        !GET(alloc_params, "AllocateParameters") || !GET(free_params, "DestroyParameters") ||
        !GET(create, "CreateFeature1") || !GET(release, "ReleaseFeature") || !GET(eval, "EvaluateFeature")) {
        rt_log("dlss5: the NVIDIA driver's NGX core lacks Vulkan entry points");
        set_state(DLSSNR_FAILED);
        return 0;
    }
#undef GET
    // While Streamline runs, NGX is initialised on this device already, with this directory. A second init would set up
    // the libraries Streamline uses anew, and DLSS Frame Generation then crashes when NGX shuts down.
    int r, avail = 0, why = 0;
    if (vk_dlss_interposing() && NGX_OK(G.caps(&N.caps)) && N.caps) {
        get_i(N.caps, "DLSSNR.Available", &avail);
        if (!avail) G.free_params(N.caps), N.caps = NULL;
    }
    if (!N.caps) {
        N.paths[0] = N.dir;
        NgxCommon info = {.path = N.paths, .npath = 1};
        if (cfg_bool("NS2_DLSS_LOG")) info.log = ngx_log, info.log_level = 2;
        r = G.init_ext ? G.init_ext(NGX_PROJECT_ID, 0, NGX_ENGINE_VERSION, N.dir, c->instance, c->phys, c->device,
                                    (void *)vkGetInstanceProcAddr, (void *)vkGetDeviceProcAddr, NGX_API_VERSION, &info)
                       : G.init(NGX_PROJECT_ID, 0, NGX_ENGINE_VERSION, N.dir, c->instance, c->phys, c->device,
                                NGX_API_VERSION, &info);
        if (!NGX_OK(r)) { fail("NGX init", r); return 0; }
        N.own_init = 1;
        if (!NGX_OK(r = G.caps(&N.caps)) || !N.caps) { N.caps = NULL; fail("reading NGX's capabilities", r); return 0; }
        r = get_i(N.caps, "DLSSNR.Available", &avail);
        if (!NGX_OK(r) || !avail) {
            get_i(N.caps, "DLSSNR.FeatureInitResult", &why);
            fail("DLSS 5 Neural Rendering", NGX_OK(r) ? why : r);
            return 0;
        }
    }
    if (!NGX_OK(r = G.alloc_params(&N.params))) { N.params = NULL; fail("allocating parameters", r); return 0; }
    if (!init_codec(c)) { fail("creating the colour pass", 0); return 0; }
    rt_log("dlss5: NGX ready (%s)", N.own_init ? "initialised here" : "shared with Streamline");
    return N.ok = 1;
}

static unsigned choice(const char *key, const char *const *vals, unsigned n) {
    const char *v = cfg_value(key);
    for (unsigned i = 0; v && i < n; i++)
        if (!strcmp(v, vals[i])) return i;
    return 0;
}

static unsigned percent(const char *key) {
    int v = cfg_int(key);
    return v < 0 ? 0 : v > 200 ? 200 : (unsigned)v;
}

static Tuning tuning_from_cfg(void) {
    static const char *const presets[] = {"auto", "1", "2", "3"}, *const styles[] = {"default", "natural", "cinematic"};
    return (Tuning){choice("NS2_DLSS5_PRESET", presets, 4), choice("NS2_DLSS5_STYLE", styles, 3),
                    percent("NS2_DLSS5_INTENSITY"), percent("NS2_DLSS5_STRUCTURE"), percent("NS2_DLSS5_TONE")};
}

static void free_feature(VkCtx *c, Feature *f) {
    if (f->handle) G.release(f->handle);
    for (int i = 0; i < 2; i++) {
        if (f->view[i]) vkDestroyImageView(c->device, f->view[i], NULL);
        if (f->img[i]) vmaDestroyImage(c->vma, f->img[i], f->alloc[i]);
    }
    free(f);
}

static void mark_done(void *arg) { __atomic_store_n(&((Feature *)arg)->gpu_done, 1, __ATOMIC_RELEASE); }

// NGX is not called from two threads: the completion thread only marks a retired feature, this frees it.
static void reap(VkCtx *c) {
    for (Feature **at = &N.retired; *at;) {
        Feature *f = *at;
        if (!__atomic_load_n(&f->gpu_done, __ATOMIC_ACQUIRE)) { at = &f->next; continue; }
        *at = f->next;
        free_feature(c, f);
    }
}

static void full_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &d);
}

static Feature *make_feature(VkCtx *c, VkCommandBuffer cb, uint32_t w, uint32_t h, const Tuning *t) {
    Feature *f = calloc(1, sizeof *f);
    if (!f) return NULL;
    f->w = w, f->h = h, f->tune = *t;
    VkImageMemoryBarrier2 b[2];
    for (int i = 0; i < 2; i++) {
        VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                                .format = VK_FORMAT_R16G16B16A16_SFLOAT, .extent = {w, h, 1}, .mipLevels = 1,
                                .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                                .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
        VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                                    .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VkResult r = vmaCreateImage(c->vma, &ci, &ai, &f->img[i], &f->alloc[i], NULL);
        vi.image = f->img[i];
        if (r == VK_SUCCESS) r = vkCreateImageView(c->device, &vi, NULL, &f->view[i]);
        if (r != VK_SUCCESS) { free_feature(c, f); fail("creating its images", (int)r); return NULL; }
        b[i] = (VkImageMemoryBarrier2){
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = f->img[i], .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    }
    set_u(N.params, "CreationNodeMask", 1);
    set_u(N.params, "VisibilityNodeMask", 1);
    set_u(N.params, "DLSSNR.Enabled", 1);
    set_u(N.params, "DLSSNR.Width", w);
    set_u(N.params, "DLSSNR.Height", h);
    set_u(N.params, "DLSSNR.Hint.Render.Preset", t->preset);
    set_u(N.params, "DLSSNR.Style", t->style);
    set_f(N.params, "DLSSNR.Intensity", t->intensity / 100.0f);
    set_f(N.params, "DLSSNR.LocalStructureStrength", t->structure / 100.0f);
    set_f(N.params, "DLSSNR.LocalToneStrength", t->tone / 100.0f);
    set_f(N.params, "DLSSNR.SkinStructureStrength", -1.0f);   // as the rest of the picture
    set_u(N.params, "DLSSNR.UseAutoMask", 0);
    uint64_t t0 = plat_now_ms();
    rec_drain();   // NGX records into cb itself; so do the evaluations below
    int r = G.create(c->device, cb, NGX_FEATURE_NR, N.params, &f->handle);
    if (!NGX_OK(r)) {
        f->handle = NULL;
        free_feature(c, f);
        fail("creating the feature", r);
        return NULL;
    }
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 2,
                          .pImageMemoryBarriers = b};
    vkCmdPipelineBarrier2(cb, &d);
    full_barrier(cb);
    rt_log("dlss5: Neural Rendering at %ux%u (preset %u, style %u, intensity %u%%, structure %u%%, tone %u%%), made in %u ms",
           w, h, t->preset, t->style, t->intensity, t->structure, t->tone, (unsigned)(plat_now_ms() - t0));
    return f;
}

static void codec_pass(VkCommandBuffer cb, VkImageView scene, VkImageView model, VkImageView dst, const int32_t pc[5]) {
    VkDescriptorImageInfo ii[3] = {{N.sampler, scene, VK_IMAGE_LAYOUT_GENERAL}, {N.sampler, model, VK_IMAGE_LAYOUT_GENERAL},
                                   {VK_NULL_HANDLE, dst, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet w[3];
    for (uint32_t i = 0; i < 3; i++)
        w[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i, .descriptorCount = 1, .pImageInfo = &ii[i],
            .descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, N.pipe);
    rec_push(N.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, N.layout, 0, 3, w);
    vkCmdPushConstants(cb, N.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 20, pc);
    vkCmdDispatch(cb, ((uint32_t)pc[2] + 7) / 8, ((uint32_t)pc[3] + 7) / 8, 1);
    full_barrier(cb);
}

typedef struct { VkDevice dev; VkImageView v[3]; } Views;
static void free_views(void *arg) {
    Views *vs = arg;
    for (int i = 0; i < 3; i++)
        if (vs->v[i]) vkDestroyImageView(vs->dev, vs->v[i], NULL);
    free(vs);
}

static VkImageAspectFlags aspect_of(const VkTexImage *ti) {
    return ti->aspect & VK_IMAGE_ASPECT_DEPTH_BIT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
}

static VkImageView view_of(VkDevice dev, const VkTexImage *ti) {
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = ti->image,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = ti->format,
                                .subresourceRange = {aspect_of(ti), 0, 1, 0, 1}};
    VkImageView v = VK_NULL_HANDLE;
    return vkCreateImageView(dev, &vi, NULL, &v) == VK_SUCCESS ? v : VK_NULL_HANDLE;
}

static NgxResource resource(const VkTexImage *ti, VkImageView v) {
    return (NgxResource){.view = v, .image = ti->image, .format = ti->format, .width = ti->width, .height = ti->height,
                         .range = {aspect_of(ti), 0, 1, 0, 1}};
}

#define SET_RECT(name, x, y, w, h) (set_u(N.params, "DLSSNR." name "SubrectBaseX", x), \
                                    set_u(N.params, "DLSSNR." name "SubrectBaseY", y), \
                                    set_u(N.params, "DLSSNR." name "SubrectWidth", w), \
                                    set_u(N.params, "DLSSNR." name "SubrectHeight", h))

void vk_dlssnr_eval_nvn2(VkCommandBuffer cb, const p_eval_dlss *p, uint64_t fence) {
    if (!N.exts) return;
    VkCtx *c = vk_ctx();
    if (!c) return;
    if (N.retired) reap(c);
    if (!wanted()) {
        if (vk_dlssnr_state() == DLSSNR_RUNNING) set_state(DLSSNR_READY);
        N.reset = 1;   // what it remembers is old when it comes back
        return;
    }
    if (vk_dlssnr_state() == DLSSNR_FAILED || !p->out_color || !p->depth || !p->mv) return;
    if (!N.tried) init(c);
    if (!N.ok) return;
    const VkTexImage *out = vk_texture_get(p->out_color), *dep = vk_texture_get(p->depth), *mv = vk_texture_get(p->mv);
    if (!out || !dep || !mv || !out->image || !dep->image || !mv->image) return;
    uint32_t w = p->out_w ? p->out_w : out->width, h = p->out_h ? p->out_h : out->height;
    uint32_t iw = p->in_w ? p->in_w : dep->width, ih = p->in_h ? p->in_h : dep->height;
    if (w < 64 || h < 64 || p->out_x + w > out->width || p->out_y + h > out->height) return;
    if (iw > dep->width) iw = dep->width;
    if (ih > dep->height) ih = dep->height;

    Tuning want = tuning_from_cfg();
    if (memcmp(&want, &N.pending, sizeof want)) N.pending = want, N.pending_frames = 0;
    else N.pending_frames++;
    int resized = N.cur && (N.cur->w != w || N.cur->h != h);
    if (!N.cur || resized || (memcmp(&want, &N.cur->tune, sizeof want) && N.pending_frames >= SETTLE_FRAMES)) {
        if (N.cur) {
            N.cur->next = N.retired;
            N.retired = N.cur;
            vk_completion_add(fence, mark_done, N.cur);
            N.cur = NULL;
        }
        if (!(N.cur = make_feature(c, cb, w, h, &want))) return;
        N.reset = 1;
    }
    Feature *f = N.cur;

    Views *vs = calloc(1, sizeof *vs);
    if (!vs) return;
    vs->dev = c->device;
    vs->v[0] = view_of(c->device, out);
    vs->v[1] = view_of(c->device, dep);
    vs->v[2] = view_of(c->device, mv);
    if (!vs->v[0] || !vs->v[1] || !vs->v[2]) { free_views(vs); return; }

    int32_t pc[5] = {(int32_t)p->out_x, (int32_t)p->out_y, (int32_t)w, (int32_t)h, 0};
    full_barrier(cb);
    codec_pass(cb, vs->v[0], f->view[1], f->view[0], pc);

    NgxResource color = {.view = f->view[0], .image = f->img[0], .range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                         .format = VK_FORMAT_R16G16B16A16_SFLOAT, .width = w, .height = h};
    NgxResource result = color, depth = resource(dep, vs->v[1]), motion = resource(mv, vs->v[2]);
    result.view = f->view[1], result.image = f->img[1], result.read_write = 1;
    set_ptr(N.params, "DLSSNR.Color", &color);
    set_ptr(N.params, "DLSSNR.Output", &result);
    set_ptr(N.params, "DLSSNR.Depth", &depth);
    set_ptr(N.params, "DLSSNR.MVec", &motion);
    set_u(N.params, "DLSSNR.Enabled", 1);
    set_u(N.params, "DLSSNR.Width", w);
    set_u(N.params, "DLSSNR.Height", h);
    set_u(N.params, "DLSSNR.DepthInverted", 1);   // Unreal Engine 5: 1 near, 0 far
    set_u(N.params, "DLSSNR.Reset", N.reset || p->history_reset);
    set_f(N.params, "DLSSNR.MVecScaleX", p->mv_scale_x != 0.0f ? p->mv_scale_x : 1.0f);   // to pixels of the render size
    set_f(N.params, "DLSSNR.MVecScaleY", p->mv_scale_y != 0.0f ? p->mv_scale_y : 1.0f);
    SET_RECT("Color", 0, 0, w, h);
    SET_RECT("Output", 0, 0, w, h);
    SET_RECT("Depth", p->in_x, p->in_y, iw, ih);
    SET_RECT("MVec", p->in_x, p->in_y, iw, ih);
    rec_drain();
    int r = G.eval(cb, f->handle, N.params, NULL);
    full_barrier(cb);
    vk_completion_add(fence, free_views, vs);
    if (!NGX_OK(r)) { fail("running the model", r); return; }
    N.reset = 0;

    pc[4] = 1;
    codec_pass(cb, vs->v[0], f->view[1], f->view[0], pc);
    // a blit, which converts to the engine's format and needs no storage usage on its texture
    VkImageBlit region = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                          .srcOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}},
                          .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                          .dstOffsets = {{(int32_t)p->out_x, (int32_t)p->out_y, 0},
                                         {(int32_t)(p->out_x + w), (int32_t)(p->out_y + h), 1}}};
    vkCmdBlitImage(cb, f->img[0], VK_IMAGE_LAYOUT_GENERAL, out->image, VK_IMAGE_LAYOUT_GENERAL, 1, &region,
                   VK_FILTER_NEAREST);
    full_barrier(cb);
    vk_texture_gpu_written_level(p->out_color, 0);
    set_state(DLSSNR_RUNNING);
    if (++N.frames == 1 || N.frames % 600 == 0)
        rt_log("dlss5: Neural Rendering active (%ux%u, depth and motion %ux%u, frames=%llu)", w, h, iw, ih,
               (unsigned long long)N.frames);
}

void vk_dlssnr_shutdown(VkCtx *c) {
    if (c && c->device) {
        for (Feature *f = N.retired, *next; f; f = next) next = f->next, free_feature(c, f);
        if (N.cur) free_feature(c, N.cur);
        if (N.params) G.free_params(N.params);
        if (N.caps) G.free_params(N.caps);
        int in_use = 0;   // Streamline shuts NGX down for both
        if (N.own_init && !vk_dlss_interposing()) G.shutdown1(c->device, &in_use);
        if (N.pipe) vkDestroyPipeline(c->device, N.pipe, NULL);
        if (N.layout) vkDestroyPipelineLayout(c->device, N.layout, NULL);
        if (N.dsl) vkDestroyDescriptorSetLayout(c->device, N.dsl, NULL);
        if (N.sampler) vkDestroySampler(c->device, N.sampler, NULL);
    }
    memset(&N, 0, sizeof N);
}
#endif
