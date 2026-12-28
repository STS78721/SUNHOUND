// Graphics and compute pipelines and descriptor layouts of the Vulkan replay. The op-stream replay (vk_exec.c)
// collects NVN state into a VkPipeState and asks for the pipeline of each draw; this file maps that state to Vulkan,
// numbers the descriptor bindings and keeps the caches.
//
// Binding model. The translator (tools/xlate/Program.cs, Ryujinx 1.3.2's SPIR-V back end) decorates every resource of a
// shader with DescriptorSet 0 and numbers the bindings of each shader from 1 in the order it meets them (Accessor
// Create*Binding); binding 0 is Ryujinx's support buffer (ResourceManager: SupportBuffer.Binding, a std140 uniform
// buffer every shader declares). The numbering is per shader, so the vertex and fragment stages of one program collide.
// The scheme here:
//   - one descriptor set, set 0, per pipeline; no push constants (Ryujinx's SPIR-V uses none);
//   - binding 0: the support buffer, one uniform buffer shared by all stages of the pipeline;
//   - vertex stage: its own bindings 1..n unchanged; fragment stage: its bindings b >= 1 move to b + n (the SPIR-V
//     Binding decorations are rewritten when the module is created); compute: its own bindings;
//   - descriptor types from the reflection: constant buffers UNIFORM_BUFFER, storage buffers STORAGE_BUFFER, textures
//     COMBINED_IMAGE_SAMPLER (UNIFORM_TEXEL_BUFFER for buffer textures, SAMPLED_IMAGE for separate ones), images
//     STORAGE_IMAGE (STORAGE_TEXEL_BUFFER for buffer images), array lengths as descriptor counts;
//   - set 0 is a push-descriptor set (VK_KHR_push_descriptor) when its descriptors fit maxPushDescriptors (32 on the RX
//     9070; a pipeline layout may hold one push set only, which rules out a set per stage); larger ones (a vertex and a
//     fragment stage near the census maxima of 15 and 27) are ordinary sets the replay allocates (VkPipeInfo.push 0).
// A fixed layout per stage combination (Ryujinx's own back end: a binding per constant buffer, storage buffer, texture
// and image slot per stage) would hold about 150 descriptors and could never be pushed, so layouts are made per distinct
// binding list and shared by every pipeline with that list; VkPipeInfo.bindings tells the replay which NVN slot feeds
// each binding.
//
// Fragment inputs the vertex stage does not write (stages are translated separately; MNG nvn_mtl.m msl_varyings) get
// outputs added to the vertex module, as Vulkan rejects such pairs, initialised to (0, 0, 0, 1) as Maxwell reads an
// unwritten output (docs/maxwell.md 1.2). The unwritten components of an output the vertex stage does write
// start at (0, 0, 0, 1) in the translator (tools/xlate/patches/0006).
//
// Pipeline key. Everything Vulkan 1.3 can take as dynamic state is dynamic: viewports and scissors with count, depth
// bias, blend constants, stencil masks and references, cull mode, front face, topology (within its class), depth and
// stencil tests and ops, depth bias enable, rasterizer discard; vertex input (VK_EXT_vertex_input_dynamic_state, else
// binding strides only); and, where VK_EXT_extended_dynamic_state3 offers them, depth clamp, polygon mode, blend enables,
// equations, write masks and alpha to coverage. The key holds the rest: shaders, target formats, sample count, topology
// class, depth clip mode, logic op and what is not dynamic on the GPU. The VkPipelineCache persists to
// pipeline-cache.bin next to totk.exe (TOTK_PIPELINE_CACHE overrides the path).
//
// Provenance: the NVN -> Vulkan enum mappings (blend factors and equations, compare functions, stencil ops), the vertex
// format table with its 3-component fallback and the pipeline cache file handling follow LAS Recomp
// runtime/nvn/vulkan/exec.c and device.c @ da35b83a (MIT, Copyright (c) 2026 Peiikai); the pipeline state the key holds
// (program, target formats, blend and write masks, vertex layout, sample count) and the varying fix-up follow
// MacNativeGames games/totk/third_party/d2r_gfx/gfx/nvn/nvn_mtl.m pso_key_fill / pso_desc / msl_varyings and its vfmt
// table @ b75be8cf (MIT, Copyright (c) 2026 jhaizhou); the binding conventions are those of Ryujinx's shader translator
// (MIT, tools/vendor/ryujinx).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "game_profile.h"
#include "gfx.h"
#include "host.h"
#include "nvn_hmap.h"
#include "platform/platform.h"
#include "tex.h"
#include "ui/menu.h"

#define LOG_ONCE(...) do { static volatile int32_t once_; if (!plat_xchg32(&once_, 1)) rt_log(__VA_ARGS__); } while (0)

enum { SPV_OP_ENTRY_POINT = 15, SPV_OP_TYPE_INT = 21, SPV_OP_TYPE_FLOAT = 22, SPV_OP_TYPE_VECTOR = 23,
       SPV_OP_TYPE_POINTER = 32, SPV_OP_CONSTANT = 43, SPV_OP_CONSTANT_COMPOSITE = 44,
       SPV_OP_CONSTANT_NULL = 46, SPV_OP_FUNCTION = 54, SPV_OP_VARIABLE = 59,
       SPV_OP_DECORATE = 71, SPV_DEC_BUILTIN = 11, SPV_DEC_LOCATION = 30, SPV_DEC_INDEX = 32, SPV_DEC_BINDING = 33, SPV_DEC_DESCRIPTOR_SET = 34,
       SPV_SC_OUTPUT = 3 };

#define MAX_BINDINGS 128
#define PIPE_BUCKETS 4096
#define LAYOUT_BUCKETS 256

// ---- device capabilities and the pipeline cache (set up on first use, under P.lock)

static struct {
    PlatMutex lock;
    volatile int32_t ready;
    VkDevice device;
    VkPipelineCache cache;
    uint32_t max_push;
    uint32_t max_stage_samplers;       // maxPerStageDescriptorSamplers: a push set stays within it (push_fits)
    int indep;                         // stage-independent layouts (vk_caps.gpl): vertex set 0, fragment set 1
    int push_stage;                    // GFX_STAGE_* whose set is pushed with independent layouts
    int gpl;                           // draws whose pipeline is building get a fast-linked one (vk_caps.gpl)
    struct { uint64_t links, wlinks, dlinks, requeued, link_fail, defer, lib_n[4], lib_fail, swaps, slow, pre_used[4]; double link_ms, link_max, lib_ms[4], lib_max[4], dlink_ms, dlink_max; } g;
    int vs_outs_all;                   // TOTK_VS_OUTS: 0 union of paired fragment inputs, 1 (all) all 32 output locations
    int dyn_vi, dyn_clamp, dyn_poly, dyn_blend_en, dyn_blend_eq, dyn_wmask, dyn_a2c;
    int f_logic_op, f_depth_clamp, f_fill_non_solid, f_dual_src;
    int f_geometry, f_tess, f_vertex_stores, f_gs_point_size, f_clip, f_cull, f_multi_viewport;
    uint32_t smem_limit;
    int pv_last;                       // provokingVertexLast enabled: NVN's default is the last vertex
    VkShaderStageFlags sg32_stages;    // stages that accept requiredSubgroupSize = 32 (0: not available)
    VkShaderStageFlags subgroup_stages;
    VkSubgroupFeatureFlags subgroup_operations;
    VkDynamicState dyn[32];
    uint32_t n_dyn;
    PFN_vkCmdPushDescriptorSetKHR push;
    int tpl;                           // descriptor update templates on (make_tpl)
    PFN_vkCreateDescriptorUpdateTemplate tpl_create;
    PFN_vkDestroyDescriptorUpdateTemplate tpl_destroy;
    PFN_vkUpdateDescriptorSetWithTemplate tpl_update;
    PFN_vkCmdPushDescriptorSetWithTemplateKHR tpl_push;
    PFN_vkCmdSetVertexInputEXT set_vi;
    PFN_vkCmdSetDepthClampEnableEXT set_clamp;
    PFN_vkCmdSetPolygonModeEXT set_poly;
    PFN_vkCmdSetColorBlendEnableEXT set_blend_en;
    PFN_vkCmdSetColorBlendEquationEXT set_blend_eq;
    PFN_vkCmdSetColorWriteMaskEXT set_wmask;
    PFN_vkCmdSetAlphaToCoverageEnableEXT set_a2c;
    char cache_path[PLAT_PATH_MAX * 2];
    int skip_cache_save;               // skip vkGetPipelineCacheData (Intel driver safety or PIPELINE_CACHE=off)
    VkPipeStats stats;
} P = {.lock = PLAT_MUTEX_INIT};

// Reader-writer guard around P.cache: pipeline workers hold shared (concurrent compiles stay lock-free against each
// other), while vkGetPipelineCacheData / vkDestroyPipelineCache hold exclusive (prevents driver races on Intel Arc).
static PlatMutex cache_rw = PLAT_MUTEX_INIT;

typedef struct Layout {
    struct Layout *next;
    uint64_t hash;
    VkDescriptorSetLayout set;
    VkPipelineLayout layout;
    int push;
    uint32_t n;
    VkDescriptorSetLayout set1;        // independent layouts: the fragment set (set 1); VK_NULL_HANDLE otherwise
    int push1;                         // set 1 is a push-descriptor set
    uint32_t n0;                       // independent layouts: b[0..n0) are set 0, the rest set 1
    VkPipelineLayout half[2];          // GPL libraries: {set 0, null}, {null, set 1} (made on first use)
    VkDescriptorUpdateTemplate tpl[2]; // per set (make_tpl); VK_NULL_HANDLE: written with write structs
    VkDescriptorSetLayoutBinding b[];
} Layout;

typedef struct Pipe {
    struct Pipe *next;
    uint64_t hash;
    VkPipeInfo info;
    VkPipeBinding *bindings;
    int building;                      // a background job owns info.pipeline (under P.lock)
    struct Job *job;                   // that job while building
    const struct Layout *lay;          // graphics: the layout it was entered with
    VkPipeline fast;                   // GPL: the fast-linked pipeline (kept until shutdown: recorded draws use it)
    uint8_t fast_tried;
    size_t key_size;
    uint8_t key[];
} Pipe;

static Layout *layouts[LAYOUT_BUCKETS];
static Pipe *pipes[PIPE_BUCKETS];

static uint64_t fnv(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = p;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}
#define FNV0 0xcbf29ce484222325ull

// Hash of a pipeline table key, 8 bytes per step: a draw hashes its whole GKey, and byte-wise FNV over it cost more
// than the lookup. Only the in-memory table uses it; the key file keeps fnv.
static uint64_t key_hash(const void *k, size_t n) { return nvn_hm_hash(k, (uint32_t)n); }

// The cache file lives next to totk.exe, so every build dir (the main build and each private fork) has its own:
// forks that shared build\v121's cache broke each other's runs (2026-10-22).
static void cache_path_init(const VkCtx *c) {
    P.skip_cache_save = 0;
    const char *cfg_path = cfg_get("TOTK_PIPELINE_CACHE");
    if (cfg_path && *cfg_path) {
        if (!strcmp(cfg_path, "0") || !strcmp(cfg_path, "off") || !strcmp(cfg_path, "none")) {
            P.cache_path[0] = 0;
            P.skip_cache_save = 1;
            rt_log("vk_pipeline: disk pipeline cache disabled (PIPELINE_CACHE=%s)", cfg_path);
            return;
        }
        if (strlen(cfg_path) < sizeof P.cache_path) {
            strcpy(P.cache_path, cfg_path);
            return;
        }
    }
    if (c && c->gpu_is_intel) {
        // Intel Windows Vulkan drivers (igvk64.dll) can access-violate inside vkGetPipelineCacheData when
        // serializing GPL/compute pipeline caches, and Intel already maintains its own on-disk shader cache.
        P.skip_cache_save = 1;
        rt_log("vk_pipeline: Intel Vulkan driver detected; using driver disk cache (skipping vkGetPipelineCacheData)");
    }
    P.cache_path[0] = 0;
    char exe[PLAT_PATH_MAX * 2];
    int n = plat_exe_path(exe, sizeof exe);
    if (!n || n >= sizeof exe) return;
    char *cut = plat_last_sep(exe);
    if (!cut) return;
    *cut = 0;
    snprintf(P.cache_path, sizeof P.cache_path, "%s/pipeline-cache.bin", exe);
}

// Cache data whose header names another device or driver is dropped before Vulkan sees it.
static void cache_load(VkCtx *c) {
    cache_path_init(c);
    void *data = NULL;
    size_t size = 0;
    FILE *f = (!P.skip_cache_save && P.cache_path[0]) ? fopen(P.cache_path, "rb") : NULL;
    if (f) {
        fseek(f, 0, SEEK_END);
        long len = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (len > (long)sizeof(VkPipelineCacheHeaderVersionOne) && (data = malloc((size_t)len)) &&
            fread(data, 1, (size_t)len, f) == (size_t)len)
            size = (size_t)len;
        fclose(f);
        VkPipelineCacheHeaderVersionOne h;
        if (size) memcpy(&h, data, sizeof h);
        if (size && (h.headerVersion != VK_PIPELINE_CACHE_HEADER_VERSION_ONE || h.vendorID != c->props.vendorID ||
                     h.deviceID != c->props.deviceID || memcmp(h.pipelineCacheUUID, c->props.pipelineCacheUUID, VK_UUID_SIZE))) {
            rt_log("vk_pipeline: %s was written by another device or driver; starting empty", P.cache_path);
            size = 0;
        }
    }
    VkPipelineCacheCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, .initialDataSize = size,
                                    .pInitialData = size ? data : NULL};
    if (vkCreatePipelineCache(c->device, &ci, NULL, &P.cache) != VK_SUCCESS) {
        ci.initialDataSize = 0, ci.pInitialData = NULL;
        if (vkCreatePipelineCache(c->device, &ci, NULL, &P.cache) != VK_SUCCESS) P.cache = VK_NULL_HANDLE;
    }
    free(data);
}

static void keys_open(void);
static void prebuild_start(void);

static int ensure_init(void) {
    if (P.ready) return 1;
    if (!vk_init()) return 0;
    plat_mutex_lock(&P.lock);
    if (P.ready) {
        plat_mutex_unlock(&P.lock);
        return 1;
    }
    VkCtx *c = vk_ctx();
    P.device = c->device;
    VkPhysicalDevicePushDescriptorPropertiesKHR pd = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &pd};
    vkGetPhysicalDeviceProperties2(c->phys, &p2);
    P.max_push = pd.maxPushDescriptors;
    P.max_stage_samplers = p2.properties.limits.maxPerStageDescriptorSamplers;
    uint32_t smem_limit = p2.properties.limits.maxComputeSharedMemorySize;
    const char *se = cfg_get("TOTK_VK_SHARED_LIMIT");
    if (se && *se) {
        unsigned long v = strtoul(se, NULL, 0);
        if (v >= 1024 && v < smem_limit) smem_limit = (uint32_t)v;
    }
    P.smem_limit = smem_limit;
    P.indep = vk_caps.gpl;
    P.gpl = vk_caps.gpl;
    rt_log(P.gpl ? "vk_pipeline: graphics pipeline library on: a draw whose pipeline is building gets a fast-linked one, "
                   "the optimised build replaces it when done"
                 : "vk_pipeline: graphics pipeline library off: draws wait for or skip pipelines that are building");
    const char *ps = cfg_get("TOTK_PUSH_STAGE"), *vo = cfg_get("TOTK_VS_OUTS");
    P.push_stage = ps && !strcmp(ps, "fs") ? GFX_STAGE_FS : GFX_STAGE_VS;
    P.vs_outs_all = vo && !strcmp(vo, "all");
    if (P.indep) rt_log("vk_pipeline: stage-independent layouts: vertex set 0, fragment set 1, %s set pushed; vertex outputs: %s",
                        P.push_stage == GFX_STAGE_VS ? "vertex" : "fragment", P.vs_outs_all ? "all 32 locations" : "union of paired fragment inputs");
    // vk_device.c enables every feature the GPU reports in this chain, so the query tells what is enabled.
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT e3 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT};
    VkPhysicalDeviceProvokingVertexFeaturesEXT pvf = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT,
                                                      .pNext = c->has_eds3 ? &e3 : NULL};
    VkPhysicalDeviceVulkan13Features v13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
                                            .pNext = c->has_provoking_vertex ? (void *)&pvf : (c->has_eds3 ? (void *)&e3 : NULL)};
    VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v13};
    vkGetPhysicalDeviceFeatures2(c->phys, &f2);
    VkPhysicalDeviceSubgroupProperties subgroup = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 subgroup_properties = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &subgroup};
    vkGetPhysicalDeviceProperties2(c->phys, &subgroup_properties);
    P.subgroup_stages = subgroup.supportedStages;
    P.subgroup_operations = subgroup.supportedOperations;
    P.pv_last = c->has_provoking_vertex && pvf.provokingVertexLast;
    if (!P.pv_last) rt_log("vk_pipeline: provokingVertexLast unavailable: flat outputs come from the first vertex (NVN: last)");
    // Maxwell warps have 32 lanes; the translator assumes it (maxwell.md 3.4). Pin 32 where the driver allows it.
    if (v13.subgroupSizeControl) {
        VkPhysicalDeviceVulkan13Properties p13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
        VkPhysicalDeviceProperties2 q2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &p13};
        vkGetPhysicalDeviceProperties2(c->phys, &q2);
        P.sg32_stages = vk_caps.sg_pin_stages;   // vk_caps.c: 32 unless TOTK_VK_SUBGROUP; 0 without the pin
        rt_log("vk_pipeline: subgroup size %u-%u, requiredSubgroupSizeStages %#x, pinning %u on %#x", p13.minSubgroupSize,
               p13.maxSubgroupSize, (unsigned)p13.requiredSubgroupSizeStages, vk_caps.sg_size, (unsigned)P.sg32_stages);
    }
    P.f_logic_op = f2.features.logicOp;
    P.f_depth_clamp = f2.features.depthClamp;
    P.f_fill_non_solid = f2.features.fillModeNonSolid;
    P.f_dual_src = f2.features.dualSrcBlend;
    P.f_geometry = f2.features.geometryShader;
    P.f_tess = f2.features.tessellationShader;
    P.f_vertex_stores = f2.features.vertexPipelineStoresAndAtomics;
    P.f_gs_point_size = f2.features.shaderTessellationAndGeometryPointSize;
    P.f_clip = f2.features.shaderClipDistance;
    P.f_cull = f2.features.shaderCullDistance;
    P.f_multi_viewport = f2.features.multiViewport;
#define PROC(field, name) (P.field = (void *)vkGetDeviceProcAddr(c->device, name))
    PROC(push, "vkCmdPushDescriptorSetKHR");
    // Descriptor update templates (core 1.1; the push variant comes with VK_KHR_push_descriptor on 1.1): the driver
    // walks a layout prepared when the layout is made instead of parsing write structs every draw (DXVK does so for the
    // same reason). TOTK_DESC_TEMPLATE=0 keeps the write structs.
    if (!cfg_bool("TOTK_DESC_TEMPLATE")) {
        rt_log("vk_pipeline: descriptor update templates off (TOTK_DESC_TEMPLATE=0)");
    } else if (c->props.apiVersion >= VK_API_VERSION_1_1 && PROC(tpl_create, "vkCreateDescriptorUpdateTemplate") &&
               PROC(tpl_destroy, "vkDestroyDescriptorUpdateTemplate") && PROC(tpl_update, "vkUpdateDescriptorSetWithTemplate")) {
        P.tpl = 1;
        if (!PROC(tpl_push, "vkCmdPushDescriptorSetWithTemplateKHR"))
            rt_log("vk_pipeline: vkCmdPushDescriptorSetWithTemplateKHR missing: push sets are written with write structs");
    } else {
        rt_log("vk_pipeline: descriptor update templates unavailable: sets are written with write structs");
    }
    // TOTK_VK_DYN_VERTEX=0/1 forces dynamic vertex input off or on. Default off on Intel's frozen Windows driver for its
    // older integrated GPUs (UHD 630, Ice Lake: Vulkan 1.3.215 and older), which draws nothing with it; LAS Recomp
    // turns it off there for the same reason.
    const char *dv = cfg_get("TOTK_VK_DYN_VERTEX");   // no fixed default: it depends on the GPU, see above
    int intel_legacy = c->props.vendorID == 0x8086 && c->props.apiVersion <= VK_MAKE_API_VERSION(0, 1, 3, 215);
    int dv_on = dv && *dv ? strcmp(dv, "0") != 0 : !intel_legacy;
    P.dyn_vi = dv_on && c->has_vertex_input_dynamic_state && PROC(set_vi, "vkCmdSetVertexInputEXT");
    if (!dv_on && c->has_vertex_input_dynamic_state)
        rt_log("vk_pipeline: dynamic vertex input off (%s)", dv && *dv ? "TOTK_VK_DYN_VERTEX=0" : "Intel's older Windows driver draws nothing with it");
    if (c->has_eds3) {
        P.dyn_clamp = e3.extendedDynamicState3DepthClampEnable && P.f_depth_clamp && PROC(set_clamp, "vkCmdSetDepthClampEnableEXT");
        P.dyn_poly = e3.extendedDynamicState3PolygonMode && PROC(set_poly, "vkCmdSetPolygonModeEXT");
        P.dyn_blend_en = e3.extendedDynamicState3ColorBlendEnable && PROC(set_blend_en, "vkCmdSetColorBlendEnableEXT");
        P.dyn_blend_eq = e3.extendedDynamicState3ColorBlendEquation && PROC(set_blend_eq, "vkCmdSetColorBlendEquationEXT");
        P.dyn_wmask = e3.extendedDynamicState3ColorWriteMask && PROC(set_wmask, "vkCmdSetColorWriteMaskEXT");
        P.dyn_a2c = e3.extendedDynamicState3AlphaToCoverageEnable && PROC(set_a2c, "vkCmdSetAlphaToCoverageEnableEXT");
    }
    // TOTK_VK_DYN_A2C=0/1 forces dynamic alpha to coverage off or on. Default off on AMD's Windows driver branch for
    // RDNA 2 and older (vk_caps.amd_sc), which applies alpha to coverage while the dynamic state says off: on an RX 590
    // (24.9.1) TotK, which never turns it on, drew Link and the NPCs with depth but no colour (black silhouettes) and
    // dithered other surfaces into checkerboards (issue #67, RX 470/570/580). Taken out of the dynamic state, it goes
    // into the pipeline key and the characters draw.
    const char *da = cfg_get("TOTK_VK_DYN_A2C");   // no fixed default: it depends on the driver, see above
    int da_on = da && *da ? strcmp(da, "0") != 0 : !vk_caps.amd_sc;
    if (!da_on && P.dyn_a2c) {
        P.dyn_a2c = 0;
        rt_log("vk_pipeline: dynamic alpha to coverage off (%s)", da && *da ? "TOTK_VK_DYN_A2C=0" : "AMD's driver for RDNA 2 and older");
    }
#undef PROC
    static const VkDynamicState core[] = {
        VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT, VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT, VK_DYNAMIC_STATE_DEPTH_BIAS,
        VK_DYNAMIC_STATE_BLEND_CONSTANTS, VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK, VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
        VK_DYNAMIC_STATE_STENCIL_REFERENCE, VK_DYNAMIC_STATE_CULL_MODE, VK_DYNAMIC_STATE_FRONT_FACE,
        VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY, VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE, VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_COMPARE_OP, VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE, VK_DYNAMIC_STATE_STENCIL_OP,
        VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE, VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE,
        VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE};
    P.n_dyn = 0;
    for (size_t i = 0; i < sizeof core / sizeof *core; i++) P.dyn[P.n_dyn++] = core[i];
    P.dyn[P.n_dyn++] = P.dyn_vi ? VK_DYNAMIC_STATE_VERTEX_INPUT_EXT : VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE;
    if (P.dyn_clamp) P.dyn[P.n_dyn++] = VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT;
    if (P.dyn_poly) P.dyn[P.n_dyn++] = VK_DYNAMIC_STATE_POLYGON_MODE_EXT;
    if (P.dyn_blend_en) P.dyn[P.n_dyn++] = VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT;
    if (P.dyn_blend_eq) P.dyn[P.n_dyn++] = VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT;
    if (P.dyn_wmask) P.dyn[P.n_dyn++] = VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT;
    if (P.dyn_a2c) P.dyn[P.n_dyn++] = VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT;
    cache_load(c);
    rt_log("vk_pipeline: max push descriptors %u; dynamic vertex input %d, depth clamp %d, polygon mode %d, blend enable %d, "
           "blend equation %d, write mask %d, alpha to coverage %d; cache %s",
           P.max_push, P.dyn_vi, P.dyn_clamp, P.dyn_poly, P.dyn_blend_en, P.dyn_blend_eq, P.dyn_wmask, P.dyn_a2c,
           P.cache_path[0] ? P.cache_path : "<memory only>");
    keys_open();
    plat_xchg32(&P.ready, 1);
    plat_mutex_unlock(&P.lock);
    prebuild_start();
    return 1;
}

// ---- NVN -> Vulkan mappings (LAS Recomp exec.c blend_factor, blend_op, compare_fn, stencil_op)

static VkBlendFactor blend_factor(unsigned f) {
    switch (f) {
    case 1: return VK_BLEND_FACTOR_ZERO;
    case 2: return VK_BLEND_FACTOR_ONE;
    case 3: return VK_BLEND_FACTOR_SRC_COLOR;
    case 4: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case 5: return VK_BLEND_FACTOR_SRC_ALPHA;
    case 6: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case 7: return VK_BLEND_FACTOR_DST_ALPHA;
    case 8: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case 9: return VK_BLEND_FACTOR_DST_COLOR;
    case 10: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case 11: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    case 0x10: return VK_BLEND_FACTOR_SRC1_COLOR;
    case 0x11: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
    case 0x12: return VK_BLEND_FACTOR_SRC1_ALPHA;
    case 0x13: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
    case 0x61: return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case 0x62: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case 0x63: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
    case 0x64: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    default: LOG_ONCE("vk_pipeline: unknown NVN blend factor %#x, using ONE", f); return VK_BLEND_FACTOR_ONE;
    }
}

static VkBlendOp blend_op(unsigned e) {
    switch (e) {
    case 2: return VK_BLEND_OP_SUBTRACT;
    case 3: return VK_BLEND_OP_REVERSE_SUBTRACT;
    case 4: return VK_BLEND_OP_MIN;
    case 5: return VK_BLEND_OP_MAX;
    default: return VK_BLEND_OP_ADD;
    }
}

// NVN_DEPTH_FUNC_* / NVN_STENCIL_FUNC_* are NEVER = 1 .. ALWAYS = 8 in VkCompareOp order.
static VkCompareOp compare_op(unsigned f) { return f >= 1 && f <= 8 ? (VkCompareOp)(f - 1) : VK_COMPARE_OP_ALWAYS; }
// NVN_STENCIL_OP_* are KEEP = 1 .. DECR_WRAP = 8 in VkStencilOp order.
static VkStencilOp stencil_op(unsigned o) { return o >= 1 && o <= 8 ? (VkStencilOp)(o - 1) : VK_STENCIL_OP_KEEP; }
// NVN_POLYGON_MODE_POINT/LINE/FILL = 0/1/2, VkPolygonMode FILL/LINE/POINT = 0/1/2.
static VkPolygonMode polygon_mode(unsigned m) {
    if (!P.f_fill_non_solid || m > 2) return VK_POLYGON_MODE_FILL;
    return (VkPolygonMode)(2 - m);
}

VkPrimitiveTopology vk_pipeline_topology(int prim) {
    switch (prim) {
    case NVN_DRAW_PRIMITIVE_POINTS: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    case NVN_DRAW_PRIMITIVE_LINES: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    case NVN_DRAW_PRIMITIVE_LINE_LOOP:
    case NVN_DRAW_PRIMITIVE_LINE_STRIP: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
    case NVN_DRAW_PRIMITIVE_TRIANGLE_STRIP:
    case NVN_DRAW_PRIMITIVE_QUAD_STRIP: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;   // same triangles, same coverage
    case NVN_DRAW_PRIMITIVE_TRIANGLE_FAN:
    case NVN_DRAW_PRIMITIVE_POLYGON: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
    case NVN_DRAW_PRIMITIVE_LINES_ADJACENCY: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY;
    case NVN_DRAW_PRIMITIVE_LINE_STRIP_ADJACENCY: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
    case NVN_DRAW_PRIMITIVE_TRIANGLES_ADJACENCY: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
    case NVN_DRAW_PRIMITIVE_TRIANGLE_STRIP_ADJACENCY: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
    case NVN_DRAW_PRIMITIVE_PATCHES: return VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
    default: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;   // TRIANGLES; QUADS after the replay's index rewrite
    }
}

int vk_geometry_supported(void) { return P.f_geometry; }

// Topology class (a pipeline's static topology only fixes the class): 0 point, 1 line, 2 triangle, 3 patch.
uint8_t vk_geometry_input(uint32_t primitive) {
    // Vulkan Geometry Shading: these list/strip forms have the same GS input
    // primitive, including adjacency. Rewritten NVN forms have no proven GS ABI.
    switch (primitive) {
    case NVN_DRAW_PRIMITIVE_POINTS: return GFX_GEOMETRY_POINTS;
    case NVN_DRAW_PRIMITIVE_LINES:
    case NVN_DRAW_PRIMITIVE_LINE_STRIP: return GFX_GEOMETRY_LINES;
    case NVN_DRAW_PRIMITIVE_LINES_ADJACENCY:
    case NVN_DRAW_PRIMITIVE_LINE_STRIP_ADJACENCY: return GFX_GEOMETRY_LINES_ADJACENCY;
    case NVN_DRAW_PRIMITIVE_TRIANGLES:
    case NVN_DRAW_PRIMITIVE_TRIANGLE_STRIP:
    case NVN_DRAW_PRIMITIVE_TRIANGLE_FAN: return GFX_GEOMETRY_TRIANGLES;
    case NVN_DRAW_PRIMITIVE_TRIANGLES_ADJACENCY:
    case NVN_DRAW_PRIMITIVE_TRIANGLE_STRIP_ADJACENCY: return GFX_GEOMETRY_TRIANGLES_ADJACENCY;
    default: return GFX_GEOMETRY_NONE;
    }
}

static int topology_class(VkPrimitiveTopology t) {
    switch (t) {
    case VK_PRIMITIVE_TOPOLOGY_POINT_LIST: return 0;
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY: return 1;
    case VK_PRIMITIVE_TOPOLOGY_PATCH_LIST: return 3;
    default: return 2;
    }
}

int vk_pipeline_tex_type(int target) {
    switch (target) {
    case NVN_TEXTURE_TARGET_1D: return GFX_TEX_1D;
    case NVN_TEXTURE_TARGET_3D: return GFX_TEX_3D;
    case NVN_TEXTURE_TARGET_1D_ARRAY: return GFX_TEX_1D_ARRAY;
    case NVN_TEXTURE_TARGET_2D_ARRAY: return GFX_TEX_2D_ARRAY;
    case NVN_TEXTURE_TARGET_2D_MULTISAMPLE: return GFX_TEX_2D_MS;
    case NVN_TEXTURE_TARGET_2D_MULTISAMPLE_ARRAY: return GFX_TEX_2D_MS_ARRAY;
    case NVN_TEXTURE_TARGET_CUBEMAP: return GFX_TEX_CUBE;
    case NVN_TEXTURE_TARGET_CUBEMAP_ARRAY: return GFX_TEX_CUBE_ARRAY;
    case NVN_TEXTURE_TARGET_BUFFER: return GFX_TEX_BUFFER;
    default: return GFX_TEX_2D;   // 2D, RECTANGLE
    }
}

// Numeric type of a colour format as a shader sees it: GFX_TYPE_*.
static int format_type(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8_UINT: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8B8_UINT: case VK_FORMAT_R8G8B8A8_UINT:
    case VK_FORMAT_R16_UINT: case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16B16_UINT: case VK_FORMAT_R16G16B16A16_UINT:
    case VK_FORMAT_R32_UINT: case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32B32_UINT: case VK_FORMAT_R32G32B32A32_UINT:
    case VK_FORMAT_A2B10G10R10_UINT_PACK32: case VK_FORMAT_B8G8R8A8_UINT: case VK_FORMAT_S8_UINT:
        return GFX_TYPE_UINT;
    case VK_FORMAT_R8_SINT: case VK_FORMAT_R8G8_SINT: case VK_FORMAT_R8G8B8_SINT: case VK_FORMAT_R8G8B8A8_SINT:
    case VK_FORMAT_R16_SINT: case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R16G16B16_SINT: case VK_FORMAT_R16G16B16A16_SINT:
    case VK_FORMAT_R32_SINT: case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32B32_SINT: case VK_FORMAT_R32G32B32A32_SINT:
    case VK_FORMAT_A2B10G10R10_SINT_PACK32: case VK_FORMAT_B8G8R8A8_SINT:
        return GFX_TYPE_SINT;
    default: return GFX_TYPE_FLOAT;
    }
}

// Optimal-tiling (o = 1) or buffer (o = 0) features of a core format, cached.
static VkFormatFeatureFlags format_features(VkFormat f, int optimal) {
    static VkFormatFeatureFlags known[2][256];
    static uint8_t have[2][256];
    VkCtx *c = vk_ctx();
    if (!c) return 0;
    if ((unsigned)f < 256 && have[optimal][f]) return known[optimal][f];
    VkFormatProperties p;
    vkGetPhysicalDeviceFormatProperties(c->phys, f, &p);
    VkFormatFeatureFlags r = optimal ? p.optimalTilingFeatures : p.bufferFeatures;
    if ((unsigned)f < 256) known[optimal][f] = r, have[optimal][f] = 1;
    return r;
}

// Vertex attribute formats by NVNformat (LAS Recomp exec.c vertex_format; MNG nvn_mtl.m vfmt for the TotK additions).
typedef struct { VkFormat vk; uint8_t type; } VtxFmt;
#define F(v) {VK_FORMAT_##v, GFX_TYPE_FLOAT}
#define U(v) {VK_FORMAT_##v, GFX_TYPE_UINT}
#define I(v) {VK_FORMAT_##v, GFX_TYPE_SINT}
static const VtxFmt vtx_formats[0x9B] = {
    [0x01] = F(R8_UNORM), [0x02] = F(R8_SNORM), [0x03] = U(R8_UINT), [0x04] = I(R8_SINT), [0x05] = F(R16_SFLOAT),
    [0x06] = F(R16_UNORM), [0x07] = F(R16_SNORM), [0x08] = U(R16_UINT), [0x09] = I(R16_SINT), [0x0A] = F(R32_SFLOAT),
    [0x0B] = U(R32_UINT), [0x0C] = I(R32_SINT), [0x0D] = F(R8G8_UNORM), [0x0E] = F(R8G8_SNORM), [0x0F] = U(R8G8_UINT),
    [0x10] = I(R8G8_SINT), [0x11] = F(R16G16_SFLOAT), [0x12] = F(R16G16_UNORM), [0x13] = F(R16G16_SNORM),
    [0x14] = U(R16G16_UINT), [0x15] = I(R16G16_SINT), [0x16] = F(R32G32_SFLOAT), [0x17] = U(R32G32_UINT),
    [0x18] = I(R32G32_SINT), [0x19] = F(R8G8B8_UNORM), [0x1A] = F(R8G8B8_SNORM), [0x1B] = U(R8G8B8_UINT),
    [0x1C] = I(R8G8B8_SINT), [0x1D] = F(R16G16B16_SFLOAT), [0x1E] = F(R16G16B16_UNORM), [0x1F] = F(R16G16B16_SNORM),
    [0x20] = U(R16G16B16_UINT), [0x21] = I(R16G16B16_SINT), [0x22] = F(R32G32B32_SFLOAT), [0x23] = U(R32G32B32_UINT),
    [0x24] = I(R32G32B32_SINT), [0x25] = F(R8G8B8A8_UNORM), [0x26] = F(R8G8B8A8_SNORM), [0x27] = U(R8G8B8A8_UINT),
    [0x28] = I(R8G8B8A8_SINT), [0x29] = F(R16G16B16A16_SFLOAT), [0x2A] = F(R16G16B16A16_UNORM),
    [0x2B] = F(R16G16B16A16_SNORM), [0x2C] = U(R16G16B16A16_UINT), [0x2D] = I(R16G16B16A16_SINT),
    [0x2E] = F(R32G32B32A32_SFLOAT), [0x2F] = U(R32G32B32A32_UINT), [0x30] = I(R32G32B32A32_SINT),
    [0x3D] = F(A2B10G10R10_UNORM_PACK32), [0x3E] = U(A2B10G10R10_UINT_PACK32), [0x3F] = F(B10G11R11_UFLOAT_PACK32),
    // *_UI2F / *_I2F: integer data read as float; the 8- and 16-bit ones are Vulkan's SCALED formats
    [0x51] = F(R8_USCALED), [0x52] = F(R8_SSCALED), [0x53] = F(R16_USCALED), [0x54] = F(R16_SSCALED),
    [0x57] = F(R8G8_USCALED), [0x58] = F(R8G8_SSCALED), [0x59] = F(R16G16_USCALED), [0x5A] = F(R16G16_SSCALED),
    [0x5D] = F(R8G8B8_USCALED), [0x5E] = F(R8G8B8_SSCALED), [0x5F] = F(R16G16B16_USCALED), [0x60] = F(R16G16B16_SSCALED),
    [0x63] = F(R8G8B8A8_USCALED), [0x64] = F(R8G8B8A8_SSCALED), [0x65] = F(R16G16B16A16_USCALED),
    [0x66] = F(R16G16B16A16_SSCALED),
    // 32-bit ones have no SCALED format: read as integers (values are not converted; logged when used)
    [0x55] = U(R32_UINT), [0x56] = I(R32_SINT), [0x5B] = U(R32G32_UINT), [0x5C] = I(R32G32_SINT),
    [0x61] = U(R32G32B32_UINT), [0x62] = I(R32G32B32_SINT), [0x67] = U(R32G32B32A32_UINT), [0x68] = I(R32G32B32A32_SINT),
    [0x69] = F(A2B10G10R10_SNORM_PACK32), [0x6A] = I(A2B10G10R10_SINT_PACK32), [0x6B] = F(A2B10G10R10_USCALED_PACK32),
    [0x6C] = F(A2B10G10R10_SSCALED_PACK32), [0x9A] = F(B8G8R8A8_UNORM),
};
#undef F
#undef U
#undef I

// 3-component 8/16-bit formats are not vertex formats on every GPU: read 4 components (LAS vertex_format_supported).
static VkFormat widen(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8G8B8_UNORM: return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_R8G8B8_SNORM: return VK_FORMAT_R8G8B8A8_SNORM;
    case VK_FORMAT_R8G8B8_UINT: return VK_FORMAT_R8G8B8A8_UINT;
    case VK_FORMAT_R8G8B8_SINT: return VK_FORMAT_R8G8B8A8_SINT;
    case VK_FORMAT_R8G8B8_USCALED: return VK_FORMAT_R8G8B8A8_USCALED;
    case VK_FORMAT_R8G8B8_SSCALED: return VK_FORMAT_R8G8B8A8_SSCALED;
    case VK_FORMAT_R16G16B16_SFLOAT: return VK_FORMAT_R16G16B16A16_SFLOAT;
    case VK_FORMAT_R16G16B16_UNORM: return VK_FORMAT_R16G16B16A16_UNORM;
    case VK_FORMAT_R16G16B16_SNORM: return VK_FORMAT_R16G16B16A16_SNORM;
    case VK_FORMAT_R16G16B16_UINT: return VK_FORMAT_R16G16B16A16_UINT;
    case VK_FORMAT_R16G16B16_SINT: return VK_FORMAT_R16G16B16A16_SINT;
    case VK_FORMAT_R16G16B16_USCALED: return VK_FORMAT_R16G16B16A16_USCALED;
    case VK_FORMAT_R16G16B16_SSCALED: return VK_FORMAT_R16G16B16A16_SSCALED;
    default: return VK_FORMAT_UNDEFINED;
    }
}

VkFormat vk_vertex_format(int nvn_format, int *type) {
    if (type) *type = GFX_TYPE_FLOAT;
    if (nvn_format <= 0 || nvn_format >= (int)(sizeof vtx_formats / sizeof *vtx_formats)) return VK_FORMAT_UNDEFINED;
    const VtxFmt *v = &vtx_formats[nvn_format];
    if (v->vk == VK_FORMAT_UNDEFINED) return VK_FORMAT_UNDEFINED;
    if (type) *type = v->type;
    if ((nvn_format >= 0x55 && nvn_format <= 0x68) && v->type != GFX_TYPE_FLOAT)
        LOG_ONCE("vk_pipeline: 32-bit *_UI2F/*_I2F vertex formats are read as integers (first: %#x)", nvn_format);
    VkFormat f = v->vk;
    if (vk_ctx() && !(format_features(f, 0) & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT)) {
        VkFormat w = widen(f);
        if (w == VK_FORMAT_UNDEFINED || !(format_features(w, 0) & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT)) {
            LOG_ONCE("vk_pipeline: vertex format %d (NVN %#x) unsupported", (int)f, nvn_format);
            return VK_FORMAT_UNDEFINED;
        }
        LOG_ONCE("vk_pipeline: vertex format %d unsupported, read as 4 components (first: NVN %#x)", (int)f, nvn_format);
        f = w;
    }
    return f;
}

// Attachment format of an NVN format (tex_vk_format: the format the images are created with).
static VkFormat target_format(int nvn_format, int *depth, int *stencil) {
    TexVkFormat t;
    if (depth) *depth = 0;
    if (stencil) *stencil = 0;
    if (!nvn_format || !tex_vk_format(nvn_format, &t)) return VK_FORMAT_UNDEFINED;
    if (depth) *depth = t.depth;
    if (stencil) *stencil = t.stencil;
    return t.vk;
}

void vk_pipe_state_defaults(VkPipeState *s) {
    memset(s, 0, sizeof *s);
    s->samples = 1;
    s->patch_size = 3;
    s->prim = NVN_DRAW_PRIMITIVE_TRIANGLES;
    for (int i = 0; i < 8; i++)
        s->blend[i] = (blend_st){(uint64_t)i, NVN_BLEND_FUNC_ONE, NVN_BLEND_FUNC_ZERO, NVN_BLEND_FUNC_ONE,
                                 NVN_BLEND_FUNC_ZERO, NVN_BLEND_EQUATION_ADD, NVN_BLEND_EQUATION_ADD};
    s->color = (color_st){0, NVN_LOGIC_OP_COPY, NVN_ALPHA_FUNC_ALWAYS};
    s->chmask.mask = 0xffffffffu;
    s->ms.enable = 1;
    s->poly = (poly_st){NVN_FACE_NONE, NVN_FRONT_FACE_CCW, NVN_POLYGON_MODE_FILL, 0};
    s->ds = (ds_st){0, 1, NVN_DEPTH_FUNC_LESS, 0, NVN_STENCIL_FUNC_ALWAYS, NVN_STENCIL_FUNC_ALWAYS,
                    NVN_STENCIL_OP_KEEP, NVN_STENCIL_OP_KEEP, NVN_STENCIL_OP_KEEP,
                    NVN_STENCIL_OP_KEEP, NVN_STENCIL_OP_KEEP, NVN_STENCIL_OP_KEEP};
}

void vk_pipeline_answers(const VkPipeState *s, GfxShaderAnswers *vs, GfxShaderAnswers *fs) {
    if (vs)
        for (int i = 0; i < 32; i++) {
            va_st a;
            uint32_t w = vk_pipe_vattr_word(s, i);
            memcpy(&a, &w, sizeof a);
            int type = GFX_TYPE_FLOAT;
            if (a.fmt) vk_vertex_format((int)a.fmt, &type);
            vs->attr_type[i] = (uint8_t)type;
        }
    if (fs)
        for (int i = 0; i < 8; i++) {
            VkFormat f = target_format(s->color_fmt[i], NULL, NULL);
            fs->frag_out_type[i] = (uint8_t)(f == VK_FORMAT_UNDEFINED ? GFX_TYPE_FLOAT : format_type(f));
        }
}

// ---- vertex input (pipeline state, or vkCmdSetVertexInputEXT)

typedef struct {
    uint32_t n_attr, n_bind;
    VkVertexInputAttributeDescription2EXT a[32];
    VkVertexInputBindingDescription2EXT b[17];
} VtxInput;

// An attribute the game left without a format is a fixed one on Maxwell, a single 32-bit component of 0 (deko3d
// gpu_3d_vbo.cpp binds unused attributes as IsFixed 1x32 float): it reads (0, 0, 0, 1), as Vulkan expands a
// one-component format. TOTK's foliage shaders scale wind sway by 1 - colour.w; shapes without a vertex colour
// (Brightbloom stem and leaves) must not sway, or they bend away from the parts that have one (the bulb).
static VkFormat zero_format(int type) {
    return type == GFX_TYPE_UINT ? VK_FORMAT_R32_UINT : type == GFX_TYPE_SINT ? VK_FORMAT_R32_SINT : VK_FORMAT_R32_SFLOAT;
}

// Attributes for the Locations the vertex shader reads; one without a usable NVN attribute reads VK_PIPE_ZERO_BINDING.
static void vertex_input(const VkPipeState *s, VtxInput *v) {
    GfxShaderIo io[32];
    uint32_t used = gfx_shader_inputs(s->vs, io), streams = 0;
    int zero = 0;
    memset(v, 0, sizeof *v);
    for (int l = 0; l < 32; l++) {
        if (!(used >> l & 1)) continue;
        VkVertexInputAttributeDescription2EXT *a = &v->a[v->n_attr++];
        *a = (VkVertexInputAttributeDescription2EXT){.sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT,
                                                     .location = (uint32_t)l};
        va_st va = {0};
        uint32_t w = vk_pipe_vattr_word(s, l);
        memcpy(&va, &w, sizeof va);
        VkFormat f = va.fmt ? vk_vertex_format((int)va.fmt, NULL) : VK_FORMAT_UNDEFINED;
        if (f != VK_FORMAT_UNDEFINED && va.stream < 16) {
            a->binding = va.stream, a->format = f, a->offset = va.offset;
            streams |= 1u << va.stream;
        } else {
            a->binding = VK_PIPE_ZERO_BINDING, a->format = zero_format(io[l].type);
            zero = 1;
        }
    }
    for (uint32_t b = 0; b < 16; b++) {
        if (!(streams >> b & 1)) continue;
        uint32_t div = s->vstream[b].divisor;
        if (div > 1) LOG_ONCE("vk_pipeline: instance divisor %u treated as 1 (no VK_EXT_vertex_attribute_divisor)", div);
        v->b[v->n_bind++] = (VkVertexInputBindingDescription2EXT){
            .sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT, .binding = b, .stride = s->vstream[b].stride,
            .inputRate = div ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX, .divisor = 1};
    }
    if (zero)
        v->b[v->n_bind++] = (VkVertexInputBindingDescription2EXT){
            .sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT, .binding = VK_PIPE_ZERO_BINDING,
            .stride = 0, .inputRate = VK_VERTEX_INPUT_RATE_VERTEX, .divisor = 1};
}

int vk_pipeline_vertex_input_dynamic(void) { return ensure_init() && P.dyn_vi; }

PFN_vkCmdPushDescriptorSetKHR vk_pipeline_push_fn(void) { return ensure_init() ? P.push : NULL; }
PFN_vkCmdPushDescriptorSetWithTemplateKHR vk_pipeline_push_tpl_fn(void) { return ensure_init() && P.tpl ? P.tpl_push : NULL; }
PFN_vkUpdateDescriptorSetWithTemplate vk_pipeline_update_tpl_fn(void) { return ensure_init() && P.tpl ? P.tpl_update : NULL; }

int vk_pipeline_set_indep(int on) {
    if (!ensure_init()) return 0;
    plat_mutex_lock(&P.lock);
    int was = P.indep;
    P.indep = on && vk_caps.gpl;
    plat_mutex_unlock(&P.lock);
    return was;
}

// ---- SPIR-V rewrites

// Binding decorations b >= 1 become b + off (the fragment stage's share of set 0).
static uint32_t *spirv_rebind(const uint32_t *w, uint64_t n, uint32_t off) {
    uint32_t *o = malloc(n * 4);
    if (!o) return NULL;
    memcpy(o, w, n * 4);
    for (uint64_t i = 5; i < n;) {
        uint32_t op = o[i] & 0xffff, len = o[i] >> 16;
        if (!len || i + len > n) break;
        if (op == SPV_OP_DECORATE && len >= 4 && o[i + 2] == SPV_DEC_BINDING && o[i + 3] >= 1) o[i + 3] += off;
        i += len;
    }
    return o;
}

// DescriptorSet decorations become set (the fragment stage's resources move to set 1 with independent layouts).
static uint32_t *spirv_set(const uint32_t *w, uint64_t n, uint32_t set) {
    uint32_t *o = malloc(n * 4);
    if (!o) return NULL;
    memcpy(o, w, n * 4);
    for (uint64_t i = 5; i < n;) {
        uint32_t op = o[i] & 0xffff, len = o[i] >> 16;
        if (!len || i + len > n) break;
        if (op == SPV_OP_DECORATE && len >= 4 && o[i + 2] == SPV_DEC_DESCRIPTOR_SET) o[i + 3] = set;
        i += len;
    }
    return o;
}

// Dual-source blending (docs/maxwell.md 5.6): SRC1 blend factors read the fragment shader's colour output 1,
// which Vulkan takes from Location 0, Index 1. The Output variable at Location 1 moves there, as Ryujinx declares it
// with DualSourceBlendEnable (CodeGen/Spirv/Declarations.cs); the pipeline is keyed by GKey.dsb, so only pipelines
// that blend with SRC1 get this module. NULL when the module has no Output at Location 1.
static uint32_t *spirv_dual_source(const uint32_t *w, uint64_t n, uint64_t *out_n) {
    uint32_t outs[64];
    int nout = 0;
    uint64_t at = 0;
    for (uint64_t i = 5; i < n;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > n) return NULL;
        if (op == SPV_OP_VARIABLE && len >= 4 && w[i + 3] == SPV_SC_OUTPUT && nout < 64) outs[nout++] = w[i + 2];
        i += len;
    }
    for (uint64_t i = 5; i < n && !at;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == SPV_OP_DECORATE && len == 4 && w[i + 2] == SPV_DEC_LOCATION && w[i + 3] == 1)
            for (int k = 0; k < nout; k++)
                if (outs[k] == w[i + 1]) at = i;
        i += len;
    }
    if (!at) return NULL;
    uint32_t *o = malloc((n + 4) * 4);
    if (!o) return NULL;
    memcpy(o, w, (at + 4) * 4);
    o[at + 3] = 0;
    o[at + 4] = 4u << 16 | SPV_OP_DECORATE, o[at + 5] = w[at + 1], o[at + 6] = SPV_DEC_INDEX, o[at + 7] = 1;
    memcpy(o + at + 8, w + at + 4, (n - at - 4) * 4);
    *out_n = n + 4;
    return o;
}

// Forwards active inter-stage varyings (forward_mask) through an SM86 source-passthrough geometry shader: declares
// Location L Input arrays (`T in_attrL[N]`) and Outputs (`T out_attrL`), appends both to OpEntryPoint Geometry's
// interface list, and before each OpEmitVertex copies in_attrL[k_id] -> out_attrL using the gl_in index %k_id seen
// in the preceding loop body. NULL when nothing can be forwarded or the SPIR-V layout does not match.
static uint32_t *spirv_gs_passthrough_forward(const uint32_t *w, uint64_t n, uint32_t forward_mask,
                                              const GfxShaderIo prod_io[32], uint64_t *out_n) {
    enum { OP_TYPE_VECTOR = 23, OP_TYPE_ARRAY = 28, OP_FUNCTION_END = 56, OP_LOAD = 61, OP_STORE = 62,
           OP_ACCESS_CHAIN = 65, OP_IN_BOUNDS_ACCESS_CHAIN = 66, OP_MEMBER_DECORATE = 72,
           OP_EMIT_VERTEX = 218, DEC_FLAT = 14, SC_INPUT = 1 };
    if (!w || n < 5 || !forward_mask || w[0] != 0x07230203u || !w[3] || w[3] > (1u << 20)) return NULL;
    uint32_t bound = w[3];
    uint32_t *var_loc = calloc(bound, 4), *ptr_elem = calloc(bound, 4);
    uint32_t *arr_elem = calloc(bound, 4), *arr_len = calloc(bound, 4);
    uint8_t *per_vtx_struct = calloc(bound, 1), *ptr_sc = calloc(bound, 1);
    uint32_t *o = NULL;
    int bad = !var_loc || !ptr_elem || !arr_elem || !arr_len || !per_vtx_struct || !ptr_sc;
    uint32_t scalar[3] = {0}, vec4[3] = {0}, ptr_in_v4[3] = {0}, ptr_out_v4[3] = {0};
    uint32_t gl_in_var = 0, gl_in_len_id = 0, entry = 0, emit_cnt = 0;
    uint32_t has_in = 0, has_out = 0;
    uint64_t ep_at = 0, type_at = 0, fn_at = 0;
    int in_entry = 0;
    uint32_t cur_k = 0;
    for (uint64_t i = 5; !bad && i < n;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > n) { bad = 1; break; }
        const uint32_t *a = w + i + 1;
        if (!fn_at) {
            if (!type_at && ((op >= 19 && op <= 48) || op == SPV_OP_VARIABLE)) type_at = i;
            if (op == SPV_OP_ENTRY_POINT && len >= 3 && !ep_at) {
                if (a[0] != 3) bad = 1;
                ep_at = i, entry = a[1];
            } else if (op == SPV_OP_DECORATE && len == 4 && a[1] == SPV_DEC_LOCATION && a[0] < bound) {
                var_loc[a[0]] = a[2] + 1;
            } else if (op == OP_MEMBER_DECORATE && len == 5 && a[2] == SPV_DEC_BUILTIN && a[3] == 0 && a[0] < bound) {
                per_vtx_struct[a[0]] = 1;
            } else if (op == SPV_OP_TYPE_FLOAT && len >= 3 && a[1] == 32 && a[0] < bound) {
                scalar[GFX_TYPE_FLOAT] = a[0];
            } else if (op == SPV_OP_TYPE_INT && len >= 4 && a[1] == 32 && a[0] < bound) {
                scalar[a[2] ? GFX_TYPE_SINT : GFX_TYPE_UINT] = a[0];
            } else if (op == OP_TYPE_VECTOR && len == 4 && a[2] == 4 && a[0] < bound) {
                for (int k = 0; k < 3; k++)
                    if (scalar[k] && a[1] == scalar[k]) vec4[k] = a[0];
            } else if (op == OP_TYPE_ARRAY && len == 4 && a[0] < bound) {
                arr_elem[a[0]] = a[1], arr_len[a[0]] = a[2];
            } else if (op == SPV_OP_TYPE_POINTER && len == 4 && a[0] < bound) {
                ptr_sc[a[0]] = (uint8_t)a[1], ptr_elem[a[0]] = a[2];
                for (int k = 0; k < 3; k++) {
                    if (vec4[k] && a[2] == vec4[k]) {
                        if (a[1] == SC_INPUT) ptr_in_v4[k] = a[0];
                        else if (a[1] == SPV_SC_OUTPUT) ptr_out_v4[k] = a[0];
                    }
                }
            } else if (op == SPV_OP_VARIABLE && len >= 4 && a[0] < bound && a[1] < bound) {
                if (a[2] == SC_INPUT) {
                    uint32_t pt = ptr_sc[a[0]] == SC_INPUT ? ptr_elem[a[0]] : 0;
                    if (pt < bound && arr_elem[pt] < bound && per_vtx_struct[arr_elem[pt]])
                        gl_in_var = a[1], gl_in_len_id = arr_len[pt];
                    if (var_loc[a[1]] && var_loc[a[1]] <= 32) has_in |= 1u << (var_loc[a[1]] - 1);
                } else if (a[2] == SPV_SC_OUTPUT) {
                    if (var_loc[a[1]] && var_loc[a[1]] <= 32) has_out |= 1u << (var_loc[a[1]] - 1);
                }
            } else if (op == SPV_OP_FUNCTION) {
                fn_at = i;
                in_entry = len >= 3 && a[1] == entry;
                cur_k = 0;
            }
        } else {
            if (op == SPV_OP_FUNCTION) in_entry = len >= 3 && a[1] == entry, cur_k = 0;
            else if (op == OP_FUNCTION_END) in_entry = 0, cur_k = 0;
            else if (in_entry) {
                if ((op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN) && len >= 5 && a[2] == gl_in_var && gl_in_var)
                    cur_k = a[3];
                else if (op == OP_EMIT_VERTEX) {
                    if (!cur_k) { bad = 1; break; }
                    emit_cnt++, cur_k = 0;
                }
            }
        }
        i += len;
    }
    uint32_t mask = forward_mask & ~(has_in | has_out);
    if (!bad && mask && ep_at && type_at && fn_at && gl_in_var && gl_in_len_id && emit_cnt) {
        uint8_t kind[32] = {0}, need_k[3] = {0};
        uint32_t in_var[32] = {0}, out_var[32] = {0};
        uint32_t arr_id[3] = {0}, ptr_in_arr[3] = {0};
        uint8_t emit_sc[3] = {0}, emit_v4[3] = {0}, emit_pin[3] = {0}, emit_pout[3] = {0};
        uint32_t nb = bound, n_vars = 0;
        uint64_t dec_words = 0, decl_words = 0;
        for (int l = 0; l < 32; l++) {
            if (!(mask >> l & 1)) continue;
            uint8_t k = prod_io && prod_io[l].type <= GFX_TYPE_UINT ? prod_io[l].type : GFX_TYPE_FLOAT;
            kind[l] = k, need_k[k] = 1, n_vars++;
            dec_words += 8u + (k != GFX_TYPE_FLOAT ? 6u : 0u);
        }
        for (int k = 0; k < 3; k++) {
            if (!need_k[k]) continue;
            if (!scalar[k]) scalar[k] = nb++, emit_sc[k] = 1, decl_words += (k == GFX_TYPE_FLOAT ? 3u : 4u);
            if (!vec4[k]) vec4[k] = nb++, emit_v4[k] = 1, decl_words += 4u;
            arr_id[k] = nb++, decl_words += 4u;
            ptr_in_arr[k] = nb++, decl_words += 4u;
            if (!ptr_in_v4[k]) ptr_in_v4[k] = nb++, emit_pin[k] = 1, decl_words += 4u;
            if (!ptr_out_v4[k]) ptr_out_v4[k] = nb++, emit_pout[k] = 1, decl_words += 4u;
        }
        for (int l = 0; l < 32; l++)
            if (mask >> l & 1) in_var[l] = nb++, out_var[l] = nb++, decl_words += 8u;
        uint64_t total = n + 2u * n_vars + dec_words + decl_words + (uint64_t)emit_cnt * n_vars * 12u;
        o = malloc(total * 4);
        if (o) {
            uint64_t d = 0;
            uint32_t ep_len = w[ep_at] >> 16;
            memcpy(o + d, w, ep_at * 4), d += ep_at;
            memcpy(o + d, w + ep_at, ep_len * 4);
            o[d] = (ep_len + 2u * n_vars) << 16 | SPV_OP_ENTRY_POINT;
            d += ep_len;
            for (int l = 0; l < 32; l++)
                if (mask >> l & 1) o[d++] = in_var[l], o[d++] = out_var[l];
            uint64_t after_ep = ep_at + ep_len;
            memcpy(o + d, w + after_ep, (type_at - after_ep) * 4), d += type_at - after_ep;
            for (int l = 0; l < 32; l++) {
                if (!(mask >> l & 1)) continue;
                o[d++] = 4u << 16 | SPV_OP_DECORATE, o[d++] = in_var[l], o[d++] = SPV_DEC_LOCATION, o[d++] = (uint32_t)l;
                o[d++] = 4u << 16 | SPV_OP_DECORATE, o[d++] = out_var[l], o[d++] = SPV_DEC_LOCATION, o[d++] = (uint32_t)l;
                if (kind[l] != GFX_TYPE_FLOAT) {
                    o[d++] = 3u << 16 | SPV_OP_DECORATE, o[d++] = in_var[l], o[d++] = DEC_FLAT;
                    o[d++] = 3u << 16 | SPV_OP_DECORATE, o[d++] = out_var[l], o[d++] = DEC_FLAT;
                }
            }
            memcpy(o + d, w + type_at, (fn_at - type_at) * 4), d += fn_at - type_at;
            for (int k = 0; k < 3; k++) {
                if (!need_k[k]) continue;
                if (emit_sc[k]) {
                    if (k == GFX_TYPE_FLOAT) o[d++] = 3u << 16 | SPV_OP_TYPE_FLOAT, o[d++] = scalar[k], o[d++] = 32;
                    else o[d++] = 4u << 16 | SPV_OP_TYPE_INT, o[d++] = scalar[k], o[d++] = 32, o[d++] = (k == GFX_TYPE_SINT);
                }
                if (emit_v4[k]) o[d++] = 4u << 16 | OP_TYPE_VECTOR, o[d++] = vec4[k], o[d++] = scalar[k], o[d++] = 4;
                o[d++] = 4u << 16 | OP_TYPE_ARRAY, o[d++] = arr_id[k], o[d++] = vec4[k], o[d++] = gl_in_len_id;
                o[d++] = 4u << 16 | SPV_OP_TYPE_POINTER, o[d++] = ptr_in_arr[k], o[d++] = SC_INPUT, o[d++] = arr_id[k];
                if (emit_pin[k]) o[d++] = 4u << 16 | SPV_OP_TYPE_POINTER, o[d++] = ptr_in_v4[k], o[d++] = SC_INPUT, o[d++] = vec4[k];
                if (emit_pout[k]) o[d++] = 4u << 16 | SPV_OP_TYPE_POINTER, o[d++] = ptr_out_v4[k], o[d++] = SPV_SC_OUTPUT, o[d++] = vec4[k];
            }
            for (int l = 0; l < 32; l++) {
                if (!(mask >> l & 1)) continue;
                uint8_t k = kind[l];
                o[d++] = 4u << 16 | SPV_OP_VARIABLE, o[d++] = ptr_in_arr[k], o[d++] = in_var[l], o[d++] = SC_INPUT;
                o[d++] = 4u << 16 | SPV_OP_VARIABLE, o[d++] = ptr_out_v4[k], o[d++] = out_var[l], o[d++] = SPV_SC_OUTPUT;
            }
            in_entry = 0, cur_k = 0;
            for (uint64_t i = fn_at; i < n;) {
                uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
                const uint32_t *a = w + i + 1;
                if (op == SPV_OP_FUNCTION) in_entry = len >= 3 && a[1] == entry, cur_k = 0;
                else if (op == OP_FUNCTION_END) in_entry = 0, cur_k = 0;
                else if (in_entry) {
                    if ((op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN) && len >= 5 && a[2] == gl_in_var)
                        cur_k = a[3];
                    else if (op == OP_EMIT_VERTEX) {
                        for (int l = 0; l < 32; l++) {
                            if (!(mask >> l & 1)) continue;
                            uint8_t k = kind[l];
                            uint32_t pid = nb++, vid = nb++;
                            o[d++] = 5u << 16 | OP_ACCESS_CHAIN, o[d++] = ptr_in_v4[k], o[d++] = pid, o[d++] = in_var[l], o[d++] = cur_k;
                            o[d++] = 4u << 16 | OP_LOAD, o[d++] = vec4[k], o[d++] = vid, o[d++] = pid;
                            o[d++] = 3u << 16 | OP_STORE, o[d++] = out_var[l], o[d++] = vid;
                        }
                        cur_k = 0;
                    }
                }
                memcpy(o + d, w + i, len * 4), d += len, i += len;
            }
            o[3] = nb;
            *out_n = d;
        }
    }
    free(var_loc), free(ptr_elem), free(arr_elem), free(arr_len), free(per_vtx_struct), free(ptr_sc);
    return o;
}

// NVN's alpha test (nvnColorStateSetAlphaTest, nvnCommandBufferSetAlphaRef) has no Vulkan state. The fragment fails when
// colour output 0's alpha does not compare true with the reference, before blending; NaN fails. So before each return of
// the entry point this adds: load Location 0, compare its w, OpKill when false. The pipeline is keyed by GKey.alpha, so
// only draws with a test get this module. NULL when the module has no float vec4 Output at Location 0.
// Two cases follow Eglantine, our default reference, without an NVN source for either. A game draw that needs the other
// answer decides them. EarlyFragmentTests stays, so with depth or stencil writes on, a rejected fragment has already
// written them. NEVER on a module without that output also gets NULL, so the draw runs with no test: Eglantine checks for
// a colour output first, Ryujinx discards first.
static uint32_t *spirv_alpha_test(const uint32_t *w, uint64_t n, unsigned func, float ref, uint64_t *out_n) {
    enum { OP_TYPE_BOOL = 20, OP_FUNCTION_END = 56, OP_LOAD = 61, OP_COMPOSITE_EXTRACT = 81, OP_SELECTION_MERGE = 247,
           OP_LABEL = 248, OP_BRANCH_CONDITIONAL = 250, OP_KILL = 252, OP_RETURN = 253, RETURN_WORDS = 26 };
    // By NVN_ALPHA_FUNC_*: FOrdLessThan (a < a is never true), FOrdLessThan, FOrdEqual, FOrdLessThanEqual,
    // FOrdGreaterThan, FOrdNotEqual, FOrdGreaterThanEqual
    static const uint16_t compare[8] = {0, 184, 184, 180, 188, 186, 182, 190};
    if (func < 1 || func > 7 || n < 5) return NULL;
    uint32_t bound = w[3], entry = 0, bool_type = 0, *loc0 = calloc(bound, 4), *type_of = calloc(bound, 4);
    uint32_t *comp = calloc(bound, 4), *count = calloc(bound, 4);
    uint32_t *f32 = calloc(bound, 4), *o = NULL;
    uint32_t out_var = 0, vec = 0, flt = 0, returns = 0, bad = !loc0 || !type_of || !comp || !count || !f32;
    uint64_t fn_at = 0;
    for (uint64_t i = 5; i < n && !bad;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > n) { bad = 1; break; }
        const uint32_t *a = w + i + 1;
        if (op == SPV_OP_ENTRY_POINT && len >= 3 && !entry) {
            if (a[0] != 4) bad = 1;   // ExecutionModel Fragment
            entry = a[1];
        } else if (op == SPV_OP_DECORATE && len == 4 && a[1] == SPV_DEC_LOCATION && a[2] == 0 && a[0] < bound) loc0[a[0]] = 1;
        else if (op == OP_TYPE_BOOL && len == 2) bool_type = a[0];
        else if (op == SPV_OP_TYPE_FLOAT && len >= 3 && a[0] < bound && a[1] == 32) f32[a[0]] = 1;
        else if (op == SPV_OP_TYPE_VECTOR && len >= 4 && a[0] < bound) comp[a[0]] = a[1], count[a[0]] = a[2];
        else if (op == SPV_OP_TYPE_POINTER && len >= 4 && a[0] < bound && a[1] == SPV_SC_OUTPUT) type_of[a[0]] = a[2];
        else if (op == SPV_OP_VARIABLE && len >= 4 && a[2] == SPV_SC_OUTPUT && a[1] < bound && loc0[a[1]] && a[0] < bound) {
            uint32_t t = type_of[a[0]];
            if (t < bound && count[t] == 4 && comp[t] < bound && f32[comp[t]]) out_var = a[1], vec = t, flt = comp[t];
        } else if (op == SPV_OP_FUNCTION) { fn_at = i; break; }
        i += len;
    }
    int in_entry = 0;
    for (uint64_t i = fn_at; fn_at && i < n && !bad;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > n) { bad = 1; break; }
        if (op == SPV_OP_FUNCTION) in_entry = len >= 3 && w[i + 2] == entry;
        else if (op == OP_FUNCTION_END) in_entry = 0;
        else if (op == OP_RETURN && in_entry) returns++;
        i += len;
    }
    if (!bad && out_var && entry && fn_at && returns) {
        uint32_t add = (bool_type ? 0 : 2) + 4;
        uint64_t total = n + add + (uint64_t)returns * RETURN_WORDS;
        o = malloc(total * 4);
        if (o) {
            uint32_t ref_id = bound++, bits;
            memcpy(&bits, &ref, 4);
            memcpy(o, w, fn_at * 4);
            uint64_t d = fn_at;
            if (!bool_type) bool_type = bound++, o[d++] = 2u << 16 | OP_TYPE_BOOL, o[d++] = bool_type;
            o[d++] = 4u << 16 | SPV_OP_CONSTANT, o[d++] = flt, o[d++] = ref_id, o[d++] = bits;
            in_entry = 0;
            for (uint64_t i = fn_at; i < n;) {
                uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
                if (op == SPV_OP_FUNCTION) in_entry = w[i + 2] == entry;
                else if (op == OP_FUNCTION_END) in_entry = 0;
                else if (op == OP_RETURN && in_entry) {
                    uint32_t v = bound++, a = bound++, c = bound++, kill = bound++, merge = bound++;
                    o[d++] = 4u << 16 | OP_LOAD, o[d++] = vec, o[d++] = v, o[d++] = out_var;
                    o[d++] = 5u << 16 | OP_COMPOSITE_EXTRACT, o[d++] = flt, o[d++] = a, o[d++] = v, o[d++] = 3;
                    o[d++] = 5u << 16 | compare[func], o[d++] = bool_type, o[d++] = c, o[d++] = a;
                    o[d++] = func == 1 ? a : ref_id;
                    o[d++] = 3u << 16 | OP_SELECTION_MERGE, o[d++] = merge, o[d++] = 0;
                    o[d++] = 4u << 16 | OP_BRANCH_CONDITIONAL, o[d++] = c, o[d++] = merge, o[d++] = kill;
                    o[d++] = 2u << 16 | OP_LABEL, o[d++] = kill;
                    o[d++] = 1u << 16 | OP_KILL;
                    o[d++] = 2u << 16 | OP_LABEL, o[d++] = merge;
                }
                memcpy(o + d, w + i, len * 4);
                d += len, i += len;
            }
            o[3] = bound;
            *out_n = d;
        }
    }
    free(loc0), free(type_of), free(comp), free(count), free(f32);
    return o;
}

// Adds an Output variable for each Location of `missing` (type and width from io) to a module, declared in the entry
// point interface and initialised as Maxwell reads an unwritten output: (0, 0, 0, 1), the w as the bits of 1.0f whatever
// the type (attribute memory is untyped); fewer than 4 components are all zero. Existing scalar, vector and pointer types
// are reused. NULL when the module does not have the expected layout.
static uint32_t *spirv_add_outputs(const uint32_t *w, uint64_t n, uint32_t missing, const GfxShaderIo io[32],
                                   uint64_t *out_n) {
    uint64_t ep_at = 0, ann_end = 0, fn_at = 0;
    uint32_t bound = w[3], scalar[3] = {0, 0, 0};          // GFX_TYPE_FLOAT, SINT, UINT
    struct { uint32_t id, comp, count; } vec[64];
    struct { uint32_t id, type; } ptr[64];
    int nvec = 0, nptr = 0;
    for (uint64_t i = 5; i < n;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > n) return NULL;
        const uint32_t *a = w + i + 1;
        if (op == SPV_OP_ENTRY_POINT && !ep_at) ep_at = i;
        else if (op == SPV_OP_DECORATE || op == 72 || op == 73 || op == 74 || op == 75 || op == 332 || op == 5632 || op == 5633)
            ann_end = i + len;
        else if (op == SPV_OP_TYPE_FLOAT && len >= 3 && a[1] == 32) scalar[GFX_TYPE_FLOAT] = a[0];
        else if (op == SPV_OP_TYPE_INT && len >= 4 && a[1] == 32) scalar[a[2] ? GFX_TYPE_SINT : GFX_TYPE_UINT] = a[0];
        else if (op == SPV_OP_TYPE_VECTOR && len >= 4 && nvec < 64) vec[nvec].id = a[0], vec[nvec].comp = a[1], vec[nvec++].count = a[2];
        else if (op == SPV_OP_TYPE_POINTER && len >= 4 && a[1] == SPV_SC_OUTPUT && nptr < 64) ptr[nptr].id = a[0], ptr[nptr++].type = a[2];
        else if (op == SPV_OP_FUNCTION) { fn_at = i; break; }
        i += len;
    }
    if (!ep_at || !ann_end || !fn_at || ann_end < ep_at || fn_at < ann_end) return NULL;
    uint32_t types[32 * 40], decs[32 * 4], vars[32], zero[3] = {0, 0, 0}, one[3] = {0, 0, 0};
    int nt = 0, nd = 0, nv = 0;
    for (int l = 0; l < 32; l++) {
        if (!(missing >> l & 1)) continue;
        int t = io[l].type <= GFX_TYPE_UINT ? io[l].type : GFX_TYPE_FLOAT;
        uint32_t comps = io[l].comps ? io[l].comps : 4;
        if (!scalar[t]) {
            scalar[t] = bound++;
            if (t == GFX_TYPE_FLOAT) types[nt++] = 3u << 16 | SPV_OP_TYPE_FLOAT, types[nt++] = scalar[t], types[nt++] = 32;
            else types[nt++] = 4u << 16 | SPV_OP_TYPE_INT, types[nt++] = scalar[t], types[nt++] = 32, types[nt++] = t == GFX_TYPE_SINT;
        }
        uint32_t type = scalar[t];
        if (comps > 1) {
            int k = 0;
            while (k < nvec && !(vec[k].comp == type && vec[k].count == comps)) k++;
            if (k == nvec) {
                if (nvec == 64) return NULL;
                vec[nvec].id = bound++, vec[nvec].comp = type, vec[nvec++].count = comps;
                types[nt++] = 4u << 16 | SPV_OP_TYPE_VECTOR, types[nt++] = vec[k].id, types[nt++] = type, types[nt++] = comps;
            }
            type = vec[k].id;
        }
        int k = 0;
        while (k < nptr && ptr[k].type != type) k++;
        if (k == nptr) {
            if (nptr == 64) return NULL;
            ptr[nptr].id = bound++, ptr[nptr++].type = type;
            types[nt++] = 4u << 16 | SPV_OP_TYPE_POINTER, types[nt++] = ptr[k].id, types[nt++] = SPV_SC_OUTPUT, types[nt++] = type;
        }
        uint32_t init = bound++, var = bound++;
        if (comps == 4) {
            if (!zero[t]) {
                zero[t] = bound++, one[t] = bound++;
                types[nt++] = 4u << 16 | SPV_OP_CONSTANT, types[nt++] = scalar[t], types[nt++] = zero[t], types[nt++] = 0;
                types[nt++] = 4u << 16 | SPV_OP_CONSTANT, types[nt++] = scalar[t], types[nt++] = one[t], types[nt++] = 0x3f800000;
            }
            types[nt++] = 7u << 16 | SPV_OP_CONSTANT_COMPOSITE, types[nt++] = type, types[nt++] = init;
            types[nt++] = zero[t], types[nt++] = zero[t], types[nt++] = zero[t], types[nt++] = one[t];
        } else {
            types[nt++] = 3u << 16 | SPV_OP_CONSTANT_NULL, types[nt++] = type, types[nt++] = init;
        }
        types[nt++] = 5u << 16 | SPV_OP_VARIABLE, types[nt++] = ptr[k].id, types[nt++] = var, types[nt++] = SPV_SC_OUTPUT,
        types[nt++] = init;
        decs[nd++] = 4u << 16 | SPV_OP_DECORATE, decs[nd++] = var, decs[nd++] = SPV_DEC_LOCATION, decs[nd++] = (uint32_t)l;
        vars[nv++] = var;
    }
    uint64_t total = n + (uint64_t)(nt + nd + nv);
    uint32_t *o = malloc(total * 4), *p = o;
    if (!o) return NULL;
    uint32_t ep_len = w[ep_at] >> 16;
    memcpy(p, w, 5 * 4), p[3] = bound, p += 5;
    memcpy(p, w + 5, (ep_at - 5) * 4), p += ep_at - 5;
    *p++ = (ep_len + (uint32_t)nv) << 16 | SPV_OP_ENTRY_POINT;
    memcpy(p, w + ep_at + 1, (ep_len - 1) * 4), p += ep_len - 1;
    memcpy(p, vars, (size_t)nv * 4), p += nv;
    memcpy(p, w + ep_at + ep_len, (ann_end - ep_at - ep_len) * 4), p += ann_end - ep_at - ep_len;
    memcpy(p, decs, (size_t)nd * 4), p += nd;
    memcpy(p, w + ann_end, (fn_at - ann_end) * 4), p += fn_at - ann_end;
    memcpy(p, types, (size_t)nt * 4), p += nt;
    memcpy(p, w + fn_at, (n - fn_at) * 4), p += n - fn_at;
    *out_n = (uint64_t)(p - o);
    return o;
}

// Remove unused translator declarations (NULL: nothing to change):
//  - the fragment shader interlock capability and extension, which Ryujinx adds to every fragment shader when the host
//    reports interlock support (SpirvGenerator.cs) and vk_device.c does not enable; kept when the shader interlocks;
//  - the CullDistance[1] member of gl_PerVertex next to ClipDistance[8] (Declarations.cs CreatePerVertexStructType):
//    9 distances exceed maxCombinedClipAndCullDistances (8 on the RX 9070). Ryujinx never accesses CullDistance; the
//    member goes when it is the struct's last and no access chain selects it;
//  - a GS has input and output per-vertex blocks. Remove their unused trailing
//    ClipDistance/CullDistance members, retaining every referenced distance and
//    every surviving member index. Declaring ClipDistance[8] in both blocks alone
//    can exceed the entry-point combined distance limit even when unused.
static uint32_t *spirv_fixup_linked(const uint32_t *w, uint64_t n, uint64_t *out_n, int geometry_chain) {
    enum { OP_EXTENSION = 10, OP_EXT_INST = 12, OP_CAPABILITY = 17, OP_MEMBER_NAME = 6, OP_EXECUTION_MODE = 16, OP_TYPE_ARRAY = 28,
           OP_TYPE_STRUCT = 30, OP_CONSTANT = 43, OP_MEMBER_DECORATE = 72, OP_ACCESS_CHAIN = 65, OP_IN_BOUNDS_ACCESS_CHAIN = 66,
           OP_BEGIN_INTERLOCK = 5364, OP_END_INTERLOCK = 5365, CAP_SAMPLE_INTERLOCK = 5363, CAP_PIXEL_INTERLOCK = 5378,
           CAP_RATE_INTERLOCK = 5372, BUILTIN_CLIP = 3, BUILTIN_CULL = 4 };
    if (n < 5) return NULL;
    uint32_t bound = w[3] < (1u << 22) ? w[3] : (1u << 22);
    uint32_t *val = calloc(bound, sizeof *val), *elem = calloc(bound, sizeof *elem), *len = calloc(bound, sizeof *len),
             *pointee = calloc(bound, sizeof *pointee), *var_type = calloc(bound, sizeof *var_type);
    uint8_t *constant = calloc(bound, 1);
    typedef struct { uint32_t type, cull, clip, members, member_types[8]; int used, drop; } CullFix;
    CullFix *blocks = NULL;
    uint32_t nblocks = 0, *o = NULL;
    int interlock_used = 0, interlock_declared = 0, cull_ok = 0;
    uint32_t entry_points = 0, geometry_entries = 0, vertex_entries = 0;
    if (!val || !elem || !len || !pointee || !var_type || !constant) goto out;
    for (uint64_t i = 5; i < n;) {
        uint32_t op = w[i] & 0xffff, l = w[i] >> 16;
        if (!l || i + l > n) goto out;
        const uint32_t *a = w + i + 1;
        if (op == SPV_OP_ENTRY_POINT && l >= 3)
            entry_points++, geometry_entries += a[0] == 3, vertex_entries += a[0] == 0;
        else if (op == OP_BEGIN_INTERLOCK || op == OP_END_INTERLOCK) interlock_used = 1;
        else if (op == OP_EXECUTION_MODE && l >= 3 && a[1] >= 5366 && a[1] <= 5371) interlock_used = 1;
        else if (op == OP_CAPABILITY && l >= 2 && (a[0] == CAP_PIXEL_INTERLOCK || a[0] == CAP_SAMPLE_INTERLOCK || a[0] == CAP_RATE_INTERLOCK))
            interlock_declared = 1;
        else if (op == OP_CONSTANT && l == 4 && a[1] < bound) val[a[1]] = a[2], constant[a[1]] = 1;
        else if (op == OP_TYPE_ARRAY && l >= 4 && a[0] < bound) elem[a[0]] = a[1], len[a[0]] = a[2] < bound ? val[a[2]] : 0;
        else if (op == SPV_OP_TYPE_POINTER && l >= 4 && a[0] < bound) pointee[a[0]] = a[2];
        else if (op == SPV_OP_VARIABLE && l >= 4 && a[1] < bound) var_type[a[1]] = a[0] < bound ? pointee[a[0]] : 0;
        else if (op == OP_MEMBER_DECORATE && l >= 5 && a[2] == SPV_DEC_BUILTIN &&
                 (a[3] == BUILTIN_CULL || a[3] == BUILTIN_CLIP)) {
            uint32_t j = 0;
            while (j < nblocks && blocks[j].type != a[0]) j++;
            if (j == nblocks) {
                CullFix *p = realloc(blocks, (nblocks + 1) * sizeof *p);
                if (!p) goto out;
                blocks = p;
                blocks[nblocks++] = (CullFix){.type = a[0], .cull = ~0u, .clip = ~0u};
            }
            if (a[3] == BUILTIN_CULL) blocks[j].cull = a[1];
            else blocks[j].clip = a[1];
        }
        i += l;
    }
    // A GS has separate arrayed input and output per-vertex blocks. Treat each
    // independently; used bits 1/2 retain CullDistance/ClipDistance respectively.
    int in_function = 0;
    for (uint64_t i = 5; i < n;) {
        uint32_t op = w[i] & 0xffff, l = w[i] >> 16;
        const uint32_t *a = w + i + 1;
        if (op == SPV_OP_FUNCTION) in_function = 1;
        for (uint32_t j = 0; j < nblocks; j++) {
            CullFix *b = &blocks[j];
            if (op == OP_TYPE_STRUCT && l >= 2 && a[0] == b->type) {
                b->members = l - 2;
                for (uint32_t m = 0; m < b->members && m < 8; m++) b->member_types[m] = a[1 + m];
            } else if ((op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN) && l >= 5 && a[2] < bound) {
                uint32_t t = var_type[a[2]], k = 3;
                if (t < bound && t && elem[t] == b->type) k = 4;
                if (t == b->type || k == 4) {
                    if (k + 1 >= l || a[k] >= bound || !constant[a[k]]) b->used |= 3;
                    else {
                        if (val[a[k]] == b->cull) b->used |= 1;
                        if (val[a[k]] == b->clip) b->used |= 2;
                    }
                }
            }
            if (in_function) for (uint32_t k = 0; k + 1 < l; k++) {
                // OpExtInst's fourth word is the instruction number, a literal: GLSL.std.450 Fma is 50, the same
                // number as the gl_PerVertex variable in many vertex shaders, and read as an id it kept CullDistance.
                if (op == OP_EXT_INST && k == 3) continue;
                uint32_t t = a[k] < bound ? var_type[a[k]] : 0;
                if (t != b->type && !(t < bound && t && elem[t] == b->type)) continue;
                // Only a direct, constant-member access proves which member is
                // used. Whole loads, pointer copies/calls/phis and an access to
                // the array's struct alone retain the complete block.
                if (!((op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN) && k == 2)) b->used |= 3;
            }
        }
        i += l;
    }
    VkCtx *c = vk_ctx();
    uint32_t limit = c ? c->props.limits.maxCombinedClipAndCullDistances : 8;
    for (uint32_t j = 0; j < nblocks; j++) {
        CullFix *b = &blocks[j];
        if (!b->members || b->members > 8) continue;
        if (entry_points == 1 && (geometry_entries == 1 || (geometry_chain && vertex_entries == 1))) {
            uint32_t tail = b->members;
            if (b->cull == tail - 1 && !(b->used & 1)) tail--;
            if (tail && b->clip == tail - 1 && !(b->used & 2)) tail--;
            // Keeping a nonempty block avoids needing to delete its variables
            // and entry-point interface references as well.
            if (tail) b->drop = b->members - tail;
            cull_ok |= b->drop;
            continue;
        }
        if (b->cull != b->members - 1 || b->clip >= b->members || (b->used & 1)) continue;
        uint32_t clip_t = b->member_types[b->clip], cull_t = b->member_types[b->cull];
        uint32_t clip_n = clip_t < bound ? len[clip_t] : 0, cull_n = cull_t < bound ? len[cull_t] : 0;
        b->drop = clip_n && cull_n && (uint64_t)clip_n + cull_n > limit && clip_n <= limit;
        cull_ok |= b->drop;
    }
    int strip = interlock_declared && !interlock_used;
    if (!strip && !cull_ok) goto out;
    o = malloc(n * 4);
    if (!o) goto out;
    uint64_t on = 5;
    memcpy(o, w, 5 * 4);
    for (uint64_t i = 5; i < n;) {
        uint32_t op = w[i] & 0xffff, l = w[i] >> 16;
        const uint32_t *a = w + i + 1;
        int drop = 0;
        if (strip && op == OP_CAPABILITY && (a[0] == CAP_PIXEL_INTERLOCK || a[0] == CAP_SAMPLE_INTERLOCK || a[0] == CAP_RATE_INTERLOCK)) drop = 1;
        if (strip && op == OP_EXTENSION && l >= 2 && !strncmp((const char *)a, "SPV_EXT_fragment_shader_interlock", (l - 1) * 4)) drop = 1;
        uint32_t shorten = 0;
        for (uint32_t j = 0; j < nblocks; j++) if (blocks[j].drop) {
            if ((op == OP_MEMBER_DECORATE || op == OP_MEMBER_NAME) && l >= 3 &&
                a[0] == blocks[j].type && a[1] >= blocks[j].members - blocks[j].drop) drop = 1;
            if (op == OP_TYPE_STRUCT && a[0] == blocks[j].type) shorten = blocks[j].drop;
        }
        if (!drop) {
            memcpy(o + on, w + i, l * 4);
            if (shorten) o[on] = (l - shorten) << 16 | op;
            on += l - shorten;
        }
        i += l;
    }
    *out_n = on;
out:
    free(val), free(elem), free(len), free(pointee), free(var_type), free(constant), free(blocks);
    return o;
}

static uint32_t *spirv_fixup(const uint32_t *w, uint64_t n, uint64_t *out_n) {
    return spirv_fixup_linked(w, n, out_n, 0);
}

// Orchid / Maxwell 0x11F0 (layer relative to viewport): when a geometry shader writes ViewportIndex but not Layer,
// hardware draws each multicast viewport into layer = viewport (MTF shadow cascades). Vulkan has no relative bit —
// inject Layer = the same value stored to ViewportIndex so cascades land in distinct array layers instead of layer 0.
enum { SPV_OP_STORE = 62, SPV_BUILTIN_LAYER = 9, SPV_BUILTIN_VIEWPORT_INDEX = 10, SPV_MODEL_GEOMETRY = 3 };

static uint32_t *spirv_layer_from_viewport(const uint32_t *w, uint64_t n, uint64_t *out_n) {
    if (n < 5) return NULL;
    uint32_t bound = w[3];
    uint32_t vp_var = 0, layer_var = 0, vp_ptr_type = 0;
    int is_geometry = 0, store_count = 0, ep_count = 0;
    for (uint64_t i = 5; i < n;) {
        uint32_t op = w[i] & 0xffff, l = w[i] >> 16;
        if (!l || i + l > n) return NULL;
        const uint32_t *a = w + i + 1;
        if (op == SPV_OP_ENTRY_POINT && l >= 3 && a[0] == SPV_MODEL_GEOMETRY) is_geometry = 1, ep_count++;
        else if (op == SPV_OP_DECORATE && l >= 4 && a[1] == SPV_DEC_BUILTIN) {
            if (a[2] == SPV_BUILTIN_VIEWPORT_INDEX) vp_var = a[0];
            if (a[2] == SPV_BUILTIN_LAYER) layer_var = a[0];
        } else if (op == SPV_OP_VARIABLE && l >= 4 && vp_var && a[1] == vp_var && a[2] == SPV_SC_OUTPUT)
            vp_ptr_type = a[0];
        else if (op == SPV_OP_STORE && l >= 3 && vp_var && a[0] == vp_var) store_count++;
        i += l;
    }
    if (!is_geometry || ep_count != 1 || !vp_var || layer_var || !vp_ptr_type || !store_count) return NULL;

    // Extra words: Decorate Layer + Variable + EntryPoint interface slot + one Store per ViewportIndex store.
    uint64_t extra = 4u + 4u + 1u + (uint64_t)store_count * 3u;
    uint32_t *o = malloc((n + extra) * 4);
    if (!o) return NULL;
    layer_var = bound;
    uint32_t new_bound = bound + 1;
    uint64_t on = 5;
    memcpy(o, w, 5 * 4);
    o[3] = new_bound;

    int inserted_dec = 0, inserted_var = 0, n_layer_stores = 0;
    for (uint64_t i = 5; i < n;) {
        uint32_t op = w[i] & 0xffff, l = w[i] >> 16;
        const uint32_t *a = w + i + 1;

        if (op == SPV_OP_ENTRY_POINT && l >= 3 && a[0] == SPV_MODEL_GEOMETRY) {
            // Widen interface list with layer_var.
            o[on++] = (l + 1) << 16 | SPV_OP_ENTRY_POINT;
            for (uint32_t k = 0; k < l - 1; k++) o[on++] = a[k];
            o[on++] = layer_var;
        } else if (op == SPV_OP_DECORATE && l >= 4 && a[0] == vp_var && a[1] == SPV_DEC_BUILTIN &&
                   a[2] == SPV_BUILTIN_VIEWPORT_INDEX && !inserted_dec) {
            // Emit BuiltIn Layer inside the annotations section immediately after BuiltIn ViewportIndex.
            memcpy(o + on, w + i, l * 4);
            on += l;
            o[on++] = 4u << 16 | SPV_OP_DECORATE;
            o[on++] = layer_var;
            o[on++] = SPV_DEC_BUILTIN;
            o[on++] = SPV_BUILTIN_LAYER;
            inserted_dec = 1;
        } else if (op == SPV_OP_VARIABLE && l >= 4 && a[1] == vp_var && a[2] == SPV_SC_OUTPUT && !inserted_var) {
            // Emit Output Layer variable immediately after Output ViewportIndex (after vp_ptr_type is defined).
            memcpy(o + on, w + i, l * 4);
            on += l;
            o[on++] = 4u << 16 | SPV_OP_VARIABLE;
            o[on++] = vp_ptr_type;
            o[on++] = layer_var;
            o[on++] = SPV_SC_OUTPUT;
            inserted_var = 1;
        } else if (op == SPV_OP_STORE && l >= 3 && a[0] == vp_var) {
            memcpy(o + on, w + i, l * 4);
            on += l;
            o[on++] = 3u << 16 | SPV_OP_STORE;
            o[on++] = layer_var;
            o[on++] = a[1];
            n_layer_stores++;
        } else {
            memcpy(o + on, w + i, l * 4);
            on += l;
        }
        i += l;
    }
    if (!inserted_dec || !inserted_var || n_layer_stores != store_count || on != n + extra) {
        free(o);
        return NULL;
    }
    LOG_ONCE("vk: GS Layer=ViewportIndex inject (Orchid layer_viewport_relative / Maxwell 0x11F0)");
    *out_n = on;
    return o;
}

// True when the module declares a GroupNonUniform* or SubgroupBallot-style capability (lane masks assume 32 lanes).
static int uses_subgroup_ops(const uint32_t *w, uint64_t words) {
    for (uint64_t i = 5; i < words;) {
        uint32_t op = w[i] & 0xffff, n = w[i] >> 16;
        if (!n || i + n > words) return 0;
        if (op != 17) return 0;   // OpCapability; capabilities come first, stop at the first other instruction
        uint32_t cap = w[i + 1];
        if ((cap >= 61 && cap <= 68) || cap == 4423 || cap == 4431) return 1;   // NonUniform*, SubgroupBallotKHR, SubgroupVoteKHR
        i += n;
    }
    return 0;
}

// Chain {size 32} into a stage create info when the stage uses subgroup ops and the driver allows the pin.
static void pin_subgroup32(VkPipelineShaderStageCreateInfo *st, VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *rq,
                           const uint32_t *w, uint64_t words) {
    if (!(P.sg32_stages & st->stage) || !w || !uses_subgroup_ops(w, words)) return;
    *rq = (VkPipelineShaderStageRequiredSubgroupSizeCreateInfo){
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, .requiredSubgroupSize = vk_caps.sg_size};
    st->pNext = rq;
}

// DKB_DUMP_SPV=1 (debug only, for #75): the exact words handed to vkCreateShaderModule, after every rewrite, saved as
// <log folder>/spv/<vs|fs|gs|cs>-<NVN 2 stage origin>-<FNV-1a 64 of the bytes>.spv, so a SPIR-V hash from a driver
// crash dump can be matched to its NVN 2 stage. The files hold code derived from the game: local only, ignored by git.
static void spv_dump(const uint32_t *w, uint64_t words, const GfxShader *src) {
    static int on = -1;
    static volatile int64_t total;
    if (on < 0) on = cfg_get("TOTK_DUMP_SPV") != NULL;
    const char *lp = on ? rt_log_path() : NULL, *cut = lp ? strrchr(lp, '/') : NULL;
    if (!cut || !src) return;
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint64_t i = 0; i < words * 4; i++) h = (h ^ ((const uint8_t *)w)[i]) * 0x100000001b3ull;
    static const char *const kind[] = {[GFX_STAGE_VS] = "vs", [GFX_STAGE_GS] = "gs", [GFX_STAGE_FS] = "fs", [GFX_STAGE_CS] = "cs"};
    int st = gfx_shader_stage(src);
    char dir[PLAT_PATH_MAX * 3], name[48], path[PLAT_PATH_MAX * 3 + 64];
    snprintf(dir, sizeof dir, "%.*s/spv", (int)(cut - lp), lp);
    snprintf(name, sizeof name, "%s-%016llx-%016llx.spv", st >= 0 && st < 6 && kind[st] ? kind[st] : "xx",
             (unsigned long long)gfx_shader_origin(src), (unsigned long long)h);
    snprintf(path, sizeof path, "%s/%s", dir, name);
    if (plat_file_exists(path)) return;
    if (__atomic_fetch_add(&total, (int64_t)words * 4, __ATOMIC_RELAXED) + (int64_t)words * 4 > (1ll << 30)) return;   // 1 GiB cap
    plat_file_mkdir_p(dir);
    if (plat_file_write_atomic(path, w, (size_t)words * 4)) rt_log("vk: spv dump %s %llu bytes", name, (unsigned long long)words * 4);
}

// DKB_SPV_OVERRIDE=<16-hex FNV-1a 64 name>:<path.spv>[,...] (debug only, for #75, max 8 entries): a module whose final
// SPIR-V hashes to <name> (the hash in the spv_dump file name) is created from the file instead. Parsed once.
static uint32_t *spv_override(const uint32_t *w, uint64_t words, uint64_t *out_words) {
    static struct { uint64_t h; char path[PLAT_PATH_MAX * 3]; int bad; } ent[8];
    static int n = -1;
    if (n < 0) {
        n = 0;
        const char *e = cfg_get("TOTK_SPV_OVERRIDE");
        while (e && *e && n < 8) {
            char *end;
            unsigned long long h = strtoull(e, &end, 16);
            const char *p = end + 1, *q = strchr(p, ',');
            size_t len = q ? (size_t)(q - p) : strlen(p);
            if (*end == ':' && len && len < sizeof ent[0].path) {
                ent[n].h = h;
                memcpy(ent[n].path, p, len), ent[n].path[len] = 0;
                n++;
            }
            e = q ? q + 1 : NULL;
        }
    }
    if (!n) return NULL;
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint64_t i = 0; i < words * 4; i++) h = (h ^ ((const uint8_t *)w)[i]) * 0x100000001b3ull;
    for (int i = 0; i < n; i++) {
        if (ent[i].h != h || ent[i].bad) continue;
        FILE *f = fopen(ent[i].path, "rb");
        long sz = -1;
        if (f && fseek(f, 0, SEEK_END) == 0) sz = ftell(f);
        uint32_t *buf = sz > 0 && sz % 4 == 0 && sz <= (16 << 20) && fseek(f, 0, SEEK_SET) == 0 ? malloc((size_t)sz) : NULL;
        if (buf && fread(buf, 1, (size_t)sz, f) == (size_t)sz) {
            fclose(f);
            rt_log("vk: SPIR-V override %016llx <- %s", (unsigned long long)h, ent[i].path);
            *out_words = (uint64_t)sz / 4;
            return buf;
        }
        if (f) fclose(f);
        free(buf);
        ent[i].bad = 1;
        rt_log("vk: SPIR-V override %016llx: cannot use %s (missing, not a multiple of 4 bytes or over 16 MiB); keeping the original",
               (unsigned long long)h, ent[i].path);
    }
    return NULL;
}

// DKB_FMZ=0|vertex|graphics|all (default graphics; workaround for #75): NVIDIA's fused-multiply-zero rule (the DX9
// rule, 0 * x = 0 even for Inf and NaN) for 32-bit float scalar and vector OpFMul and GLSL.std.450 Fma. Each such
// instruction
//   r = a * b       becomes   t = a * b;     r = (a == 0 || b == 0) ? 0 : t
//   r = fma(a,b,c)  becomes   t = fma(a,b,c); r = (a == 0 || b == 0) ? c : t
// and keeps its original result id r, so decorations and uses stay valid. NoContraction is also copied onto the inner
// OpFMul / Fma result id t so drivers cannot fast-math away Inf/NaN semantics (fixes YATMB #46 white background in
// Ch6 Jam Guy habitat where OpFMul(%x, -inf) lost NoContraction and folded to 0). Mode 1 = vertex only, 2 = graphics
// stages (vertex/tess/geometry/fragment; skips GLCompute execution model 5 so huge compute shaders don't stall AMD
// LLPC), 3 = every stage. NULL when nothing is rewritten.
static uint32_t *spirv_fmz(const uint32_t *w, uint64_t n, int mode, uint64_t *out_n, unsigned *n_mul, unsigned *n_fma) {
    enum { OP_EXT_INST_IMPORT = 11, OP_EXT_INST = 12, OP_TYPE_BOOL = 20, OP_DECORATE = 71, OP_FMUL = 133,
           OP_FORD_EQUAL = 180, OP_LOGICAL_OR = 166, OP_SELECT = 169, DEC_NO_CONTRACTION = 42, EXT_FMA = 50 };
    if (n < 5) return NULL;
    uint32_t bound = w[3], glsl = 0, model = ~0u, boolt[5] = {0}, nb = bound;
    uint32_t *comps = calloc(bound, 4), *f32 = calloc(bound, 4), *nullc = calloc(bound, 4), *need = calloc(bound, 4);
    uint8_t *has_nc = calloc(bound, 1), *need_nc = calloc(bound, 1);
    uint32_t *nc_t = calloc(bound, 4);
    uint32_t *o = NULL;
    uint32_t need_bool[5] = {0}, newbool[5] = {0};
    uint64_t fn_at = 0, extra = 0;
    unsigned mul = 0, fma = 0;
    int ok = comps && f32 && nullc && need && has_nc && need_nc && nc_t;
    for (uint64_t i = 5; ok && i < n;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > n) { ok = 0; break; }
        const uint32_t *a = w + i + 1;
        if (op == SPV_OP_ENTRY_POINT && len >= 3 && model == ~0u) model = a[0];
        else if (op == OP_EXT_INST_IMPORT && len >= 3 && a[0] < bound && !strcmp((const char *)(a + 1), "GLSL.std.450")) glsl = a[0];
        else if (op == OP_DECORATE && len >= 3 && a[0] < bound && a[1] == DEC_NO_CONTRACTION) has_nc[a[0]] = 1;
        else if (op == OP_TYPE_BOOL && len == 2 && a[0] < bound) boolt[1] = a[0];
        else if (op == SPV_OP_TYPE_FLOAT && len >= 3 && a[0] < bound && a[1] == 32) f32[a[0]] = 1, comps[a[0]] = 1;
        else if (op == SPV_OP_TYPE_VECTOR && len == 4 && a[0] < bound && a[1] < bound && f32[a[1]] && a[2] >= 2 && a[2] <= 4)
            f32[a[0]] = 1, comps[a[0]] = a[2];
        else if (op == SPV_OP_TYPE_VECTOR && len == 4 && a[0] < bound && boolt[1] && a[1] == boolt[1] && a[2] >= 2 && a[2] <= 4)
            boolt[a[2]] = a[0];
        else if (op == SPV_OP_CONSTANT_NULL && len == 3 && a[0] < bound) nullc[a[0]] = a[1];
        else if (op == SPV_OP_FUNCTION) {
            if (!fn_at) fn_at = i;
            if (model == ~0u || (mode == 1 && model != 0) || (mode == 2 && model == 5)) { ok = 0; break; }
        } else if ((op == OP_FMUL && len == 5) || (op == OP_EXT_INST && len == 8 && glsl && a[2] == glsl && a[3] == EXT_FMA)) {
            if (a[0] < bound && f32[a[0]]) {
                need[a[0]] = 1, need_bool[comps[a[0]]] = 1;
                if (a[1] < bound && has_nc[a[1]] && !need_nc[a[1]]) need_nc[a[1]] = 1, extra += 3;
                if (op == OP_FMUL) mul++, extra += 21; else fma++, extra += 21;
            }
        }
        i += len;
    }
    if (!ok || !fn_at || !(mul + fma)) {
        free(comps), free(f32), free(nullc), free(need), free(has_nc), free(need_nc), free(nc_t);
        return NULL;
    }
    for (int c = 2; c <= 4; c++) if (need_bool[c]) need_bool[1] = 1;
    for (int c = 1; c <= 4; c++) if (need_bool[c] && !boolt[c]) newbool[c] = boolt[c] = nb++, extra += c == 1 ? 2 : 4;
    for (uint32_t t = 1; t < bound; t++) if (need[t] && !nullc[t]) nullc[t] = nb++, need[t] = 2, extra += 3;
    for (uint32_t r = 1; r < bound; r++) if (need_nc[r]) nc_t[r] = nb++;
    o = malloc((n + extra + 8 * 4) * 4);
    if (!o) {
        free(comps), free(f32), free(nullc), free(need), free(has_nc), free(need_nc), free(nc_t);
        return NULL;
    }
    uint64_t p = 0;
    for (uint64_t i = 0; i < fn_at;) {
        if (i < 5) { o[p++] = w[i++]; continue; }
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        const uint32_t *a = w + i + 1;
        memcpy(o + p, w + i, len * 4), p += len;
        if (op == OP_DECORATE && len >= 3 && a[0] < bound && a[1] == DEC_NO_CONTRACTION && nc_t[a[0]] && need_nc[a[0]] == 1) {
            need_nc[a[0]] = 2;
            o[p++] = 3u << 16 | OP_DECORATE, o[p++] = nc_t[a[0]], o[p++] = DEC_NO_CONTRACTION;
        }
        i += len;
    }
    for (int c = 1; c <= 4; c++) {
        if (!newbool[c]) continue;
        if (c == 1) o[p++] = 2u << 16 | OP_TYPE_BOOL, o[p++] = boolt[1];
        else o[p++] = 4u << 16 | SPV_OP_TYPE_VECTOR, o[p++] = boolt[c], o[p++] = boolt[1], o[p++] = c;
    }
    // OpConstantNull's result id is the one we built; the table maps type -> id, so write (type, id) pairs
    for (uint32_t t = 1; t < bound; t++)
        if (need[t] == 2) o[p++] = 3u << 16 | SPV_OP_CONSTANT_NULL, o[p++] = t, o[p++] = nullc[t];
    for (uint64_t i = fn_at; i < n;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        const uint32_t *a = w + i + 1;
        int is_mul = op == OP_FMUL && len == 5, is_fma = op == OP_EXT_INST && len == 8 && glsl && a[2] == glsl && a[3] == EXT_FMA;
        if ((is_mul || is_fma) && a[0] < bound && f32[a[0]]) {
            uint32_t T = a[0], r = a[1], x = a[is_mul ? 2 : 4], y = a[is_mul ? 3 : 5], B = boolt[comps[T]], N = nullc[T];
            uint32_t t = (r < bound && nc_t[r]) ? nc_t[r] : nb++, za = nb++, zb = nb++, z = nb++;
            if (is_mul) o[p++] = 5u << 16 | OP_FMUL, o[p++] = T, o[p++] = t, o[p++] = x, o[p++] = y;
            else o[p++] = 8u << 16 | OP_EXT_INST, o[p++] = T, o[p++] = t, o[p++] = glsl, o[p++] = EXT_FMA, o[p++] = x, o[p++] = y, o[p++] = a[6];
            o[p++] = 5u << 16 | OP_FORD_EQUAL, o[p++] = B, o[p++] = za, o[p++] = x, o[p++] = N;
            o[p++] = 5u << 16 | OP_FORD_EQUAL, o[p++] = B, o[p++] = zb, o[p++] = y, o[p++] = N;
            o[p++] = 5u << 16 | OP_LOGICAL_OR, o[p++] = B, o[p++] = z, o[p++] = za, o[p++] = zb;
            o[p++] = 6u << 16 | OP_SELECT, o[p++] = T, o[p++] = r, o[p++] = z, o[p++] = is_mul ? N : a[6], o[p++] = t;
        } else {
            memcpy(o + p, w + i, len * 4), p += len;
        }
        i += len;
    }
    memcpy(o, w, 5 * 4);
    o[3] = nb;
    *out_n = p;
    *n_mul = mul, *n_fma = fma;
    free(comps), free(f32), free(nullc), free(need), free(has_nc), free(need_nc), free(nc_t);
    return o;
}

typedef struct {
    VkShaderModule handle;
    VkShaderModuleCreateInfo ci;
    uint32_t *owned;
    int ok;
} PipeMod;

static void pipe_mod_attach(PipeMod *pm, VkPipelineShaderStageCreateInfo *st) {
    if (pm->handle) {
        st->module = pm->handle;
    } else if (pm->ok) {
        st->module = VK_NULL_HANDLE;
        pm->ci.pNext = st->pNext;
        st->pNext = &pm->ci;
    }
}

static void pipe_mod_free(PipeMod *pm) {
    if (pm->handle) {
        vkDestroyShaderModule(P.device, pm->handle, NULL);
        pm->handle = VK_NULL_HANDLE;
    }
    free(pm->owned);
    pm->owned = NULL;
    pm->ok = 0;
}

// NVIDIA drivers (610-621, Turing-Blackwell) can miscompile GLSL.std.450 SAbs(x) and SMax(x, -x) inside
// select/XOR/IADD chains into an invalid GPU instruction pointer (VK_ERROR_DEVICE_LOST, YATMB #24). Rewriting both to
// x * ((x >> 31) | 1) in 32-bit integer arithmetic is bit-exact for all 2^32 integers (including INT32_MIN)
// and protects both fresh and pre-cached shader-cache/*.spv modules at runtime.
typedef struct { uint32_t ty, elem_ty, cnt, c31, c1; } NvIabsTy;

static uint32_t *spirv_fix_nv_iabs(const uint32_t *w, uint64_t n, uint64_t *out_n) {
    if (n < 5) return NULL;
    static int enabled = -1;
    if (enabled < 0) {
        const char *e = cfg_get("TOTK_NV_IABS_FIX");
        VkCtx *c = vk_ctx();
        enabled = (e && *e) ? (strcmp(e, "0") != 0) : (c && c->gpu_is_nvidia);
    }
    if (!enabled) return NULL;
    enum {
        OP_EXT_INST_IMPORT = 11, OP_EXT_INST = 12, OP_TYPE_INT = 21, OP_TYPE_VECTOR = 23,
        OP_CONSTANT = 43, OP_CONSTANT_COMPOSITE = 44, OP_CONSTANT_NULL = 46,
        OP_BITCAST = 124, OP_S_NEGATE = 126, OP_I_SUB = 130, OP_I_MUL = 132,
        OP_BITWISE_OR = 197, OP_SHIFT_RIGHT_ARITHMETIC = 195,
        GLSL_S_ABS = 5, GLSL_S_MAX = 42
    };
    uint32_t bound = w[3];
    if (!bound || bound > (1u << 22)) return NULL;
    uint32_t glsl_ext = 0;
    uint64_t first_fn = 0;
    uint8_t *is_i32 = calloc(bound, 1);
    uint8_t *is_zero = calloc(bound, 1);
    uint32_t *vec_elem = calloc(bound, sizeof *vec_elem);
    uint8_t *vec_cnt = calloc(bound, 1);
    uint32_t *bc_src = calloc(bound, sizeof *bc_src);
    uint32_t *neg_src = calloc(bound, sizeof *neg_src);
    uint32_t *o = NULL;
    if (!is_i32 || !is_zero || !vec_elem || !vec_cnt || !bc_src || !neg_src) goto out;

    for (uint64_t i = 5; i < n;) {
        uint32_t op = w[i] & 0xffff, l = w[i] >> 16;
        if (!l || i + l > n) goto out;
        const uint32_t *a = w + i + 1;
        if (op == OP_EXT_INST_IMPORT && l >= 3 && !strncmp((const char *)(a + 1), "GLSL.std.450", (l - 2) * 4))
            glsl_ext = a[0];
        else if (op == OP_TYPE_INT && l == 4 && a[0] < bound && a[1] == 32)
            is_i32[a[0]] = 1;
        else if (op == OP_TYPE_VECTOR && l == 4 && a[0] < bound && a[1] < bound && a[2] >= 2 && a[2] <= 4)
            vec_elem[a[0]] = a[1], vec_cnt[a[0]] = (uint8_t)a[2];
        else if (op == OP_CONSTANT && l == 4 && a[1] < bound && a[2] == 0)
            is_zero[a[1]] = 1;
        else if (op == OP_CONSTANT_NULL && l == 3 && a[1] < bound)
            is_zero[a[1]] = 1;
        else if (op == SPV_OP_FUNCTION && !first_fn)
            first_fn = i;
        else if (op == OP_BITCAST && l == 4 && a[1] < bound && a[2] < bound)
            bc_src[a[1]] = a[2];
        else if (op == OP_S_NEGATE && l == 4 && a[1] < bound && a[2] < bound)
            neg_src[a[1]] = a[2];
        else if (op == OP_I_SUB && l == 5 && a[1] < bound && a[2] < bound && a[3] < bound && is_zero[a[2]])
            neg_src[a[1]] = a[3];
        i += l;
    }
    if (!glsl_ext || !first_fn) goto out;

    NvIabsTy tys[16];
    int ntys = 0;
    uint64_t nhits = 0;
    for (uint64_t i = first_fn; i < n;) {
        uint32_t op = w[i] & 0xffff, l = w[i] >> 16;
        const uint32_t *a = w + i + 1;
        if (op == OP_EXT_INST && l >= 6 && a[0] < bound && a[2] == glsl_ext) {
            uint32_t ty = a[0];
            uint32_t elem = is_i32[ty] ? ty : (vec_cnt[ty] && is_i32[vec_elem[ty]] ? vec_elem[ty] : 0);
            if (elem) {
                uint32_t x = 0;
                if (a[3] == GLSL_S_ABS && l == 6) {
                    x = a[4];
                } else if (a[3] == GLSL_S_MAX && l == 7 && a[4] < bound && a[5] < bound) {
                    uint32_t pa = a[4], pb = a[5], ra = pa, rb = pb;
                    for (int k = 0; k < 8 && ra < bound && bc_src[ra] && bc_src[ra] != ra; k++) ra = bc_src[ra];
                    for (int k = 0; k < 8 && rb < bound && bc_src[rb] && bc_src[rb] != rb; k++) rb = bc_src[rb];
                    uint32_t nb = rb < bound ? neg_src[rb] : 0;
                    for (int k = 0; k < 8 && nb && nb < bound && bc_src[nb] && bc_src[nb] != nb; k++) nb = bc_src[nb];
                    uint32_t na = ra < bound ? neg_src[ra] : 0;
                    for (int k = 0; k < 8 && na && na < bound && bc_src[na] && bc_src[na] != na; k++) na = bc_src[na];
                    if (nb && nb == ra) x = pa;
                    else if (na && na == rb) x = pb;
                }
                if (x) {
                    int found = 0;
                    for (int t = 0; t < ntys; t++) if (tys[t].ty == ty) { found = 1; break; }
                    if (!found && ntys < 16)
                        tys[ntys++] = (NvIabsTy){.ty = ty, .elem_ty = elem, .cnt = is_i32[ty] ? 1 : vec_cnt[ty]};
                    if (found || ntys <= 16) nhits++;
                }
            }
        }
        i += l;
    }
    if (!nhits || !ntys) goto out;

    uint32_t next_id = bound;
    size_t cap_words = (size_t)n + (size_t)nhits * 10 + (size_t)ntys * 24 + 16;
    o = malloc(cap_words * 4);
    if (!o) goto out;
    uint64_t on = 5;
    memcpy(o, w, 5 * 4);

    for (uint64_t i = 5; i < n;) {
        uint32_t op = w[i] & 0xffff, l = w[i] >> 16;
        const uint32_t *a = w + i + 1;
        if (i == first_fn) {
            for (int t = 0; t < ntys; t++) {
                uint32_t s31 = next_id++, s1 = next_id++;
                o[on++] = (4u << 16) | OP_CONSTANT; o[on++] = tys[t].elem_ty; o[on++] = s31; o[on++] = 31u;
                o[on++] = (4u << 16) | OP_CONSTANT; o[on++] = tys[t].elem_ty; o[on++] = s1;  o[on++] = 1u;
                if (tys[t].cnt == 1) {
                    tys[t].c31 = s31;
                    tys[t].c1 = s1;
                } else {
                    uint32_t v31 = next_id++, v1 = next_id++;
                    o[on++] = ((3u + tys[t].cnt) << 16) | OP_CONSTANT_COMPOSITE;
                    o[on++] = tys[t].ty; o[on++] = v31;
                    for (uint32_t c = 0; c < tys[t].cnt; c++) o[on++] = s31;
                    o[on++] = ((3u + tys[t].cnt) << 16) | OP_CONSTANT_COMPOSITE;
                    o[on++] = tys[t].ty; o[on++] = v1;
                    for (uint32_t c = 0; c < tys[t].cnt; c++) o[on++] = s1;
                    tys[t].c31 = v31;
                    tys[t].c1 = v1;
                }
            }
        }
        int rewritten = 0;
        if (i >= first_fn && op == OP_EXT_INST && l >= 6 && a[0] < bound && a[2] == glsl_ext) {
            int ti = -1;
            for (int t = 0; t < ntys; t++) if (tys[t].ty == a[0]) { ti = t; break; }
            if (ti >= 0) {
                uint32_t x = 0;
                if (a[3] == GLSL_S_ABS && l == 6) {
                    x = a[4];
                } else if (a[3] == GLSL_S_MAX && l == 7 && a[4] < bound && a[5] < bound) {
                    uint32_t pa = a[4], pb = a[5], ra = pa, rb = pb;
                    for (int k = 0; k < 8 && ra < bound && bc_src[ra] && bc_src[ra] != ra; k++) ra = bc_src[ra];
                    for (int k = 0; k < 8 && rb < bound && bc_src[rb] && bc_src[rb] != rb; k++) rb = bc_src[rb];
                    uint32_t nb = rb < bound ? neg_src[rb] : 0;
                    for (int k = 0; k < 8 && nb && nb < bound && bc_src[nb] && bc_src[nb] != nb; k++) nb = bc_src[nb];
                    uint32_t na = ra < bound ? neg_src[ra] : 0;
                    for (int k = 0; k < 8 && na && na < bound && bc_src[na] && bc_src[na] != na; k++) na = bc_src[na];
                    if (nb && nb == ra) x = pa;
                    else if (na && na == rb) x = pb;
                }
                if (x) {
                    uint32_t ty = a[0], res = a[1];
                    uint32_t shr_id = next_id++, sgn_id = next_id++;
                    o[on++] = (5u << 16) | OP_SHIFT_RIGHT_ARITHMETIC; o[on++] = ty; o[on++] = shr_id; o[on++] = x; o[on++] = tys[ti].c31;
                    o[on++] = (5u << 16) | OP_BITWISE_OR;             o[on++] = ty; o[on++] = sgn_id; o[on++] = shr_id; o[on++] = tys[ti].c1;
                    o[on++] = (5u << 16) | OP_I_MUL;                  o[on++] = ty; o[on++] = res;    o[on++] = x; o[on++] = sgn_id;
                    rewritten = 1;
                }
            }
        }
        if (!rewritten) {
            memcpy(o + on, w + i, l * 4);
            on += l;
        }
        i += l;
    }
    o[3] = next_id;
    *out_n = on;
    LOG_ONCE("vk: NVIDIA IABS SPIR-V safety rewrite active (SAbs/SMax(x,-x) -> sign-multiply)");
out:
    free(is_i32); free(is_zero); free(vec_elem); free(vec_cnt); free(bc_src); free(neg_src);
    return o;
}

static PipeMod make_stage_mod_linked(const GfxShader *src, const uint32_t *w, uint64_t words, int geometry_chain) {
    PipeMod pm = {0};
    uint64_t fixed_n = 0;
    uint32_t *fixed = geometry_chain ? spirv_fixup_linked(w, words, &fixed_n, 1) : spirv_fixup(w, words, &fixed_n);
    if (fixed) w = fixed, words = fixed_n;
    uint64_t layer_n = 0;
    uint32_t *layer = spirv_layer_from_viewport(w, words, &layer_n);
    if (layer) {
        if (fixed) free(fixed);
        fixed = layer;
        w = fixed;
        words = layer_n;
    }
    uint64_t iabs_n = 0;
    uint32_t *iabs = spirv_fix_nv_iabs(w, words, &iabs_n);
    if (iabs) {
        if (fixed) free(fixed);
        fixed = iabs;
        w = fixed;
        words = iabs_n;
    }
    static int fmz_mode = -1;   // 0 off, 1 vertex only, 2 graphics (skip compute), 3 every stage
    if (fmz_mode < 0) {
        const char *e = cfg_get("TOTK_FMZ");
        // Default "all" on NVIDIA and Intel GPUs (covers compute skinning/particle shaders that multiply by 0*Inf/NaN);
        // keep "graphics" on AMD where FMZ compute rewrites can stall LLPC compilation.
        const VkCtx *vc = vk_ctx();
        int def_mode = (vc && (vc->gpu_is_nvidia || vc->gpu_is_intel)) ? 3 : 2;
        fmz_mode = !e ? def_mode : !strcmp(e, "0") || !*e ? 0 : !strcmp(e, "vertex") ? 1 : !strcmp(e, "graphics") ? 2 : !strcmp(e, "all") ? 3 : def_mode;
        if (e && *e && strcmp(e, "0") && strcmp(e, "vertex") && strcmp(e, "graphics") && strcmp(e, "all"))
            rt_log("vk: DKB_FMZ=%s ignored, using %s (use 0, vertex, graphics or all)", e, def_mode == 3 ? "all" : "graphics");
    }
    // DKB_FMZ_SEL=<mask>:<value> (hex, bisection aid for #75): only modules whose FNV-1a 64 hash before the rewrite
    // satisfies (hash & mask) == value get the FMZ rewrite, so a run can cover a fixed half, quarter, ... of them.
    static uint64_t fmz_sel_mask, fmz_sel_val;
    static int fmz_sel_read;
    if (!fmz_sel_read) {
        fmz_sel_read = 1;
        const char *s = cfg_get("TOTK_FMZ_SEL");
        char *end;
        if (s && *s) {
            fmz_sel_mask = strtoull(s, &end, 16);
            if (*end == ':') fmz_sel_val = strtoull(end + 1, NULL, 16) & fmz_sel_mask;
            else fmz_sel_mask = 0;
        }
    }
    uint32_t *fmz = NULL;
    uint64_t pre_h = 0xcbf29ce484222325ull;
    if (fmz_mode && fmz_sel_mask)
        for (uint64_t i = 0; i < words * 4; i++) pre_h = (pre_h ^ ((const uint8_t *)w)[i]) * 0x100000001b3ull;
    if (fmz_mode && (!fmz_sel_mask || (pre_h & fmz_sel_mask) == fmz_sel_val)) {
        uint64_t fmz_n = 0;
        unsigned nm = 0, nf = 0;
        fmz = spirv_fmz(w, words, fmz_mode, &fmz_n, &nm, &nf);
        if (fmz) {
            w = fmz, words = fmz_n;
            if (rt_trace & RT_TRACE_GFX) {
                uint64_t h = 0xcbf29ce484222325ull;
                for (uint64_t i = 0; i < words * 4; i++) h = (h ^ ((const uint8_t *)w)[i]) * 0x100000001b3ull;
                rt_log("vk: FMZ rewrite %016llx mul=%u fma=%u", (unsigned long long)h, nm, nf);
            }
        }
    }
    spv_dump(w, words, src);
    uint64_t ov_n = 0;
    uint32_t *ov = spv_override(w, words, &ov_n);
    if (ov) w = ov, words = ov_n;
    if (vk_ctx()->has_maintenance5) {
        uint32_t *kept = NULL;
        if (w == ov) { kept = ov; ov = NULL; }
        else if (w == fmz) { kept = fmz; fmz = NULL; }
        else if (w == fixed) { kept = fixed; fixed = NULL; }
        else {
            kept = malloc((size_t)words * 4);
            if (kept) memcpy(kept, w, (size_t)words * 4);
        }
        if (kept) {
            pm.owned = kept;
            pm.ci = (VkShaderModuleCreateInfo){.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                               .codeSize = (size_t)words * 4, .pCode = kept};
            pm.ok = 1;
            LOG_ONCE("vk14: maintenance5 inline shader modules active (zero vkCreateShaderModule churn)");
        }
    } else {
        VkShaderModuleCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = (size_t)words * 4, .pCode = w};
        VkShaderModule m = VK_NULL_HANDLE;
        if (vkCreateShaderModule(P.device, &ci, NULL, &m) == VK_SUCCESS) {
            pm.handle = m;
            pm.ok = 1;
        }
    }
    free(ov);
    free(fmz);
    free(fixed);
    return pm;
}

static PipeMod make_stage_mod(const GfxShader *src, const uint32_t *w, uint64_t words) {
    return make_stage_mod_linked(src, w, words, 0);
}

// Experimental GS accepts a deliberately bounded interface: unpacked 32-bit
// scalar/vectors, the GS outer vertex array, and numeric built-in blocks. Parse
// the same fixup used at upload, rather than infer widths/counts from Locations.
// Vulkan Shader Interfaces: the outer GS array is disregarded for matching and
// component limits include built-ins. Device checks use VkPhysicalDeviceLimits.
typedef struct {
    uint32_t op, x, y, type, storage, location, builtin;
    uint8_t component, listed, block, flat, invariant, interpolation, unsupported;
} GeometryId;
typedef struct {
    uint32_t mask, components;
    GfxShaderIo io[32];
    uint8_t invariant[32];
    uint64_t builtin_mask, builtin[64];
    uint64_t standalone_builtins;
    uint8_t block_members, block_invariant, block_builtin[16];
    uint8_t system_inputs; // bit 0: subgroup lane ID, bit 1: subgroup less-than mask; neither is VS-linked
} GeometryInterface;

// These standalone GS inputs are supplied by the implementation, not the VS.
// Match the exact U32 forms emitted by Ryujinx IoMap, without putting large
// BuiltIn IDs into the per-vertex 64-bit mask or consuming vertex components.
static int geometry_system_input(const GeometryId *id, uint32_t bound, const GeometryId *var,
                                 uint32_t type, uint8_t *seen) {
    uint32_t builtin = var->builtin - 1;
    uint8_t bit = builtin == 41 ? 1 : builtin == 4420 ? 2 : 0;
    if (!bit || (*seen & bit) || var->location || var->component || var->invariant ||
        var->interpolation || var->unsupported || var->block || !type || type >= bound) return 0;
    if (bit == 2) {
        if (id[type].op != 23 || id[type].y != 4) return 0;
        type = id[type].x;
        if (!type || type >= bound) return 0;
    }
    if (id[type].op != 21 || id[type].x != 32 || id[type].y) return 0;
    *seen |= bit;
    return 1;
}

// Reject known subgroup extension families without rejecting unrelated shader
// extensions. The literal must terminate within its instruction, with zero pad.
static int geometry_subgroup_extension(const uint32_t *words, uint32_t count) {
    if (!count) return 0;
    const char *name = (const char *)words;
    size_t bytes = (size_t)count * 4;
    const char *end = memchr(name, 0, bytes);
    if (!end || end == name) return 0;
    for (const char *p = end + 1; p < name + bytes; p++) if (*p) return 0;
    static const char *tokens[] = {"subgroup", "sub_group", "group_non_uniform", "shader_ballot"};
    for (unsigned t = 0; t < sizeof tokens / sizeof *tokens; t++) {
        size_t length = strlen(tokens[t]);
        for (const char *p = name; (size_t)(end - p) >= length; p++) {
            size_t i;
            for (i = 0; i < length; i++) {
                unsigned char c = (unsigned char)p[i];
                if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
                if (c != (unsigned char)tokens[t][i]) break;
            }
            if (i == length) return 0;
        }
    }
    return 1;
}

// Capability support applies even without an instruction; stage support is a
// separate requirement for actual subgroup-scoped group operations (Vulkan
// SPIR-V appendix, VUID-RuntimeSpirv-None-06343). The required-size pin is not
// evidence for either. Admit only the group families currently emitted here.
static int geometry_subgroups(const GfxShader *s, uint8_t system_inputs) {
    uint64_t words = 0;
    const uint32_t *w = gfx_shader_spirv(s, &words);
    if (!w || words < 5 || !w[3] || w[3] > (1u << 16)) return 0;
    uint32_t bound = w[3], declared = 0, operations = 0;
    GeometryId *id = calloc(bound, sizeof *id);
    int ok = 0;
    if (!id) return 0;
    for (uint64_t i = 5; i < words;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (!n || n > words - i) goto done;
        const uint32_t *a = w + i + 1;
        if (op == 17) {
            if (n != 2) goto done;
            if (a[0] >= 61 && a[0] <= 68) declared |= 1u << (a[0] - 61);
            else if (a[0] == 58 || a[0] == 4423 || a[0] == 4431 || a[0] == 5297 ||
                     (a[0] >= 5568 && a[0] <= 5570) || a[0] == 5579 ||
                     (a[0] >= 5696 && a[0] <= 5698)) goto done;
        } else if (op == 10) {
            if (!geometry_subgroup_extension(a, n - 1)) goto done;
        } else if (op == 21 && n == 4 && a[0] < bound) {
            id[a[0]].op = op; id[a[0]].x = a[1]; id[a[0]].y = a[2];
        } else if (op == 43 && n == 4 && a[1] < bound) {
            id[a[1]].op = op; id[a[1]].type = a[0]; id[a[1]].x = a[2];
        } else if (op >= 333 && op <= 366) {
            if (n < 5 || op == 333 || op > 348 || !a[2] || a[2] >= bound) goto done;
            uint32_t expected = (op <= 336 || op == 338 || op == 339 || op == 340 || op == 343 || op == 344) ? 5 : 6;
            if (n != expected) goto done;
            const GeometryId *scope = &id[a[2]];
            if (scope->op != 43 || scope->x != 3 || !scope->type || scope->type >= bound ||
                id[scope->type].op != 21 || id[scope->type].x != 32 || id[scope->type].y) goto done;
            operations |= op <= 336 ? VK_SUBGROUP_FEATURE_VOTE_BIT :
                op <= 344 ? VK_SUBGROUP_FEATURE_BALLOT_BIT : op <= 346 ? VK_SUBGROUP_FEATURE_SHUFFLE_BIT :
                VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
        } else if ((op >= 259 && op <= 271) || op == 5296 || op == 224 ||
                   (op >= 4421 && op <= 4422) || (op >= 4428 && op <= 4430) || op == 4432 ||
                   (op >= 5000 && op <= 5007) || (op >= 5571 && op <= 5578) ||
                   (op >= 5580 && op <= 5581) || (op >= 5713 && op <= 5816)) goto done;
        i += n;
    }
    // The specialized GroupNonUniform capabilities imply GroupNonUniform;
    // Ryujinx does not repeat that base declaration in generated modules.
    if (declared) declared |= VK_SUBGROUP_FEATURE_BASIC_BIT;
    uint32_t required = (system_inputs & 1 ? VK_SUBGROUP_FEATURE_BASIC_BIT : 0) |
                        (system_inputs & 2 ? VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT : 0);
    if ((required | operations) & ~declared) goto done;
    // The selected system-input subset also requires reported GS support.
    // This is a conservative admission policy, not a claim that a builtin load
    // itself is a group operation covered by VUID 06343.
    if ((declared & ~P.subgroup_operations) ||
        ((system_inputs || operations) && !(P.subgroup_stages & VK_SHADER_STAGE_GEOMETRY_BIT))) goto done;
    ok = 1;
done:
    free(id);
    return ok;
}

static int geometry_numeric(const GeometryId *id, uint32_t bound, uint32_t type, int array,
                            uint32_t *components, uint64_t *signature, GfxShaderIo *io) {
    if (!type || type >= bound) return 0;
    const GeometryId *t = &id[type];
    if (array && t->op == 28) {
        if (!t->y || t->y >= bound || id[t->y].op != 43 || !id[t->y].type || id[t->y].type >= bound ||
            id[id[t->y].type].op != 21 || id[id[t->y].type].x != 32 || !id[t->y].x || id[t->y].x > 4096) return 0;
        uint32_t count;
        uint64_t element;
        GfxShaderIo ignored;
        if (!geometry_numeric(id, bound, t->x, 0, &count, &element, &ignored)) return 0;
        *components = count * id[t->y].x;
        *signature = element | (uint64_t)id[t->y].x << 32 | UINT64_C(1) << 63;
        return 1;
    }
    uint32_t count = 1;
    if (t->op == 23) {
        count = t->y;
        if (count < 2 || count > 4 || !t->x || t->x >= bound) return 0;
        t = &id[t->x];
    }
    if (t->op == 21 && t->y > 1) return 0;
    uint32_t kind = t->op == 22 ? 1 : t->op == 21 ? (t->y ? 2 : 3) : t->op == 20 ? 4 : 0;
    if (!kind || (kind != 4 && t->x != 32) || (kind == 4 && count != 1)) return 0;
    *components = count;
    *signature = kind | (uint64_t)(kind == 4 ? 1 : 32) << 8 | (uint64_t)count << 16;
    *io = (GfxShaderIo){(uint8_t)(kind - 1), (uint8_t)count, 0, (uint8_t)(kind == 4 ? 1 : 32)};
    return 1;
}

static int geometry_member(const uint32_t *w, uint64_t words, uint32_t type, uint32_t member,
                           uint32_t *builtin, uint32_t *invariant) {
    int found = 0;
    *invariant = 0;
    for (uint64_t i = 5; i < words;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (!n || n > words - i) return 0;
        if (op == 72 && n >= 4 && w[i + 1] == type && w[i + 2] == member) {
            if (w[i + 3] == 11) {
                if (n != 5 || found++ || w[i + 4] >= 64) return 0;
                *builtin = w[i + 4];
            } else if (w[i + 3] == 18 && n == 4) *invariant = 1;
            else if (w[i + 3] != 0 || n != 4) return 0;
        }
        i += n;
    }
    return found == 1;
}

static int geometry_interface(const GfxShader *s, uint32_t storage, uint32_t vertices, GeometryInterface *out) {
    memset(out, 0, sizeof *out);
    uint64_t words = 0, fixed_words = 0;
    const uint32_t *w = gfx_shader_spirv(s, &words);
    if (!w || words < 5 || words > (1u << 20) || !w[3] || w[3] > (1u << 16)) return 0;
    int stage = gfx_shader_stage(s);
    uint32_t *fixed = spirv_fixup_linked(w, words, &fixed_words, stage == GFX_STAGE_VS);
    if (fixed) w = fixed, words = fixed_words;
    uint32_t bound = w[3], entries = 0;
    GeometryId *id = calloc(bound, sizeof *id);
    int ok = 0;
    if (!id) goto done;
    for (uint64_t i = 5; i < words;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (!n || n > words - i) goto done;
        const uint32_t *a = w + i + 1;
        if (op == 15) {
            if (n < 4 || entries++ || a[0] != (stage == GFX_STAGE_VS ? 0u : stage == GFX_STAGE_GS ? 3u : 4u)) goto done;
            const char *name = (const char *)(a + 2), *end = memchr(name, 0, (n - 3) * 4);
            if (!end || end - name != 4 || memcmp(name, "main", 4)) goto done;
            uint32_t start = 2 + ((uint32_t)(end - name) + 4) / 4;
            for (uint32_t j = start; j < n - 1; j++) {
                if (!a[j] || a[j] >= bound || id[a[j]].listed) goto done;
                id[a[j]].listed = 1;
            }
        } else if (op == 17 && n == 2) {
            if ((a[0] == 24 && !P.f_gs_point_size) || (a[0] == 32 && !P.f_clip) || (a[0] == 33 && !P.f_cull) ||
                (a[0] == 57 && !P.f_multi_viewport) ||
                a[0] == 53 || a[0] == 54) goto done;       // transform feedback / geometry streams not supported here
        } else if (op == 220 || op == 221) goto done;    // stream emission needs a different contract
        else if (op == 73 || op == 74 || op == 75 || op == 332) goto done; // indirect decorations are not modeled
        else if (op == 71 && n >= 3 && a[0] < bound) {
            GeometryId *d = &id[a[0]];
            if (a[1] == 30) { if (n != 4 || a[2] >= 32 || d->location) goto done; d->location = a[2] + 1; }
            else if (a[1] == 11) {
                if (n != 4 || d->builtin) goto done;
                if (a[2] >= 64 && a[2] != 4420) d->unsupported = 1;
                else d->builtin = a[2] + 1;
            }
            else if (a[1] == 31) d->component = 1;
            else if (a[1] == 2) d->block = 1;
            else if (a[1] == 14) d->flat = 1;
            else if (a[1] == 13 || a[1] == 16 || a[1] == 17) d->interpolation = 1;
            else if (a[1] == 18) d->invariant = 1;
            else if (a[1] == 15 || a[1] == 5271 || a[1] == 5285) goto done;
            else if (a[1] != 0) d->unsupported = 1;
        } else if ((op == 20 || op == 21 || op == 22 || op == 23 || op == 28 || op == 30 || op == 32) && n >= 2 && a[0] < bound) {
            GeometryId *t = &id[a[0]];
            t->op = op;
            if (op == 30) t->x = (uint32_t)i + 2, t->y = n - 2;
            else if (op == 32) { if (n != 4) goto done; t->x = a[2]; t->y = a[1]; }
            else { if (n >= 3) t->x = a[1]; if (n >= 4) t->y = a[2]; }
        } else if (op == 43 && n == 4 && a[1] < bound) id[a[1]].op = op, id[a[1]].x = a[2], id[a[1]].type = a[0];
        else if (op == 59 && n >= 4 && a[1] < bound) id[a[1]].type = a[0], id[a[1]].storage = a[2];
        i += n;
    }
    if (entries != 1) goto done;
    for (uint32_t v = 1; v < bound; v++) {
        GeometryId *var = &id[v];
        if (!var->listed) continue;
        if (!var->type || var->type >= bound || id[var->type].op != 32 || id[var->type].y != var->storage) goto done;
        if (var->storage != storage) continue;
        uint32_t type = id[var->type].x;
        if (!type || type >= bound || var->component || var->unsupported ||
            (var->builtin && (var->interpolation || (var->flat && !(stage == GFX_STAGE_FS && storage == 1))))) goto done;
        if (var->builtin == 42 || var->builtin == 4421) {
            if ((stage != GFX_STAGE_GS && stage != GFX_STAGE_FS) || storage != 1 ||
                !geometry_system_input(id, bound, var, type, &out->system_inputs)) goto done;
            continue;
        }
        if (stage == GFX_STAGE_GS && storage == 1 && id[type].op == 28) {
            uint32_t length = id[type].y;
            if (!length || length >= bound || id[length].op != 43 || id[length].x != vertices ||
                !id[length].type || id[length].type >= bound || id[id[length].type].op != 21 ||
                id[id[length].type].x != 32) goto done;
            type = id[type].x;
            if (!type || type >= bound) goto done;
        } else if (stage == GFX_STAGE_GS && storage == 1 && var->builtin != 8 && var->builtin != 9) goto done;
        if (id[type].op == 30) {
            if (!id[type].block || id[type].unsupported || id[type].invariant || id[type].flat || id[type].interpolation ||
                var->flat || var->interpolation || var->location || var->builtin ||
                !id[type].y || id[type].y > 16 || out->block_members) goto done;
            out->block_members = (uint8_t)id[type].y;
            out->block_invariant = var->invariant;
            for (uint32_t member = 0; member < id[type].y; member++) {
                uint32_t builtin = 0, invariant = 0, components;
                uint64_t signature;
                GfxShaderIo ignored;
                if (!geometry_member(w, words, type, member, &builtin, &invariant) ||
                    !geometry_numeric(id, bound, w[id[type].x + member], 1, &components, &signature, &ignored) ||
                    (out->builtin_mask & (UINT64_C(1) << builtin))) goto done;
                out->builtin_mask |= UINT64_C(1) << builtin;
                out->block_builtin[member] = (uint8_t)builtin;
                out->builtin[builtin] = signature | (uint64_t)invariant << 62;
                out->components += components;
            }
        } else {
            uint32_t components;
            uint64_t signature;
            GfxShaderIo io;
            if (!geometry_numeric(id, bound, type, var->builtin != 0, &components, &signature, &io)) goto done;
            if (var->location && !var->builtin) {
                uint32_t location = var->location - 1;
                if (io.scalar_bits != 32 || io.type > GFX_TYPE_UINT || (out->mask >> location & 1) ||
                    (stage == GFX_STAGE_FS && io.type != GFX_TYPE_FLOAT && !var->flat)) goto done;
                out->mask |= 1u << location;
                out->io[location] = io;
                out->invariant[location] = var->invariant;
            } else if (var->builtin && !var->location) {
                uint32_t builtin = var->builtin - 1;
                if (out->builtin_mask & (UINT64_C(1) << builtin)) goto done;
                out->builtin_mask |= UINT64_C(1) << builtin;
                out->standalone_builtins |= UINT64_C(1) << builtin;
                out->builtin[builtin] = signature | (uint64_t)var->invariant << 62;
            } else goto done;
            out->components += components;
        }
    }
    GfxShaderIo reflected[32];
    uint32_t mask = storage == 1 ? gfx_shader_inputs(s, reflected) : gfx_shader_outputs(s, reflected);
    if (mask != out->mask) goto done;
    for (unsigned i = 0; i < 32; i++) if (mask >> i & 1)
        if (reflected[i].packed || reflected[i].scalar_bits != 32 || reflected[i].type != out->io[i].type ||
            reflected[i].comps != out->io[i].comps) goto done;
    ok = 1;
done:
    free(id), free(fixed);
    return ok;
}

static int geometry_link(const GeometryInterface *producer, const GeometryInterface *consumer) {
    if (consumer->mask & ~producer->mask) return 0;
    for (unsigned i = 0; i < 32; i++) if (consumer->mask >> i & 1)
        if (memcmp(&producer->io[i], &consumer->io[i], sizeof producer->io[i]) ||
            producer->invariant[i] != consumer->invariant[i]) return 0;
    return 1;
}

static int geometry_locations(uint32_t mask, uint32_t limit) {
    for (unsigned i = 0; i < 32; i++) if ((mask >> i & 1) && i >= limit / 4) return 0;
    return 1;
}

static int geometry_builtin_link(const GeometryInterface *producer, const GeometryInterface *consumer) {
    // Built-in blocks match as structures, not as an unordered subset of their
    // BuiltIn IDs (VUID-RuntimeSpirv-OpVariable-08746). GS outer vertex arrays have
    // already been removed by geometry_interface. Unsupported blocks fail there.
    if (consumer->block_members) {
        if (producer->block_members != consumer->block_members ||
            producer->block_invariant != consumer->block_invariant) return 0;
        for (unsigned i = 0; i < consumer->block_members; i++) {
            unsigned builtin = consumer->block_builtin[i];
            if (producer->block_builtin[i] != builtin || producer->builtin[builtin] != consumer->builtin[builtin]) return 0;
        }
    }
    const uint64_t per_vertex = UINT64_C(1) | UINT64_C(1) << 1 | UINT64_C(1) << 3 | UINT64_C(1) << 4;
    return !(consumer->standalone_builtins & per_vertex & ~producer->standalone_builtins);
}

static int geometry_per_vertex(const GeometryInterface *io, const VkPhysicalDeviceLimits *limits) {
    uint32_t distances = 0;
    const uint64_t scalar = 1 | UINT64_C(32) << 8 | UINT64_C(1) << 16;
    for (unsigned i = 0; i < 5; i++) if (io->builtin_mask >> i & 1) {
        uint64_t signature = io->builtin[i] & ~(UINT64_C(1) << 62); // Invariant does not change the type
        if (i == 0) { if (signature != (1 | UINT64_C(32) << 8 | UINT64_C(4) << 16)) return 0; }
        else if (i == 1) { if (signature != scalar) return 0; }
        else if (i == 3 || i == 4) {
            uint32_t n = (uint32_t)(signature >> 32) & 0x3fffffff;
            if (!(signature >> 63) || (uint32_t)signature != scalar || !n ||
                n > (i == 3 ? limits->maxClipDistances : limits->maxCullDistances)) return 0;
            distances += n;
        } else return 0;
    }
    return distances <= limits->maxCombinedClipAndCullDistances;
}

static const char *geometry_validate(const VkPipeState *s, const VkPhysicalDeviceLimits *limits) {
    static const uint8_t input_vertices[] = {0, 1, 2, 4, 3, 6};
    if (!s->vs || !s->gs || gfx_shader_stage(s->vs) != GFX_STAGE_VS ||
        (s->fs && gfx_shader_stage(s->fs) != GFX_STAGE_FS)) return "geometry shader stage mismatch";
    const GfxShaderGeometry *g = gfx_shader_geometry(s->gs);
    if (!P.f_geometry) return "device has no geometryShader";
    if (s->gs_prepared || s->tcs || s->tes) {
        if (!g || g->output < GFX_GEOMETRY_OUTPUT_POINTS || g->output > GFX_GEOMETRY_OUTPUT_TRIANGLE_STRIP)
            return "geometry input/stage contract differs from draw";
        uint8_t gi = (s->gs_prepared && s->prim == NVN_DRAW_PRIMITIVE_QUADS) ? GFX_GEOMETRY_TRIANGLES
                                                                            : vk_geometry_input(s->prim);
        if (!(s->tcs || s->tes) && (!gi || gi != g->input))
            return "geometry input/stage contract differs from draw";
        if (!g->invocations || g->invocations > limits->maxGeometryShaderInvocations || !g->max_output_vertices ||
            g->max_output_vertices > limits->maxGeometryOutputVertices)
            return "geometry invocation/output-vertex device limit";
        const GfxShader *shaders[] = {s->vs, s->tcs, s->tes, s->gs};
        for (unsigned j = 0; j < 4; j++) if (shaders[j]) for (int kind = GFX_RES_SSBO; kind < GFX_RES_KINDS; kind++) {
            const GfxShaderRes *res;
            int count = gfx_shader_resources(shaders[j], kind, &res);
            for (int i = 0; i < count; i++)
                if (!P.f_vertex_stores && ((kind == GFX_RES_SSBO && (res[i].flags & 1)) ||
                                          (kind == GFX_RES_IMG && (res[i].flags & 4))))
                    return "pre-raster stores require vertexPipelineStoresAndAtomics";
        }
        return NULL;
    }
    if (!g ||
        (g->version != GFX_GEOMETRY_VERSION && g->version != GFX_GEOMETRY_PASSTHROUGH_VERSION) || g->passthrough ||
        !vk_geometry_input(s->prim) || vk_geometry_input(s->prim) != g->input ||
        g->input_vertices != input_vertices[g->input] || g->output < GFX_GEOMETRY_OUTPUT_POINTS ||
        g->output > GFX_GEOMETRY_OUTPUT_TRIANGLE_STRIP) return "geometry input/stage contract differs from draw";
    if (g->version == GFX_GEOMETRY_PASSTHROUGH_VERSION &&
        (!s->fs || g->input != GFX_GEOMETRY_TRIANGLES || g->output != GFX_GEOMETRY_OUTPUT_TRIANGLE_STRIP ||
         (g->invocations != 1 && g->invocations != 16) || g->max_output_vertices != 3))
        return "unsupported portable geometry contract";
    // VUID-VkGraphicsPipelineCreateInfo-shaderTessellationAndGeometryPointSize-08776
    // requires PointSize on every emitted point. A declaration is not proof of
    // those writes. Polygon-mode points can also consume last-stage PointSize
    // depending on polygonModePointSize; that property is not contracted here.
    if (g->output == GFX_GEOMETRY_OUTPUT_POINTS || s->poly.mode == NVN_POLYGON_MODE_POINT)
        return "geometry point-size emission/rasterization is not implemented";
    if (!g->invocations || g->invocations > limits->maxGeometryShaderInvocations || !g->max_output_vertices ||
        g->max_output_vertices > limits->maxGeometryOutputVertices) return "geometry invocation/output-vertex device limit";
    const GfxShader *shaders[] = {s->vs, s->gs};
    for (unsigned j = 0; j < 2; j++) for (int kind = GFX_RES_SSBO; kind < GFX_RES_KINDS; kind++) {
        const GfxShaderRes *res;
        int count = gfx_shader_resources(shaders[j], kind, &res);
        for (int i = 0; i < count; i++)
            if (!P.f_vertex_stores && ((kind == GFX_RES_SSBO && (res[i].flags & 1)) ||
                                      (kind == GFX_RES_IMG && (res[i].flags & 4)))) return "pre-raster stores require vertexPipelineStoresAndAtomics";
    }
    GeometryInterface vo, gi, go, fi;
    if (!geometry_interface(s->vs, 3, 0, &vo)) return "unsupported vertex output interface or missing scalar-width metadata";
    if (!geometry_interface(s->gs, 1, g->input_vertices, &gi)) return "unsupported geometry input interface or missing scalar-width metadata";
    if (!geometry_interface(s->gs, 3, 0, &go)) return "unsupported geometry output interface or missing scalar-width metadata";
    if (!geometry_subgroups(s->gs, gi.system_inputs)) return "unsupported geometry subgroup capability, operation or stage";
    uint64_t per_vertex = UINT64_C(1) | UINT64_C(1) << 1 | UINT64_C(1) << 3 | UINT64_C(1) << 4;
    uint64_t generated = (UINT64_C(1) << 7) | (UINT64_C(1) << 8); // PrimitiveId / InvocationId are not VS outputs
    uint64_t per_view = (UINT64_C(1) << 9) | (UINT64_C(1) << 10); // Layer / ViewportIndex GS outputs
    if ((gi.builtin_mask & ~(per_vertex | generated)) || (go.builtin_mask & ~(per_vertex | per_view)))
        return "geometry built-in outside the supported per-vertex subset";
    const uint64_t scalar_int = 2 | UINT64_C(32) << 8 | UINT64_C(1) << 16;
    for (unsigned i = 7; i <= 8; i++)
        if ((gi.builtin_mask >> i & 1) && gi.builtin[i] != scalar_int) return "geometry invocation/primitive ID type mismatch";
    for (unsigned i = 9; i <= 10; i++)
        if ((go.builtin_mask >> i & 1) && (go.builtin[i] != scalar_int || !(go.standalone_builtins >> i & 1)))
            return "geometry layer/viewport output mismatch";
    if ((go.builtin_mask >> 10 & 1) && !P.f_multi_viewport) return "device has no multiViewport";
    if (!geometry_per_vertex(&vo, limits) || !geometry_per_vertex(&gi, limits) || !geometry_per_vertex(&go, limits))
        return "geometry per-vertex built-in type/device limit";
    uint64_t distance_components = 0;
    for (unsigned i = 3; i <= 4; i++) {
        if (gi.builtin_mask >> i & 1) distance_components += gi.builtin[i] >> 32 & 0x3fffffff;
        if (go.builtin_mask >> i & 1) distance_components += go.builtin[i] >> 32 & 0x3fffffff;
    }
    if (distance_components > limits->maxCombinedClipAndCullDistances)
        return "geometry combined input/output distance device limit";
    uint32_t vs_missing = gi.mask & ~vo.mask;
    if (vs_missing) {
        for (unsigned i = 0; i < 32; i++) if (vs_missing >> i & 1) {
            if (gi.io[i].packed || gi.io[i].scalar_bits != 32 || gi.io[i].type > GFX_TYPE_UINT || gi.invariant[i])
                return "vertex-to-geometry varying mismatch";
            vo.mask |= 1u << i;
            vo.io[i] = gi.io[i];
            vo.components += gi.io[i].comps ? gi.io[i].comps : 4;
        }
    }
    if (!geometry_link(&vo, &gi)) {
        for (unsigned i = 0; i < 32; i++) if ((gi.mask >> i & 1) &&
            (!(vo.mask >> i & 1) || memcmp(&vo.io[i], &gi.io[i], sizeof vo.io[i]) || vo.invariant[i] != gi.invariant[i])) {
            LOG_ONCE("vk_pipeline: VS->GS varying mismatch at loc %u (vo.mask=%#x gi.mask=%#x vs type=%u comps=%u inv=%u gs type=%u comps=%u inv=%u)",
                     i, vo.mask, gi.mask, vo.io[i].type, vo.io[i].comps, vo.invariant[i], gi.io[i].type, gi.io[i].comps, gi.invariant[i]);
            break;
        }
        return "vertex-to-geometry varying mismatch";
    }
    if (!geometry_builtin_link(&vo, &gi)) return "vertex-to-geometry built-in block mismatch";
    uint64_t need = gi.builtin_mask & ~generated;
    if ((need & ~vo.builtin_mask) || !(go.builtin_mask & 1)) return "geometry per-vertex built-in mismatch";
    for (unsigned i = 0; i < 64; i++) if ((need >> i & 1) && gi.builtin[i] != vo.builtin[i]) return "geometry built-in type mismatch";
    if (gi.components > limits->maxGeometryInputComponents || go.components > limits->maxGeometryOutputComponents ||
        (uint64_t)go.components * g->max_output_vertices > limits->maxGeometryTotalOutputComponents ||
        vo.components > limits->maxVertexOutputComponents || !geometry_locations(gi.mask, limits->maxGeometryInputComponents) ||
        !geometry_locations(go.mask, limits->maxGeometryOutputComponents) || !geometry_locations(vo.mask, limits->maxVertexOutputComponents))
        return "geometry interface component device limit";
    if (s->fs) {
        if (!geometry_interface(s->fs, 1, 0, &fi)) return "unsupported fragment input interface or missing scalar-width metadata";
        // VUID-VkGraphicsPipelineCreateInfo-pStages-00740 requires the GS to
        // write PrimitiveId on every path when FS reads it. This subset admits
        // no such GS output and must not inherit the rasterizer-generated ID.
        if (fi.builtin_mask & (UINT64_C(1) << 7)) return "geometry-to-fragment PrimitiveId output is not implemented";
        if (!geometry_link(&go, &fi)) return "geometry-to-fragment varying mismatch";
        if (fi.components > limits->maxFragmentInputComponents || !geometry_locations(fi.mask, limits->maxFragmentInputComponents))
            return "fragment input component device limit";
    }
    return NULL;
}

// ---- descriptor layouts

typedef struct {
    uint32_t n;
    VkDescriptorSetLayoutBinding b[MAX_BINDINGS];
    VkPipeBinding pb[MAX_BINDINGS];
} Bindings;

static VkDescriptorType descriptor_type(int kind, const GfxShaderRes *r) {
    int buffer = (r->type & 0xff) == 2;
    switch (kind) {
    case GFX_RES_UBO: return (r->flags & 2) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    case GFX_RES_SSBO: return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    case GFX_RES_TEX:
        if (buffer) return VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
        if (r->separate) LOG_ONCE("vk_pipeline: a separate texture handle: bound as SAMPLED_IMAGE");
        return r->separate ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    default: return buffer ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    }
}

static VkShaderStageFlags stage_bit(int stage) {
    switch (stage) {
    case GFX_STAGE_VS: return VK_SHADER_STAGE_VERTEX_BIT;
    case GFX_STAGE_TCS: return VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
    case GFX_STAGE_TES: return VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
    case GFX_STAGE_GS: return VK_SHADER_STAGE_GEOMETRY_BIT;
    case GFX_STAGE_FS: return VK_SHADER_STAGE_FRAGMENT_BIT;
    case GFX_STAGE_CS: return VK_SHADER_STAGE_COMPUTE_BIT;
    default: return 0;
    }
}

// One past the highest binding a shader uses (1 with no resources: binding 0 is the support buffer).
static uint32_t binding_span(const GfxShader *s) {
    uint32_t span = 1;
    for (int k = 0; k < GFX_RES_KINDS; k++) {
        const GfxShaderRes *r;
        int n = gfx_shader_resources(s, k, &r);
        for (int i = 0; i < n; i++)
            if (r[i].binding + (uint32_t)(r[i].count ? r[i].count : 1) > span) span = r[i].binding + (r[i].count ? r[i].count : 1);
    }
    return span;
}

// Adds a stage's resources with bindings b >= 1 moved by off; binding 0 (support buffer) is shared.
static int add_stage(Bindings *B, const GfxShader *s, uint32_t off) {
    int stage = gfx_shader_stage(s);
    VkShaderStageFlags bit = stage_bit(stage);
    if (!bit) return 0;
    if (!B->n) {
        B->b[0] = (VkDescriptorSetLayoutBinding){0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, 0, NULL};
        B->pb[0] = (VkPipeBinding){0, (uint8_t)stage, VK_PIPE_SUPPORT, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, 0, NULL};
        B->n = 1;
    }
    B->b[0].stageFlags |= bit;
    B->pb[0].stages |= bit;
    for (int k = 0; k < GFX_RES_KINDS; k++) {
        const GfxShaderRes *r;
        int n = gfx_shader_resources(s, k, &r);
        for (int i = 0; i < n; i++) {
            if (B->n == MAX_BINDINGS || !r[i].binding) return 0;
            VkDescriptorType t = descriptor_type(k, &r[i]);
            uint32_t binding = r[i].binding + off, count = r[i].count ? r[i].count : 1;
            if (binding > UINT16_MAX) return 0;           // VkPipeBinding must not truncate a stage's binding
            B->b[B->n] = (VkDescriptorSetLayoutBinding){binding, t, count, bit, NULL};
            B->pb[B->n] = (VkPipeBinding){(uint16_t)binding, (uint8_t)stage, (uint8_t)k, t, (uint16_t)count, bit, &r[i]};
            B->n++;
        }
    }
    return 1;
}

// The first binding a module's resource variables use that the binding list b[0..n) lacks (module bindings >= 1 moved
// by off), or -1. A reflection that misses a resource would otherwise hand the driver an invalid layout.
static int module_binding_missing(const GfxShader *s, const VkDescriptorSetLayoutBinding *b, uint32_t n, uint32_t off) {
    uint64_t words = 0;
    const uint32_t *w = gfx_shader_spirv(s, &words);
    for (uint64_t i = 5; w && i < words;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > words) break;
        if (op == SPV_OP_DECORATE && len >= 4 && w[i + 2] == SPV_DEC_BINDING) {
            uint32_t want = w[i + 3] + (w[i + 3] >= 1 ? off : 0), j = 0;
            while (j < n && b[j].binding != want) j++;
            if (j == n) return (int)w[i + 3];
        }
        i += len;
    }
    return -1;
}

// Checks every stage against its layout; 0 with why filled for a missing binding.
static int layout_covers(const VkPipeState *s, const Layout *l, uint32_t fs_off, char *why, size_t cap) {
    uint32_t nv = l->set1 ? l->n0 : l->n;
    int m = module_binding_missing(s->vs, l->b, nv, 0);
    const char *stage = "vertex";
    uint32_t off = binding_span(s->vs) - 1;
    if (m < 0 && s->tcs) {
        if (l->set1) { snprintf(why, cap, "tessellation requires a monolithic layout"); return 0; }
        m = module_binding_missing(s->tcs, l->b, l->n, off);
        stage = "tessellation control";
        off += binding_span(s->tcs) - 1;
    }
    if (m < 0 && s->tes) {
        if (l->set1) { snprintf(why, cap, "tessellation requires a monolithic layout"); return 0; }
        m = module_binding_missing(s->tes, l->b, l->n, off);
        stage = "tessellation evaluation";
        off += binding_span(s->tes) - 1;
    }
    if (m < 0 && s->gs) {
        if (l->set1) { snprintf(why, cap, "geometry requires a monolithic layout"); return 0; }
        m = module_binding_missing(s->gs, l->b, l->n, off);
        stage = "geometry";
    }
    if (m < 0 && s->fs) {
        m = l->set1 ? module_binding_missing(s->fs, l->b + l->n0, l->n - l->n0, 0) : module_binding_missing(s->fs, l->b, l->n, fs_off);
        stage = "fragment";
    }
    if (m >= 0) snprintf(why, cap, "the %s shader uses binding %d, which its reflection and layout lack", stage, m);
    return m < 0;
}

// The update template of a set whose bindings are b[0..n): one entry per binding, in order, over the packed array the
// replay fills from the set's first descriptor, a VkDescSlot per descriptor. The bind point follows the stages (compute
// layouts hold the compute stage only). VK_NULL_HANDLE when templates are off, for an empty set, for a push set
// without vkCmdPushDescriptorSetWithTemplateKHR or when creation fails: the replay then writes the set with write
// structs.
static VkDescriptorUpdateTemplate make_tpl(const VkDescriptorSetLayoutBinding *b, uint32_t n, VkDescriptorSetLayout sl,
                                           int push, VkPipelineLayout pl, uint32_t set) {
    if (!P.tpl || !n || (push && !P.tpl_push)) return VK_NULL_HANDLE;
    VkDescriptorUpdateTemplateEntry e[MAX_BINDINGS];
    size_t off = 0;
    VkShaderStageFlags stages = 0;
    for (uint32_t i = 0; i < n; i++) {
        e[i] = (VkDescriptorUpdateTemplateEntry){b[i].binding, 0, b[i].descriptorCount, b[i].descriptorType, off, sizeof(VkDescSlot)};
        off += sizeof(VkDescSlot) * b[i].descriptorCount;
        stages |= b[i].stageFlags;
    }
    VkDescriptorUpdateTemplateCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO, .descriptorUpdateEntryCount = n,
        .pDescriptorUpdateEntries = e,
        .templateType = push ? VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS_KHR : VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET,
        .descriptorSetLayout = sl,
        .pipelineBindPoint = stages & VK_SHADER_STAGE_COMPUTE_BIT ? VK_PIPELINE_BIND_POINT_COMPUTE : VK_PIPELINE_BIND_POINT_GRAPHICS,
        .pipelineLayout = pl, .set = set};
    VkDescriptorUpdateTemplate t;
    if (P.tpl_create(P.device, &ci, NULL, &t) != VK_SUCCESS) {
        LOG_ONCE("vk_pipeline: descriptor update template creation failed: that set is written with write structs");
        return VK_NULL_HANDLE;
    }
    return t;
}

// Finds or creates the layout of a binding list (sorted here); NULL on failure. Caller holds P.lock.
// Sorts a binding list by binding and hashes it into *h; the descriptor total, or -1 when a binding repeats.
static int64_t bindings_sort(Bindings *B, uint64_t *h) {
    for (uint32_t i = 1; i < B->n; i++)                     // insertion sort by binding; the lists are short
        for (uint32_t j = i; j > 0 && B->b[j - 1].binding > B->b[j].binding; j--) {
            VkDescriptorSetLayoutBinding t = B->b[j]; B->b[j] = B->b[j - 1]; B->b[j - 1] = t;
            VkPipeBinding u = B->pb[j]; B->pb[j] = B->pb[j - 1]; B->pb[j - 1] = u;
        }
    int64_t total = 0;
    for (uint32_t i = 0; i < B->n; i++) {
        if (i && B->b[i].binding == B->b[i - 1].binding) return -1;
        uint32_t k[4] = {B->b[i].binding, B->b[i].descriptorType, B->b[i].descriptorCount, B->b[i].stageFlags};
        *h = fnv(*h, k, sizeof k);
        total += B->b[i].descriptorCount;
    }
    return total;
}

// Whether a set of n bindings holding total descriptors may be a push-descriptor set: it fits maxPushDescriptors and
// no stage samples through more samplers than maxPerStageDescriptorSamplers. MoltenVK binds a push set slot by slot,
// and Metal has 16 sampler slots per stage ([[sampler(0..15)]]): a Bananza G-buffer fragment shader with more failed
// to compile and its draws were skipped. An ordinary set goes through Metal argument buffers there, which have no such
// slots. Other drivers report thousands of samplers per stage, so their sets stay as they were.
static int push_fits(const VkDescriptorSetLayoutBinding *b, uint32_t n, int64_t total) {
    if (total > (int64_t)P.max_push) return 0;
    static const VkShaderStageFlags st[] = {VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
                                            VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, VK_SHADER_STAGE_GEOMETRY_BIT,
                                            VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_COMPUTE_BIT};
    for (unsigned s = 0; s < sizeof st / sizeof *st; s++) {
        uint64_t k = 0;
        for (uint32_t i = 0; i < n; i++)
            if ((b[i].stageFlags & st[s]) && (b[i].descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                                              b[i].descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER))
                k += b[i].descriptorCount;
        if (k > P.max_stage_samplers) {
            LOG_ONCE("vk_pipeline: a stage samples through more than %u samplers: its bindings go in an ordinary "
                     "descriptor set instead of a push set (logged once)", P.max_stage_samplers);
            return 0;
        }
    }
    return 1;
}

static Layout *layout_get(Bindings *B) {
    uint64_t h = FNV0;
    int64_t total = bindings_sort(B, &h);
    if (total < 0) return NULL;
    Layout **head = &layouts[h % LAYOUT_BUCKETS];
    for (Layout *l = *head; l; l = l->next)
        if (l->hash == h && l->n == B->n && !memcmp(l->b, B->b, B->n * sizeof *B->b)) return l;
    Layout *l = calloc(1, sizeof *l + B->n * sizeof *B->b);
    if (!l) return NULL;
    l->hash = h, l->n = B->n;
    memcpy(l->b, B->b, B->n * sizeof *B->b);
    l->push = push_fits(l->b, l->n, total);
    VkDescriptorSetLayoutCreateInfo si = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                          .flags = l->push ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR : 0,
                                          .bindingCount = l->n, .pBindings = l->b};
    if (vkCreateDescriptorSetLayout(P.device, &si, NULL, &l->set) != VK_SUCCESS) {
        free(l);
        return NULL;
    }
    VkPipelineLayoutCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &l->set};
    if (vkCreatePipelineLayout(P.device, &pi, NULL, &l->layout) != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(P.device, l->set, NULL);
        free(l);
        return NULL;
    }
    l->tpl[0] = make_tpl(l->b, l->n, l->set, l->push, l->layout, 0);
    l->next = *head;
    *head = l;
    P.stats.layouts++;
    P.stats.push_layouts += (uint64_t)l->push;
    return l;
}

// Independent layouts (P.indep): the vertex stage's bindings in set 0, the fragment stage's in set 1 (empty without a
// fragment shader), each with its own support buffer at binding 0, the pipeline layout created with
// VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT so stage libraries can use it. Only the P.push_stage set is a
// push-descriptor set (a layout holds one), when it fits maxPushDescriptors; the other is allocated per draw from the
// command buffer's pools. On success *B holds both lists, set 0 first, VkPipeBinding.set filled in. Caller holds P.lock.
static Layout *layout_pair(Bindings *B, Bindings *F) {
    uint64_t h = fnv(FNV0, "indep", 5);
    int64_t tv = bindings_sort(B, &h);
    h = fnv(h, "|", 1);
    int64_t tf = bindings_sort(F, &h);
    if (tv < 0 || tf < 0 || B->n + F->n > MAX_BINDINGS) return NULL;
    uint32_t n0 = B->n, n = B->n + F->n;
    memcpy(B->b + n0, F->b, F->n * sizeof *F->b);
    memcpy(B->pb + n0, F->pb, F->n * sizeof *F->pb);
    for (uint32_t i = n0; i < n; i++) B->pb[i].set = 1;
    B->n = n;
    Layout **head = &layouts[h % LAYOUT_BUCKETS];
    for (Layout *l = *head; l; l = l->next)
        if (l->hash == h && l->set1 && l->n == n && l->n0 == n0 && !memcmp(l->b, B->b, n * sizeof *B->b)) return l;
    Layout *l = calloc(1, sizeof *l + n * sizeof *B->b);
    if (!l) return NULL;
    l->hash = h, l->n = n, l->n0 = n0;
    memcpy(l->b, B->b, n * sizeof *B->b);
    l->push = P.push_stage == GFX_STAGE_VS && push_fits(l->b, n0, tv);
    l->push1 = P.push_stage == GFX_STAGE_FS && F->n && push_fits(l->b + n0, n - n0, tf);
    VkDescriptorSetLayoutCreateInfo s0 = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                          .flags = l->push ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR : 0,
                                          .bindingCount = n0, .pBindings = l->b};
    VkDescriptorSetLayoutCreateInfo s1 = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                          .flags = l->push1 ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR : 0,
                                          .bindingCount = n - n0, .pBindings = l->b + n0};
    if (vkCreateDescriptorSetLayout(P.device, &s0, NULL, &l->set) != VK_SUCCESS) {
        free(l);
        return NULL;
    }
    if (vkCreateDescriptorSetLayout(P.device, &s1, NULL, &l->set1) != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(P.device, l->set, NULL);
        free(l);
        return NULL;
    }
    VkDescriptorSetLayout sets[2] = {l->set, l->set1};
    VkPipelineLayoutCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                     .flags = VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT, .setLayoutCount = 2,
                                     .pSetLayouts = sets};
    if (vkCreatePipelineLayout(P.device, &pi, NULL, &l->layout) != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(P.device, l->set, NULL);
        vkDestroyDescriptorSetLayout(P.device, l->set1, NULL);
        free(l);
        return NULL;
    }
    l->tpl[0] = make_tpl(l->b, n0, l->set, l->push, l->layout, 0);
    l->tpl[1] = make_tpl(l->b + n0, n - n0, l->set1, l->push1, l->layout, 1);
    l->next = *head;
    *head = l;
    P.stats.layouts++;
    P.stats.push_layouts += (uint64_t)(l->push | l->push1);
    return l;
}

// Vertex outputs with independent layouts: each vertex shader declares the union of the inputs of every fragment
// shader met with it (pipeline-keys.bin at the prewarm, then each pipeline built), so its module does not depend on the
// fragment shader of one pipeline. Unwritten ones read (0, 0, 0, 1) as before. TOTK_VS_OUTS=all declares all 32.
#define VS_OUTS_CAP 8192
static struct {
    PlatMutex lock;
    const GfxShader *vs[VS_OUTS_CAP];
    uint32_t mask[VS_OUTS_CAP];
    GfxShaderIo io[VS_OUTS_CAP][32];
    uint32_t n, full;
} VO = {.lock = PLAT_MUTEX_INIT};

// Adds fs's inputs (packed ones excepted) to vs's union; returns the union, types in io (the first type met wins).
static uint32_t vs_outs(const GfxShader *vs, const GfxShader *fs, GfxShaderIo io[32]) {
    GfxShaderIo fin[32];
    uint32_t need = fs ? gfx_shader_inputs(fs, fin) : 0, mask;
    for (int i = 0; i < 32; i++)
        if (need >> i & 1 && fin[i].packed) need &= ~(1u << i);
    plat_mutex_lock(&VO.lock);
    uint32_t j = (uint32_t)(((uintptr_t)vs >> 4) * 0x9e3779b1u) & (VS_OUTS_CAP - 1);
    while (VO.vs[j] && VO.vs[j] != vs) j = (j + 1) & (VS_OUTS_CAP - 1);
    if (!VO.vs[j] && VO.n + 1 >= VS_OUTS_CAP * 3 / 4) {   // full: this pair alone
        VO.full++;
        plat_mutex_unlock(&VO.lock);
        LOG_ONCE("vk_pipeline: vertex output union table full: outputs from the pair");
        memset(io, 0, 32 * sizeof *io);
        for (int i = 0; i < 32; i++)
            if (need >> i & 1) io[i] = fin[i];
        return need;
    }
    if (!VO.vs[j]) VO.vs[j] = vs, VO.n++;
    for (int i = 0; i < 32; i++)
        if (!(need >> i & 1)) continue;
        else if (!(VO.mask[j] >> i & 1)) VO.io[j][i] = fin[i], VO.mask[j] |= 1u << i;
        else if (VO.io[j][i].type == fin[i].type && VO.io[j][i].comps < fin[i].comps) VO.io[j][i].comps = fin[i].comps;
    mask = VO.mask[j];
    memcpy(io, VO.io[j], 32 * sizeof *io);
    plat_mutex_unlock(&VO.lock);
    return mask;
}

// ---- pipeline cache table

static Pipe *pipe_find(const void *key, size_t size, uint64_t h) {
    for (Pipe *p = pipes[h % PIPE_BUCKETS]; p; p = p->next)
        if (p->hash == h && p->key_size == size && !memcmp(p->key, key, size)) return p;
    return NULL;
}

// Stores a result (a failed one too, so it is not retried every draw). Caller holds P.lock.
static Pipe *pipe_add(const void *key, size_t size, uint64_t h, VkPipeline pipeline, const Layout *l, const Bindings *B,
                      VkPipelineBindPoint bp, uint32_t vs_inputs) {
    Pipe *p = calloc(1, sizeof *p + size);
    if (!p) return NULL;
    p->hash = h, p->key_size = size;
    memcpy(p->key, key, size);
    if (l && B) {
        p->bindings = malloc(B->n * sizeof *p->bindings);
        if (p->bindings) memcpy(p->bindings, B->pb, B->n * sizeof *p->bindings);
    }
    p->info = (VkPipeInfo){pipeline, l ? l->layout : VK_NULL_HANDLE, l ? l->set : VK_NULL_HANDLE, l ? l->push : 0, bp,
                           p->bindings ? B->n : 0, p->bindings, vs_inputs};
    p->info.set_layout1 = l ? l->set1 : VK_NULL_HANDLE;
    p->info.push1 = l ? l->push1 : 0;
    p->info.n_sets = l && l->set1 ? 2 : 1;
    if (l) p->info.tpl[0] = l->tpl[0], p->info.tpl[1] = l->tpl[1];
    p->lay = l;
    Pipe **head = &pipes[h % PIPE_BUCKETS];
    p->next = *head;
    *head = p;
    return p;
}

// ---- graphics pipelines

typedef struct {                       // normalized: zero where the state is dynamic or unused
    const GfxShader *vs, *fs, *gs;
    uint32_t color[8], depth, stencil; // VkFormat
    uint8_t n_color, samples, topo_class, minus_w;
    uint8_t clamp, poly_mode, a2c, logic_op;   // logic_op: VkLogicOp + 1 when enabled
    uint8_t blend_en, dsb, fbl, alpha;  // dsb: an enabled target blends with a SRC1 factor; fbl: VkPipeState.feedback;
                                       // alpha: NVN_ALPHA_FUNC_* of an alpha test (spirv_alpha_test), else 0
    uint32_t wmask;
    uint8_t blend[8][6];               // src, dst, op, src alpha, dst alpha, alpha op (VkBlendFactor / VkBlendOp)
    uint32_t attr_fmt[32], attr_off[32];
    uint8_t attr_bind[32];
    uint8_t rate[17];                  // per binding: 0 unused, 1 vertex, 2 instance
    uint8_t indep;                     // P.indep when built: the probe draws through both layouts
    uint8_t geometry_input, patch_size, gs_passthrough, gs_prepared;
    float alpha_ref;                   // 0 without an alpha test
    const GfxShader *tcs, *tes;
} GKey;

static int blendable(VkFormat f) {
    return f != VK_FORMAT_UNDEFINED && (format_features(f, 1) & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT);
}

static int target_count(const VkPipeState *s) {
    int n = 0;
    for (int i = 0; i < 8; i++)
        if (s->color_fmt[i]) n = i + 1;
    return n;
}

// SRC1 blend factors read the fragment shader's second output (dual-source blending); the pipeline then needs a
// fragment module whose output 1 is Location 0, Index 1 (spirv_dual_source).
static int is_src1(unsigned f) { return f >= NVN_BLEND_FUNC_SRC1_COLOR && f <= NVN_BLEND_FUNC_ONE_MINUS_SRC1_ALPHA; }
// Runs per draw (gkey_fill, target_wmask): only the blend factors of blend-enabled targets are read until one is SRC1,
// which TotK never sets (0 of 876 pipelines in the field and fight saves).
static int uses_src1(const VkPipeState *s) {
    for (uint32_t m = s->color.blend_en & 0xffu; m; m &= m - 1) {
        int i = __builtin_ctz(m);
        const blend_st *b = &s->blend[i];
        if ((is_src1(b->src_rgb) || is_src1(b->dst_rgb) || is_src1(b->src_a) || is_src1(b->dst_a)) &&
            i < target_count(s) && blendable(target_format(s->color_fmt[i], NULL, NULL)))
            return 1;
    }
    return 0;
}

// Colour write mask of target i: NVN's channel mask, zero for a target outside the fragment shader's output map (SPH
// omap). Maxwell leaves such a target untouched (nxnative 04-graphics.md, "Targets the fragment shader does not
// write"); Vulkan writes undefined values, and on AMD they lit grass in front of Link as flat lime. Zeros are wrong
// too: TOTK's half-res transparency pass binds its linear depth (R32F) as target 7, samples it in the same draws and
// writes only targets 0-2, 4 and 5; zeroed, the depth that later passes rebuild from it was 0 in tiles, and the fog
// over distant geometry showed rectangles of clear sky.
static uint32_t target_wmask(const VkPipeState *s, int i) {
    uint32_t m = s->chmask.mask >> (4 * i) & 0xf;
    if (s->fs && !(gfx_shader_outputs(s->fs, NULL) >> i & 1)) m = 0;
    if (i == 1 && s->fs && P.f_dual_src && uses_src1(s)) m = 0;   // output 1 is the second blend source (spirv_dual_source)
    return m;
}

uint32_t vk_pipeline_target_wmask(const VkPipeState *s, int i) { return target_wmask(s, i); }

// The alpha test reference as the pipeline key holds it: rounded to the nearest 1/255 inside (0, 1). Titles that fade
// with the alpha test move the reference by less than one 8-bit step per frame, and an exact float built a pipeline
// for every frame of the fade. The threshold moves by at most half a step. Values outside (0, 1) and NaN stay as they
// are. After Djihads80/Eglantine#544, as ported in zortos293/Lichii ec3a455.
static float alpha_ref_step(float ref) {
    if (!(ref > 0.0f && ref < 1.0f)) return ref;
    return (float)(int)(ref * 255.0f + 0.5f) / 255.0f;
}

static void gkey_fill(const VkPipeState *s, GKey *k) {
    memset(k, 0, sizeof *k);
    k->vs = s->vs, k->fs = s->fs, k->gs = s->gs, k->tcs = s->tcs, k->tes = s->tes;
    k->indep = (s->gs || s->tcs || s->tes) ? 0 : (uint8_t)P.indep;
    const GfxShaderGeometry *g = s->gs ? gfx_shader_geometry(s->gs) : NULL;
    uint8_t gi = (s->gs_prepared && s->prim == NVN_DRAW_PRIMITIVE_QUADS) ? GFX_GEOMETRY_TRIANGLES
                                                                        : vk_geometry_input(s->prim);
    k->geometry_input = s->gs ? ((s->tcs || s->tes) ? (g && g->input ? g->input : GFX_GEOMETRY_TRIANGLES) : gi) : 0;
    k->patch_size = s->patch_size ? (uint8_t)s->patch_size : 3;
    k->gs_passthrough = s->gs_passthrough;
    k->gs_prepared = s->gs_prepared;
    k->n_color = (uint8_t)target_count(s);
    for (int i = 0; i < k->n_color; i++) k->color[i] = target_format(s->color_fmt[i], NULL, NULL);
    int d, st;
    VkFormat df = target_format(s->depth_fmt, &d, &st);
    k->depth = d ? df : VK_FORMAT_UNDEFINED;
    k->stencil = st ? df : VK_FORMAT_UNDEFINED;
    k->samples = s->samples > 1 ? s->samples : 1;
    k->topo_class = (uint8_t)topology_class(vk_pipeline_topology(s->prim));
    k->minus_w = s->depth_minus_w != 0;
    k->dsb = s->fs && P.f_dual_src && uses_src1(s);
    k->fbl = s->fs ? s->feedback : 0;
    if (s->fs && s->color.alpha_func >= NVN_ALPHA_FUNC_NEVER && s->color.alpha_func < NVN_ALPHA_FUNC_ALWAYS)
        k->alpha = (uint8_t)s->color.alpha_func, k->alpha_ref = alpha_ref_step(s->alpha_ref);
    if (!P.dyn_clamp) k->clamp = s->depth_clamp && P.f_depth_clamp;
    if (!P.dyn_poly) k->poly_mode = (uint8_t)polygon_mode(s->poly.mode);
    if (!P.dyn_a2c) k->a2c = s->ms.a2c != 0;
    if (P.f_logic_op && s->color.logic_op != NVN_LOGIC_OP_COPY) k->logic_op = (uint8_t)(s->color.logic_op + 1);
    for (int i = 0; i < k->n_color; i++) {
        int on = (s->color.blend_en >> i & 1) && blendable(k->color[i]);
        if (!P.dyn_blend_en && on) k->blend_en |= (uint8_t)(1u << i);
        if (!P.dyn_wmask) k->wmask |= target_wmask(s, i) << (4 * i);
        if (!P.dyn_blend_eq && on) {
            const blend_st *b = &s->blend[i];
            uint8_t *o = k->blend[i];
            o[0] = (uint8_t)blend_factor(b->src_rgb), o[1] = (uint8_t)blend_factor(b->dst_rgb), o[2] = (uint8_t)blend_op(b->eq_rgb);
            o[3] = (uint8_t)blend_factor(b->src_a), o[4] = (uint8_t)blend_factor(b->dst_a), o[5] = (uint8_t)blend_op(b->eq_a);
        }
    }
    if (!P.dyn_vi) {
        VtxInput v;
        vertex_input(s, &v);
        for (uint32_t i = 0; i < v.n_attr; i++) {
            uint32_t l = v.a[i].location;
            k->attr_fmt[l] = v.a[i].format, k->attr_off[l] = v.a[i].offset, k->attr_bind[l] = (uint8_t)v.a[i].binding;
        }
        for (uint32_t i = 0; i < v.n_bind; i++)
            k->rate[v.b[i].binding] = v.b[i].inputRate == VK_VERTEX_INPUT_RATE_INSTANCE ? 2 : 1;
    }
}

// Independent layouts: the outputs the vertex shader lacks from its union with s->fs's inputs added (vs_outs), types in
// fin. The vertex module (and its pre-rasterization library) depends on the vertex shader and this mask only.
static uint32_t vs_union_missing(const VkPipeState *s, GfxShaderIo fin[32]) {
    GfxShaderIo vout[32];
    uint32_t need = vs_outs(s->vs, s->fs, fin), have = gfx_shader_outputs(s->vs, vout), missing = 0;
    if (s->fs) {   // a location another fragment shader reads as another type: this pair's type (rare)
        GfxShaderIo fi[32];
        uint32_t fneed = gfx_shader_inputs(s->fs, fi);
        for (int i = 0; i < 32; i++)
            if (fneed >> i & 1 && !fi[i].packed &&
                (!(need >> i & 1) || fin[i].type != fi[i].type || fin[i].comps < fi[i].comps)) {
                if (need >> i & 1 && fin[i].type != fi[i].type)
                    LOG_ONCE("vk_pipeline: varying %d read as type %d and %d by fragment shaders of one vertex shader", i, fin[i].type, fi[i].type);
                fin[i] = fi[i], need |= 1u << i;
            }
    }
    if (P.vs_outs_all)
        for (int i = 0; i < 32; i++)
            if (!(need >> i & 1)) fin[i] = (GfxShaderIo){GFX_TYPE_FLOAT, 4, 0, 32}, need |= 1u << i;
    for (int i = 0; i < 32; i++)
        if (need >> i & 1 && !(have >> i & 1)) missing |= 1u << i;
    return missing;
}

static VkPipeline create_graphics(const VkPipeState *s, const GKey *k, const Layout *l, uint32_t fs_off) {
    int has_tess = s->tcs || s->tes;
    if ((s->gs || has_tess) && l->set1) return VK_NULL_HANDLE;
    if (s->gs && (!k->geometry_input || k->geometry_input > GFX_GEOMETRY_TRIANGLES_ADJACENCY)) return VK_NULL_HANDLE;
    PipeMod vm = {0}, tm = {0}, em = {0}, gm = {0}, fm = {0};
    uint64_t vw, fw;
    const uint32_t *vcode = gfx_shader_spirv(s->vs, &vw);
    uint32_t *vpatched = NULL, *fpatched = NULL;
    uint32_t v_added = 0;
    if (!s->gs && !has_tess && l->set1) {   // independent layouts: outputs from the vertex shader's union
        GfxShaderIo fin[32];
        uint32_t missing = vs_union_missing(s, fin);
        if (missing) {
            uint64_t n2 = 0;
            vpatched = spirv_add_outputs(vcode, vw, missing, fin, &n2);
            if (!vpatched) LOG_ONCE("vk_pipeline: cannot add missing vertex outputs (mask %#x)", missing);
            else vcode = vpatched, vw = n2;
        }
    }
    if (s->gs && !k->gs_passthrough && !has_tess && !vpatched) {
        GfxShaderIo gin[32], vout[32];
        uint32_t need = gfx_shader_inputs(s->gs, gin), have = gfx_shader_outputs(s->vs, vout), missing = 0;
        for (int i = 0; i < 32; i++)
            if ((need >> i & 1) && !gin[i].packed && !(have >> i & 1)) missing |= 1u << i;
        if (missing) {
            uint64_t n2 = 0;
            vpatched = spirv_add_outputs(vcode, vw, missing, gin, &n2);
            if (!vpatched) LOG_ONCE("vk_pipeline: cannot add missing vertex outputs for GS (mask %#x)", missing);
            else vcode = vpatched, vw = n2, v_added = missing;
        }
    }
    if (s->fs) {
        if (!has_tess && (!s->gs || k->gs_passthrough)) {
            GfxShaderIo fin[32], vout[32];
            uint32_t need = gfx_shader_inputs(s->fs, fin), have = gfx_shader_outputs(s->vs, vout), missing = 0;
            uint32_t gout = s->gs ? gfx_shader_outputs(s->gs, NULL) : 0;
            for (int i = 0; i < 32; i++) {
                if (!(need >> i & 1) || fin[i].packed || (gout >> i & 1)) continue;
                if (!(have >> i & 1)) missing |= 1u << i;
                else if (!s->gs && vout[i].type != fin[i].type)
                    LOG_ONCE("vk_pipeline: varying %d is type %d in the vertex stage, %d in the fragment stage", i, vout[i].type, fin[i].type);
            }
            if (missing && !l->set1) {
                uint64_t n2 = 0;
                vpatched = spirv_add_outputs(vcode, vw, missing, fin, &n2);
                if (!vpatched) LOG_ONCE("vk_pipeline: cannot add missing vertex outputs (mask %#x)", missing);
                else vcode = vpatched, vw = n2, v_added = missing;
            }
        }
        const uint32_t *fcode = gfx_shader_spirv(s->fs, &fw);
        if (k->alpha && fcode) {   // before spirv_dual_source, which adds a second output at Location 0
            uint64_t n2 = 0;
            uint32_t *a = spirv_alpha_test(fcode, fw, k->alpha, k->alpha_ref, &n2);
            if (a) fcode = fpatched = a, fw = n2;
            else LOG_ONCE("vk_pipeline: alpha test but the fragment shader has no float vec4 output at location 0");
        }
        if (k->dsb) {
            uint64_t n2 = 0;
            uint32_t *d = spirv_dual_source(fcode, fw, &n2);
            if (d) free(fpatched), fcode = fpatched = d, fw = n2;
            else LOG_ONCE("vk_pipeline: SRC1 blend factors but the fragment shader writes no colour output 1");
        }
        if (l->set1 || fs_off) {
            uint32_t *r = !fcode ? NULL : l->set1 ? spirv_set(fcode, fw, 1) : spirv_rebind(fcode, fw, fs_off);
            free(fpatched);
            fcode = fpatched = r;
        }
        // A bound colour target outside the shader's output map gets write mask 0 (target_wmask)
        if (fcode) fm = make_stage_mod(s->fs, fcode, fw);
    }
    uint32_t off = binding_span(s->vs) - 1;
    if (s->tcs) {
        uint64_t tw = 0;
        const uint32_t *tcode = gfx_shader_spirv(s->tcs, &tw);
        uint32_t *patched = off && tcode ? spirv_rebind(tcode, tw, off) : NULL;
        if (tcode && (!off || patched)) tm = make_stage_mod(s->tcs, patched ? patched : tcode, tw);
        free(patched);
        off += binding_span(s->tcs) - 1;
    }
    if (s->tes) {
        uint64_t ew = 0;
        const uint32_t *ecode = gfx_shader_spirv(s->tes, &ew);
        uint32_t *patched = off && ecode ? spirv_rebind(ecode, ew, off) : NULL;
        if (ecode && (!off || patched)) em = make_stage_mod(s->tes, patched ? patched : ecode, ew);
        free(patched);
        off += binding_span(s->tes) - 1;
    }
    if (s->gs) {
        uint64_t gw = 0;
        const uint32_t *gcode = gfx_shader_spirv(s->gs, &gw);
        uint32_t *gfwd = NULL, *patched = NULL;
        if (gcode && k->gs_passthrough && s->fs) {
            GfxShaderIo pout[32], fin[32];
            const GfxShader *prod = s->tes ? s->tes : s->vs;
            uint32_t have = gfx_shader_outputs(prod, pout), need = gfx_shader_inputs(s->fs, fin);
            if (!has_tess && v_added) {
                for (int i = 0; i < 32; i++)
                    if (v_added >> i & 1) pout[i] = fin[i], have |= 1u << i;
            }
            uint64_t gw2 = 0;
            gfwd = spirv_gs_passthrough_forward(gcode, gw, have & need, pout, &gw2);
            if (gfwd) gcode = gfwd, gw = gw2;
        }
        patched = off && gcode ? spirv_rebind(gcode, gw, off) : NULL;
        if (gcode && (!off || patched)) gm = make_stage_mod(s->gs, patched ? patched : gcode, gw);
        free(gfwd), free(patched);
    }
    // Only a VS linked to GS uses the GS-chain dead-distance declaration policy.
    // Plain VS/FS modules retain their original fixup path and uploaded bytes.
    vm = make_stage_mod_linked(s->vs, vcode, vw, s->gs != NULL);
    free(vpatched), free(fpatched);
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!vm.ok || (s->tcs && !tm.ok) || (s->tes && !em.ok) || (s->gs && !gm.ok) || (s->fs && !fm.ok)) goto out;

    VkPipelineShaderStageCreateInfo stages[5];
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rq[5];
    const GfxShader *shaders[5] = {s->vs, s->tcs, s->tes, s->gs, s->fs};
    PipeMod *modules[5] = {&vm, &tm, &em, &gm, &fm};
    uint32_t stage_count = 0;
    for (int i = 0; i < 5; i++) if (shaders[i]) {
        VkPipelineShaderStageCreateInfo *st = &stages[stage_count];
        *st = (VkPipelineShaderStageCreateInfo){.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = stage_bit(gfx_shader_stage(shaders[i])), .pName = "main"};
        uint64_t sw = 0;
        const uint32_t *scode = gfx_shader_spirv(shaders[i], &sw);
        pin_subgroup32(st, &rq[stage_count], scode, sw);
        pipe_mod_attach(modules[i], st);
        stage_count++;
    }
    VkVertexInputAttributeDescription va[32];
    VkVertexInputBindingDescription vb[17];
    uint32_t na = 0, nb = 0;
    if (!P.dyn_vi) {
        VtxInput v;
        vertex_input(s, &v);
        for (uint32_t i = 0; i < v.n_attr; i++) va[na++] = (VkVertexInputAttributeDescription){v.a[i].location, v.a[i].binding, v.a[i].format, v.a[i].offset};
        for (uint32_t i = 0; i < v.n_bind; i++) vb[nb++] = (VkVertexInputBindingDescription){v.b[i].binding, v.b[i].stride, v.b[i].inputRate};
    }
    VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                                               .vertexBindingDescriptionCount = nb, .pVertexBindingDescriptions = vb,
                                               .vertexAttributeDescriptionCount = na, .pVertexAttributeDescriptions = va};
    static const VkPrimitiveTopology class_base[4] = {VK_PRIMITIVE_TOPOLOGY_POINT_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
                                                      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_PRIMITIVE_TOPOLOGY_PATCH_LIST};
    VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                                                 .topology = has_tess ? VK_PRIMITIVE_TOPOLOGY_PATCH_LIST : class_base[k->topo_class]};
    if (s->gs && !has_tess) {
        static const VkPrimitiveTopology gs_base[] = {VK_PRIMITIVE_TOPOLOGY_POINT_LIST, VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
            VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY};
        ia.topology = gs_base[k->geometry_input];
    }
    VkPipelineTessellationStateCreateInfo tess = {.sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
                                                  .patchControlPoints = k->patch_size ? k->patch_size : 3};
    VkPipelineViewportDepthClipControlCreateInfoEXT clip = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT,
                                                            .negativeOneToOne = k->minus_w};
    VkPipelineViewportStateCreateInfo vp = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .pNext = &clip};
    // NVN's default is the last vertex (SetProvokingVertexMode, nvn_ext.c); Vulkan's is the first.
    VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pvs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT,
        .provokingVertexMode = VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT};
    VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                                                 .pNext = P.pv_last ? &pvs : NULL,
                                                 .depthClampEnable = k->clamp, .polygonMode = (VkPolygonMode)k->poly_mode,
                                                 .lineWidth = 1.0f};
    VkPipelineMultisampleStateCreateInfo ms = {.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                                               .rasterizationSamples = (VkSampleCountFlagBits)k->samples,
                                               .alphaToCoverageEnable = k->a2c};
    VkPipelineDepthStencilStateCreateInfo ds = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                                                .maxDepthBounds = 1.0f};
    VkPipelineColorBlendAttachmentState cba[8];
    memset(cba, 0, sizeof cba);
    for (int i = 0; i < k->n_color; i++) {
        const uint8_t *b = k->blend[i];
        cba[i].blendEnable = k->blend_en >> i & 1;
        cba[i].srcColorBlendFactor = (VkBlendFactor)b[0], cba[i].dstColorBlendFactor = (VkBlendFactor)b[1];
        cba[i].colorBlendOp = (VkBlendOp)b[2], cba[i].srcAlphaBlendFactor = (VkBlendFactor)b[3];
        cba[i].dstAlphaBlendFactor = (VkBlendFactor)b[4], cba[i].alphaBlendOp = (VkBlendOp)b[5];
        cba[i].colorWriteMask = k->wmask >> (4 * i) & 0xf;
    }
    VkPipelineColorBlendStateCreateInfo cb = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                                              .logicOpEnable = k->logic_op != 0,
                                              .logicOp = k->logic_op ? (VkLogicOp)(k->logic_op - 1) : VK_LOGIC_OP_COPY,
                                              .attachmentCount = k->n_color, .pAttachments = cba};
    VkPipelineDynamicStateCreateInfo dy = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                           .dynamicStateCount = P.n_dyn, .pDynamicStates = P.dyn};
    VkPipelineRenderingCreateInfo ri = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = k->n_color,
                                        .pColorAttachmentFormats = (const VkFormat *)k->color,
                                        .depthAttachmentFormat = (VkFormat)k->depth, .stencilAttachmentFormat = (VkFormat)k->stencil};
    VkGraphicsPipelineCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &ri,
                                       .stageCount = stage_count, .pStages = stages, .pVertexInputState = &vi,
                                       .pInputAssemblyState = &ia, .pTessellationState = has_tess ? &tess : NULL,
                                       .pViewportState = &vp, .pRasterizationState = &rs,
                                       .pMultisampleState = &ms, .pDepthStencilState = &ds, .pColorBlendState = &cb,
                                       .pDynamicState = &dy, .layout = l->layout};
    if (k->fbl & 1) pi.flags |= VK_PIPELINE_CREATE_COLOR_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
    if (k->fbl & 2) pi.flags |= VK_PIPELINE_CREATE_DEPTH_STENCIL_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
    pi.flags |= vk_pipeline_capture_flags();
    uint64_t p0 = perf_begin();
    plat_mutex_lock_shared(&cache_rw);
    VkResult r = vkCreateGraphicsPipelines(P.device, P.cache, 1, &pi, NULL, &pipe);
    plat_mutex_unlock_shared(&cache_rw);
    perf_end(PERF_PIPE, p0);   // counts on the render thread only, so background builds stay out of it
    if (r != VK_SUCCESS) {
        rt_log("vk_pipeline: vkCreateGraphicsPipelines failed (%d)", (int)r);
        pipe = VK_NULL_HANDLE;
    } else {
        perf_count(PERF_CNT_PIPE_BUILT);
    }
out:
    pipe_mod_free(&vm);
    pipe_mod_free(&tm);
    pipe_mod_free(&em);
    pipe_mod_free(&gm);
    pipe_mod_free(&fm);
    return pipe;
}

// ---- graphics pipeline library (vk_caps.gpl)
// A pipeline is linked from four libraries, each cached by the part of the pipeline key it depends on: vertex input
// (topology class, vertex attributes without dynamic vertex input), pre-rasterization (vertex shader, the outputs its
// union adds, static rasterization state), fragment shader (fragment shader, dual-source rewrite, samples) and fragment
// output (targets, blend, samples). With independent layouts each stage's set depends on its shader alone, so the
// pre-rasterization library uses {set 0, null} and the fragment shader library {null, set 1}. The fast link runs on the
// thread of the draw that needs it (no link-time optimisation); the optimised pipeline is the job pipe_miss queued
// (a monolithic build with the same modules), which replaces the fast one in the Pipe when done. Libraries and fast
// pipelines live until vk_pipeline_shutdown.
// Background build signalling, both with P.lock: work_cv wakes the pipeline workers, done_cv wakes threads waiting for a
// pipeline or a stage library to be published.
static PlatCond work_cv = PLAT_COND_INIT, done_cv = PLAT_COND_INIT;
#define LIB_BUCKETS 1024
enum { LIB_VI, LIB_PR, LIB_FS, LIB_FO };
typedef struct Lib { struct Lib *next; uint64_t hash; VkPipeline pipe; uint32_t size; uint8_t pre, used, building, pad;
                     struct LibJob *job; uint8_t key[]; } Lib;
// pre: built by the boot prebuild ("stage library prebuild" below); used: a draw's link found it; building: a thread
// builds it or job holds it queued (pipe not set yet); entries live until libs_destroy
static Lib *libs[LIB_BUCKETS];

typedef struct { uint32_t kind, topo_class, attr_fmt[32], attr_off[32]; uint8_t attr_bind[32], rate[17], pad[3]; } ViKey;
typedef struct { uint32_t kind, missing; const GfxShader *vs; uint8_t clamp, poly_mode, minus_w, pad; GfxShaderIo fin[32]; } PrKey;
typedef struct { uint32_t kind; uint8_t dsb, samples, a2c, alpha; const GfxShader *fs; float alpha_ref; uint32_t pad; } FsKey;
typedef struct { uint32_t kind; uint8_t n_color, samples, a2c, logic_op, blend_en, pad[3]; uint32_t color[8], depth, stencil, wmask;
                 uint8_t blend[8][6]; } FoKey;

static uint64_t qpc(void) { return plat_now_ns(); }
static double ms_since(uint64_t t0) { return (double)(qpc() - t0) / 1e6; }

static VkPipelineLayout half_layout(Layout *l, int h) {
    if (l->half[h]) return l->half[h];
    VkDescriptorSetLayout sets[2] = {h ? VK_NULL_HANDLE : l->set, h ? l->set1 : VK_NULL_HANDLE};
    VkPipelineLayoutCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                     .flags = VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT, .setLayoutCount = 2,
                                     .pSetLayouts = sets};
    if (vkCreatePipelineLayout(P.device, &pi, NULL, &l->half[h]) != VK_SUCCESS) l->half[h] = VK_NULL_HANDLE;
    return l->half[h];
}

// Builds one library from the pipeline's state; key is the library's key (PrKey: fin holds the added outputs).
static VkPipeline lib_create(int kind, const VkPipeState *s, const GKey *k, VkPipelineLayout lay, const void *key) {
    static const VkGraphicsPipelineLibraryFlagsEXT part[4] = {
        VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT,
        VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT};
    VkGraphicsPipelineLibraryCreateInfoEXT gl = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT, .flags = part[kind]};
    VkPipelineRenderingCreateInfo ri = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .pNext = &gl};
    VkPipelineDynamicStateCreateInfo dy = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                           .dynamicStateCount = P.n_dyn, .pDynamicStates = P.dyn};
    VkGraphicsPipelineCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &ri,
                                       .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR | vk_pipeline_capture_flags(),
                                       .pDynamicState = &dy};
    PipeMod m = {0};
    VkPipelineShaderStageCreateInfo st = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pName = "main"};
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rq;
    VkVertexInputAttributeDescription va[32];
    VkVertexInputBindingDescription vb[17];
    VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    static const VkPrimitiveTopology class_base[4] = {VK_PRIMITIVE_TOPOLOGY_POINT_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
                                                      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_PRIMITIVE_TOPOLOGY_PATCH_LIST};
    VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                                                 .topology = class_base[k->topo_class]};
    VkPipelineViewportDepthClipControlCreateInfoEXT clip = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT,
                                                            .negativeOneToOne = k->minus_w};
    VkPipelineViewportStateCreateInfo vp = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .pNext = &clip};
    VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pvs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT,
        .provokingVertexMode = VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT};
    VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                                                 .pNext = P.pv_last ? &pvs : NULL, .depthClampEnable = k->clamp,
                                                 .polygonMode = (VkPolygonMode)k->poly_mode, .lineWidth = 1.0f};
    VkPipelineMultisampleStateCreateInfo ms = {.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                                               .rasterizationSamples = (VkSampleCountFlagBits)k->samples,
                                               .alphaToCoverageEnable = k->a2c};
    VkPipelineDepthStencilStateCreateInfo ds = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                                                .maxDepthBounds = 1.0f};
    VkPipelineColorBlendAttachmentState cba[8];
    VkPipelineColorBlendStateCreateInfo cb = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    uint32_t *patched = NULL;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (kind == LIB_VI) {
        if (!P.dyn_vi) {
            VtxInput v;
            vertex_input(s, &v);
            for (uint32_t i = 0; i < v.n_attr; i++)
                va[i] = (VkVertexInputAttributeDescription){v.a[i].location, v.a[i].binding, v.a[i].format, v.a[i].offset};
            for (uint32_t i = 0; i < v.n_bind; i++)
                vb[i] = (VkVertexInputBindingDescription){v.b[i].binding, v.b[i].stride, v.b[i].inputRate};
            vi.vertexAttributeDescriptionCount = v.n_attr, vi.pVertexAttributeDescriptions = va;
            vi.vertexBindingDescriptionCount = v.n_bind, vi.pVertexBindingDescriptions = vb;
        }
        pi.pVertexInputState = &vi, pi.pInputAssemblyState = &ia;
    } else if (kind == LIB_PR) {
        const PrKey *pk = key;
        uint64_t vw, sw, n2 = 0;
        const uint32_t *vcode = gfx_shader_spirv(s->vs, &vw), *scode = vcode;
        sw = vw;
        if (pk->missing && (patched = spirv_add_outputs(vcode, vw, pk->missing, pk->fin, &n2))) vcode = patched, vw = n2;
        else if (pk->missing) LOG_ONCE("vk_pipeline: cannot add missing vertex outputs (mask %#x)", pk->missing);
        if (!(m = make_stage_mod(s->vs, vcode, vw)).ok) goto out;
        st.stage = VK_SHADER_STAGE_VERTEX_BIT;
        pin_subgroup32(&st, &rq, scode, sw);
        pipe_mod_attach(&m, &st);
        pi.stageCount = 1, pi.pStages = &st, pi.pViewportState = &vp, pi.pRasterizationState = &rs;
        pi.layout = lay;
    } else if (kind == LIB_FS) {
        if (s->fs) {
            uint64_t fw, sw, n2 = 0;
            const uint32_t *fcode = gfx_shader_spirv(s->fs, &fw), *scode = fcode;
            sw = fw;
            uint32_t *d = NULL, *at = NULL;
            if (k->alpha && fcode) {   // before spirv_dual_source, which adds a second output at Location 0
                if ((at = spirv_alpha_test(fcode, fw, k->alpha, k->alpha_ref, &n2))) fcode = at, fw = n2;
                else LOG_ONCE("vk_pipeline: alpha test but the fragment shader has no float vec4 output at location 0");
            }
            if (k->dsb && fcode) {
                if ((d = spirv_dual_source(fcode, fw, &n2))) fcode = d, fw = n2;
                else LOG_ONCE("vk_pipeline: SRC1 blend factors but the fragment shader writes no colour output 1");
            }
            patched = fcode ? spirv_set(fcode, fw, 1) : NULL;
            free(d), free(at);
            if (!patched || !(m = make_stage_mod(s->fs, patched, fw)).ok) goto out;
            st.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            pin_subgroup32(&st, &rq, scode, sw);
            pipe_mod_attach(&m, &st);
            pi.stageCount = 1, pi.pStages = &st;
        }
        pi.pMultisampleState = &ms, pi.pDepthStencilState = &ds;
        pi.layout = lay;
    } else {
        memset(cba, 0, sizeof cba);
        for (int i = 0; i < k->n_color; i++) {
            const uint8_t *b = k->blend[i];
            cba[i].blendEnable = k->blend_en >> i & 1;
            cba[i].srcColorBlendFactor = (VkBlendFactor)b[0], cba[i].dstColorBlendFactor = (VkBlendFactor)b[1];
            cba[i].colorBlendOp = (VkBlendOp)b[2], cba[i].srcAlphaBlendFactor = (VkBlendFactor)b[3];
            cba[i].dstAlphaBlendFactor = (VkBlendFactor)b[4], cba[i].alphaBlendOp = (VkBlendOp)b[5];
            cba[i].colorWriteMask = k->wmask >> (4 * i) & 0xf;
        }
        cb.logicOpEnable = k->logic_op != 0, cb.logicOp = k->logic_op ? (VkLogicOp)(k->logic_op - 1) : VK_LOGIC_OP_COPY;
        cb.attachmentCount = k->n_color, cb.pAttachments = cba;
        ri.colorAttachmentCount = k->n_color, ri.pColorAttachmentFormats = (const VkFormat *)k->color;
        ri.depthAttachmentFormat = (VkFormat)k->depth, ri.stencilAttachmentFormat = (VkFormat)k->stencil;
        pi.pColorBlendState = &cb, pi.pMultisampleState = &ms;
    }
    plat_mutex_lock_shared(&cache_rw);
    VkResult lr = vkCreateGraphicsPipelines(P.device, P.cache, 1, &pi, NULL, &pipe);
    plat_mutex_unlock_shared(&cache_rw);
    if (lr != VK_SUCCESS) pipe = VK_NULL_HANDLE;
out:
    pipe_mod_free(&m);
    free(patched);
    return pipe;
}

// The cached library for key. Caller holds P.lock. build 0: lookup only (VK_NULL_HANDLE and *miss when absent);
// build 1: a missing one is built with P.lock released (a failed build is cached too).
// The library entry for key, NULL when absent. Caller holds P.lock.
static Lib *lib_find(uint64_t h, const void *key, uint32_t size) {
    for (Lib *b = libs[h % LIB_BUCKETS]; b; b = b->next)
        if (b->hash == h && b->size == size && !memcmp(b->key, key, size)) return b;
    return NULL;
}

// Enters a library built with P.lock released; another thread's entry made meanwhile wins and pipe is destroyed.
// Returns the entered handle. Caller holds P.lock.
static VkPipeline lib_put(uint64_t h, const void *key, uint32_t size, VkPipeline pipe) {
    Lib *b = lib_find(h, key, size);
    if (b && b->building) {   // another thread's build publishes the entry
        if (pipe) vkDestroyPipeline(P.device, pipe, NULL);
        return VK_NULL_HANDLE;
    }
    if (b) {
        if (pipe) vkDestroyPipeline(P.device, pipe, NULL);
        return b->pipe;
    }
    if (!(b = calloc(1, sizeof *b + size))) return pipe;
    b->hash = h, b->size = size, b->pipe = pipe;
    memcpy(b->key, key, size);
    b->next = libs[h % LIB_BUCKETS];
    libs[h % LIB_BUCKETS] = b;
    return pipe;
}

// Shader libraries a waiting draw needs (lib_wait): queued here ahead of every pipeline job, so an idle worker builds
// each at once and the vertex and fragment libraries of one draw build in parallel. A job no worker took is built by
// the first thread that needs its library (lib_get, lib_wait). Under P.lock.
typedef struct LibJob { struct LibJob *next; Lib *b; int kind; Layout *l; VkPipeState s; GKey k; } LibJob;
static struct {
    LibJob *head, *tail;
    int idle;                          // workers asleep on work_cv
    int running;                       // jobs workers are building
    int on;                            // TOTK_PIPE_WAIT: 1 workers (default), 0 the drawing thread builds them (draw);
                                       // set by vk_pipeline_async_enable, before the replay runs
    uint64_t waits, queued, by_worker, stolen, timeouts;
} U;

// A building entry for key, NULL when out of memory. Caller holds P.lock and found none.
static Lib *lib_new(uint64_t h, const void *key, uint32_t size) {
    Lib *b = calloc(1, sizeof *b + size);
    if (!b) return NULL;
    b->hash = h, b->size = size, b->building = 1;
    memcpy(b->key, key, size);
    b->next = libs[h % LIB_BUCKETS];
    libs[h % LIB_BUCKETS] = b;
    return b;
}

// Builds b (building, not queued) with P.lock released and publishes it; a failed build is entered as VK_NULL_HANDLE.
static VkPipeline lib_build(Lib *b, int kind, const VkPipeState *s, const GKey *k, Layout *l) {
    VkPipelineLayout lay = kind == LIB_PR ? half_layout(l, 0) : kind == LIB_FS ? half_layout(l, 1) : VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (lay || kind == LIB_VI || kind == LIB_FO) {
        plat_mutex_unlock(&P.lock);
        uint64_t t0 = qpc();
        pipe = lib_create(kind, s, k, lay, b->key);
        double ms = ms_since(t0);
        plat_mutex_lock(&P.lock);
        P.g.lib_n[kind]++, P.g.lib_ms[kind] += ms;
        if (ms > P.g.lib_max[kind]) P.g.lib_max[kind] = ms;
    }
    if (!pipe && ++P.g.lib_fail <= 8) rt_log("vk_pipeline: gpl: stage library %d not built", kind);
    b->pipe = pipe, b->building = 0;
    plat_cond_broadcast(&done_cv);
    return pipe;
}

// Takes b's queued job out of the queue and builds it on this thread. Caller holds P.lock.
static void lib_steal(Lib *b) {
    LibJob *j = b->job, **pp = &U.head, *prev = NULL;
    while (*pp && *pp != j) prev = *pp, pp = &(*pp)->next;
    if (*pp) *pp = j->next;
    if (U.tail == j) U.tail = prev;
    b->job = NULL;
    lib_build(b, j->kind, &j->s, &j->k, j->l);
    free(j);
}

static VkPipeline lib_get(int kind, const VkPipeState *s, const GKey *k, Layout *l, const void *key, uint32_t size,
                          int build, int *miss) {
    uint64_t h = key_hash(key, size);
    Lib *have = lib_find(h, key, size);
    while (have && have->building) {   // being built (wait) or queued (build it here)
        if (!build) {
            *miss = 1;
            return VK_NULL_HANDLE;
        }
        if (have->job) U.stolen++, lib_steal(have);
        else plat_cond_wait(&done_cv, &P.lock);
    }
    if (have) {
        if (have->pre && !have->used) have->used = 1, P.g.pre_used[kind]++;
        return have->pipe;
    }
    VkPipelineLayout lay = kind == LIB_PR ? half_layout(l, 0) : kind == LIB_FS ? half_layout(l, 1) : VK_NULL_HANDLE;
    if (!build || ((kind == LIB_PR || kind == LIB_FS) && !lay)) {
        *miss = 1;
        return VK_NULL_HANDLE;
    }
    Lib *b = lib_new(h, key, size);   // entered first, so other threads wait for this build instead of repeating it
    if (b) return lib_build(b, kind, s, k, l);
    plat_mutex_unlock(&P.lock);
    uint64_t t0 = qpc();
    VkPipeline pipe = lib_create(kind, s, k, lay, key);
    double ms = ms_since(t0);
    plat_mutex_lock(&P.lock);
    if ((have = lib_find(h, key, size)) && !have->building) {   // another thread built it meanwhile
        if (pipe) vkDestroyPipeline(P.device, pipe, NULL);
        return have->pipe;
    }
    P.g.lib_n[kind]++, P.g.lib_ms[kind] += ms;
    if (ms > P.g.lib_max[kind]) P.g.lib_max[kind] = ms;
    if (!pipe && ++P.g.lib_fail <= 8) rt_log("vk_pipeline: gpl: stage library %d not built", kind);
    return lib_put(h, key, size, pipe);
}

static void libs_destroy(void) {
    for (int i = 0; i < LIB_BUCKETS; i++) {
        for (Lib *b = libs[i], *n; b; b = n) {
            n = b->next;
            if (b->pipe) vkDestroyPipeline(P.device, b->pipe, NULL);
            free(b);
        }
        libs[i] = NULL;
    }
}

// The four library keys of pipeline s (key k).
static void lib_keys(const VkPipeState *s, const GKey *k, ViKey *v, PrKey *pk, FsKey *fk, FoKey *ok) {
    memset(v, 0, sizeof *v);
    v->kind = LIB_VI, v->topo_class = k->topo_class;
    memcpy(v->attr_fmt, k->attr_fmt, sizeof v->attr_fmt), memcpy(v->attr_off, k->attr_off, sizeof v->attr_off);
    memcpy(v->attr_bind, k->attr_bind, sizeof v->attr_bind), memcpy(v->rate, k->rate, sizeof v->rate);
    memset(pk, 0, sizeof *pk);
    GfxShaderIo fin[32];
    pk->kind = LIB_PR, pk->vs = s->vs, pk->clamp = k->clamp, pk->poly_mode = k->poly_mode, pk->minus_w = k->minus_w;
    pk->missing = vs_union_missing(s, fin);
    for (int i = 0; i < 32; i++)
        if (pk->missing >> i & 1) pk->fin[i] = fin[i];
    memset(fk, 0, sizeof *fk);
    fk->kind = LIB_FS, fk->fs = s->fs, fk->dsb = k->dsb, fk->samples = k->samples, fk->a2c = k->a2c;
    fk->alpha = k->alpha, fk->alpha_ref = k->alpha_ref;
    memset(ok, 0, sizeof *ok);
    ok->kind = LIB_FO, ok->n_color = k->n_color, ok->samples = k->samples, ok->a2c = k->a2c, ok->logic_op = k->logic_op;
    ok->blend_en = k->blend_en, ok->depth = k->depth, ok->stencil = k->stencil, ok->wmask = k->wmask;
    memcpy(ok->color, k->color, sizeof ok->color), memcpy(ok->blend, k->blend, sizeof ok->blend);
}

// A fast-linked pipeline for s from its stage libraries. Caller holds P.lock.
// build 0 (drawing thread): links only when the shader libraries exist (vertex input and fragment output libraries,
// which hold no shader, are built here); *final 0 = not yet, a worker builds them. build 1 (worker): builds the
// missing libraries and links with P.lock released. VK_NULL_HANDLE with *final 1 when GPL cannot express the pipeline
// (shared layout, feedback loop) or a build failed.
static VkPipeline gpl_link(const VkPipeState *s, const GKey *k, const Layout *lc, int build, int *final) {
    Layout *l = (Layout *)lc;
    *final = 1;
    if (s->gs || s->tcs || s->tes || !l->set1 || k->fbl) return VK_NULL_HANDLE;
    uint64_t t0 = qpc();
    ViKey vk_;
    PrKey pk;
    FsKey fk;
    FoKey ok;
    lib_keys(s, k, &vk_, &pk, &fk, &ok);
    int miss = 0;
    VkPipeline lib[4];
    lib[1] = lib_get(LIB_PR, s, k, l, &pk, sizeof pk, build, &miss);   // shader libraries first: no work when absent
    lib[2] = miss ? VK_NULL_HANDLE : lib_get(LIB_FS, s, k, l, &fk, sizeof fk, build, &miss);
    if (miss) {
        if (!build) *final = 0, P.g.defer++;
        return VK_NULL_HANDLE;
    }
    lib[0] = lib_get(LIB_VI, s, k, l, &vk_, sizeof vk_, 1, &miss);
    lib[3] = lib_get(LIB_FO, s, k, l, &ok, sizeof ok, 1, &miss);
    VkPipeline pipe = VK_NULL_HANDLE;
    if (lib[0] && lib[1] && lib[2] && lib[3]) {
        VkPipelineLibraryCreateInfoKHR li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR, .libraryCount = 4,
                                             .pLibraries = lib};
        VkGraphicsPipelineCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &li,
                                           .flags = vk_pipeline_capture_flags(), .layout = l->layout};
        if (build) plat_mutex_unlock(&P.lock);
        uint64_t t1 = qpc();
        if (vkCreateGraphicsPipelines(P.device, VK_NULL_HANDLE, 1, &pi, NULL, &pipe) != VK_SUCCESS) pipe = VK_NULL_HANDLE;
        double ms = ms_since(t1);   // the link alone: library builds are counted apart
        if (build) plat_mutex_lock(&P.lock);
        P.g.link_ms += ms;
        if (ms > P.g.link_max) P.g.link_max = ms;
    }
    if (pipe) P.g.links++;
    else if (!P.g.link_fail++) rt_log("vk_pipeline: gpl: fast link failed; such draws wait or skip as without GPL");
    double total = ms_since(t0);
    if (!build && total > 5.0 && P.g.slow++ < 16)
        rt_log("vk_pipeline: gpl: fast link on the drawing thread took %.1f ms", total);
    return pipe;
}

// ---- background graphics pipeline builds (vk_pipeline_async_enable)
// A miss in vk_pipeline_graphics_async enters the Pipe as building and queues a job; the replay skips draws with it
// until a worker publishes the handle. The job holds copies of the state and the key. What they point to outlives it:
// shaders (gfx_shader_get results) live for the process (gfx_shader_drop_memory is the shader probe's, which builds no
// pipelines), layouts until vk_pipeline_shutdown, which drains the queue first. Workers call vkCreateGraphicsPipelines
// without P.lock: P.cache is created without VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT, so the driver
// synchronises it, vkGetPipelineCacheData in vk_pipeline_save included. Compute pipelines stay synchronous: a skipped
// dispatch can change what the game computes.
//
// Two queues: draws' misses (A.head) and the boot prebuild (A.low, see "pipeline keys" below). Workers take the low
// queue only when the other is empty and run its jobs at PLAT_PRIO_BELOW_NORMAL, so guest threads win. A draw
// that finds a prebuild job still queued moves it to the draw queue; one that finds it running raises its worker.
typedef struct Job {
    struct Job *next, *prev;           // prev: low queue only
    Pipe *p;
    const Layout *l;
    uint32_t fs_off;
    uint8_t low;                       // in the low queue, or running at below-normal priority
    uint8_t prebuild, demanded;        // from the key file; a draw asked for it before it was ready
    int worker;                        // running on A.thread[worker]; -1 queued
    VkPipeState s;
    GKey k;
} Job;

#define MAX_WORKERS 8

static struct {
    int on;                            // set once by vk_pipeline_async_enable, before the replay runs
    int threads;
    PlatThread *thread[MAX_WORKERS];
    uint8_t prio_low[MAX_WORKERS];     // worker runs below normal (under P.lock)
    Job *head, *tail;                  // draws' misses
    Job *low, *low_tail;               // prebuild
    uint32_t inflight;                 // queued or running, both queues
    int low_running;                   // pool workers running a job taken from the low queue
    PlatCond idle;           // with P.lock: no job queued or running
} A = {.idle = PLAT_COND_INIT};

// ---- pipeline keys (pipeline-keys.bin next to the pipeline cache)
// Every graphics pipeline built in a game run appends a KeyRec: the VkPipeState it was built from with the shader
// pointers zeroed and the shaders named by their gfx_shader input ids instead, which do not depend on the translator,
// so the record rebuilds the pipeline without guest memory. At the next boot vk_pipeline_prewarm (rt_boot, before the
// guest runs; TOTK_PIPE_PREBUILD=0 skips it) loads each record's shaders, translating the ones not cached under the
// current translator from their stored inputs (gfx_shader_prewarm; a record whose shader has neither is dropped),
// enters each Pipe as building under the key a draw would compute, queues it to the low queue and builds the queue on
// every core. Records are deduplicated by a hash of their bytes; they are collected under P.lock by the worker that
// built the pipeline and appended by the present thread (vk_pipeline_autosave) or at exit (vk_pipeline_save). A file
// with another magic, version or record size is ignored and rewritten. Bump KEYS_VERSION when VkPipeState or the
// record changes meaning without changing size.
#define KEYS_VERSION 3                 // 3: shaders named by input id (gfx_shader.c)
typedef struct { char magic[8]; uint32_t version, rec_size; } KeysHeader;
typedef struct {
    uint8_t vs[32], fs[32];            // gfx_shader_input_id of each stage; fs all zero with has_fs 0
    uint32_t has_fs, pad;
    // Frozen two-stage prefix. Adding the experimental GS pointer must not
    // change existing version-3 records or reinterpret their bytes at boot.
    _Alignas(VkPipeState) uint8_t state[offsetof(VkPipeState, gs)];
} KeyRec;
static struct {
    char path[PLAT_PATH_MAX * 2];
    int header_ok;                     // the file exists with our header: append
    uint64_t *seen;                    // open addressing set of record hashes (0 empty)
    uint32_t seen_cap, seen_n;
    KeyRec *pend;                      // records not written yet
    uint32_t pend_n, pend_cap;
    uint8_t *file;                     // the file as read at boot, until the prewarm is done with it
    size_t file_n;                     // records in it
    PlatMutex io;                        // one writer
    // prebuild progress (under P.lock)
    int loading;                       // the prewarm still queues records
    int warm;                          // vk_pipeline_prewarm owns the file (prebuild_start leaves it)
    uint32_t left;                     // prebuild jobs queued or running
    uint32_t built, failed, promoted;
    double t0;                         // now_ms() when the prebuild started
} K = {.io = PLAT_MUTEX_INIT};

static uint64_t rec_hash(const KeyRec *r) {
    uint64_t h = fnv(FNV0, r, sizeof *r);
    return h ? h : 1;
}

// 1 if h was new. Caller holds P.lock.
static int seen_add(uint64_t h) {
    if ((K.seen_n + 1) * 2 > K.seen_cap) {
        uint32_t cap = K.seen_cap ? K.seen_cap * 2 : 4096;
        uint64_t *t = calloc(cap, sizeof *t);
        if (!t) return 1;
        for (uint32_t i = 0; i < K.seen_cap; i++) {
            if (!K.seen[i]) continue;
            uint32_t j = (uint32_t)K.seen[i] & (cap - 1);
            while (t[j]) j = (j + 1) & (cap - 1);
            t[j] = K.seen[i];
        }
        free(K.seen);
        K.seen = t, K.seen_cap = cap;
    }
    uint32_t j = (uint32_t)h & (K.seen_cap - 1);
    while (K.seen[j]) {
        if (K.seen[j] == h) return 0;
        j = (j + 1) & (K.seen_cap - 1);
    }
    K.seen[j] = h;
    K.seen_n++;
    return 1;
}

static void rec_fill(KeyRec *r, const VkPipeState *s) {
    memset(r, 0, sizeof *r);
    memcpy(r->vs, gfx_shader_input_id(s->vs), 32);
    if (s->fs) memcpy(r->fs, gfx_shader_input_id(s->fs), 32), r->has_fs = 1;
    VkPipeState legacy = *s;
    legacy.vs = legacy.fs = legacy.gs = NULL;
    legacy.prim_restart = 0;   // dynamic state: the same pipeline either way
    memcpy(r->state, &legacy, sizeof r->state);
}

// A pipeline was built for a draw: queue its record for the file. Caller holds P.lock.
static void keys_note(const VkPipeState *s) {
    if (s->gs || s->tcs || s->tes || !A.on || !K.path[0]) return;             // GS/tess prewarm records need a future explicit format
    KeyRec r;
    rec_fill(&r, s);
    if (!seen_add(rec_hash(&r))) return;
    if (K.pend_n == K.pend_cap) {
        uint32_t cap = K.pend_cap ? K.pend_cap * 2 : 64;
        KeyRec *t = realloc(K.pend, cap * sizeof *t);
        if (!t) return;
        K.pend = t, K.pend_cap = cap;
    }
    K.pend[K.pend_n++] = r;
}

// Appends the pending records (present thread or exit; never the render thread).
static void keys_flush(void) {
    if (!K.path[0]) return;
    plat_mutex_lock(&K.io);
    plat_mutex_lock(&P.lock);
    KeyRec *r = K.pend;
    uint32_t n = K.pend_n;
    K.pend = NULL, K.pend_n = K.pend_cap = 0;
    plat_mutex_unlock(&P.lock);
    if (n) {
        FILE *f = fopen(K.path, K.header_ok ? "ab" : "wb");
        int ok = f != NULL;
        if (ok && !K.header_ok) {
            KeysHeader h = {{'T', 'O', 'T', 'K', 'P', 'K', 'E', 'Y'}, KEYS_VERSION, sizeof(KeyRec)};
            ok = fwrite(&h, sizeof h, 1, f) == 1;
        }
        if (ok) ok = fwrite(r, sizeof *r, n, f) == n;
        if (ok) ok = plat_file_sync(f);   // appended records on the disk before the next append
        if (f) ok = !fclose(f) && ok;
        if (ok) K.header_ok = 1;
        else rt_log("vk_pipeline: cannot write %s", K.path);
    }
    free(r);
    plat_mutex_unlock(&K.io);
}

// Reads the key file into K.file and its record hashes into the set. Caller holds P.lock (ensure_init).
static void keys_open(void) {
    if (!A.on || !P.cache_path[0]) return;
    snprintf(K.path, sizeof K.path, "%s", P.cache_path);
    char *slash = strrchr(K.path, '\\'), *fslash = strrchr(K.path, '/');
    if (fslash > slash) slash = fslash;
    snprintf(slash ? slash + 1 : K.path, sizeof K.path - (size_t)(slash ? slash + 1 - K.path : 0), "pipeline-keys.bin");
    gfx_shader_record_at(K.path);   // shader-answers.bin next to it (gfx_shader.c)
    FILE *f = fopen(K.path, "rb");
    if (!f) return;
    KeysHeader h;
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (len >= (long)sizeof h && fread(&h, sizeof h, 1, f) == 1 && !memcmp(h.magic, "TOTKPKEY", 8) &&
        h.version == KEYS_VERSION && h.rec_size == sizeof(KeyRec)) {
        K.header_ok = 1;
        size_t n = ((size_t)len - sizeof h) / sizeof(KeyRec);
        if (n && (K.file = malloc(n * sizeof(KeyRec))) && fread(K.file, sizeof(KeyRec), n, f) == n) K.file_n = n;
        else free(K.file), K.file = NULL;
        for (size_t i = 0; i < K.file_n; i++) seen_add(rec_hash((const KeyRec *)K.file + i));
        if (len != (long)(sizeof h + n * sizeof(KeyRec)))   // a torn append: rewrite the file from what was read
            K.header_ok = 0;
    } else {
        rt_log("vk_pipeline: %s has another format or version; it is rewritten", K.path);
    }
    fclose(f);
    if (!K.header_ok && K.file_n) {   // keep the whole records of a torn file
        KeyRec *t = malloc(K.file_n * sizeof *t);
        if (t) memcpy(t, K.file, K.file_n * sizeof *t), K.pend = t, K.pend_n = K.pend_cap = (uint32_t)K.file_n;
    }
}

static double now_ms(void) { return (double)plat_now_ns() / 1e6; }

// Caller holds P.lock.
static void prebuild_report(void) {
    rt_log("vk_pipeline: prebuild done: %u built, %u failed, %u asked for by a draw first; %.0f ms after the device was "
           "ready", K.built, K.failed, K.promoted, now_ms() - K.t0);
}

static void pipe_worker(void *arg) {
    int me = (int)(intptr_t)arg;
    plat_mutex_lock(&P.lock);
    for (;;) {
        // With 3 or more workers one never takes low-queue work, so a waiting draw's library starts at once
        // (not with TOTK_PIPE_WAIT=draw).
        while (!U.head && !A.head && !(A.low && (A.threads < 3 || !U.on || A.low_running < A.threads - 1))) {
            U.idle++;
            plat_cond_wait(&work_cv, &P.lock);
            U.idle--;
        }
        if (U.head) {   // a library a draw waits for
            LibJob *lj = U.head;
            if (!(U.head = lj->next)) U.tail = NULL;
            lj->b->job = NULL;
            if (A.prio_low[me]) A.prio_low[me] = 0, plat_thread_priority(PLAT_PRIO_NORMAL);
            U.by_worker++, U.running++;
            lib_build(lj->b, lj->kind, &lj->s, &lj->k, lj->l);   // releases P.lock while building
            U.running--;
            free(lj);
            continue;
        }
        Job *j = A.head;
        int lowrun = !j;
        if (j) {
            if (!(A.head = j->next)) A.tail = NULL;
        } else {
            j = A.low;
            if ((A.low = j->next)) A.low->prev = NULL;
            else A.low_tail = NULL;
            A.low_running++;
        }
        j->next = j->prev = NULL;
        j->worker = me;
        if (j->low != A.prio_low[me]) {   // under P.lock, so a draw raising this thread (promote) is not undone
            A.prio_low[me] = j->low;
            plat_thread_priority(j->low ? PLAT_PRIO_BELOW_NORMAL : PLAT_PRIO_NORMAL);
        }
        // Step 1 for a job a draw waits for: its stage libraries and the fast link. Step 2, the optimised build, goes to
        // the head of the low queue, so a burst of new pipelines gets every fast link before any optimised build.
        if (P.gpl && !j->s.gs && (!j->prebuild || j->demanded) && !j->p->info.pipeline && !j->p->fast_tried && j->p->lay) {
            int final;
            VkPipeline f = gpl_link(&j->s, &j->k, j->p->lay, 1, &final);   // releases P.lock while building
            j->p->fast_tried = 1;
            if (f && !j->p->info.pipeline) {
                j->p->fast = j->p->info.pipeline = f, P.g.wlinks++;
                plat_cond_broadcast(&done_cv);
                j->low = 1, j->worker = -1, P.g.requeued++;
                j->prev = NULL, j->next = A.low;
                if (A.low) A.low->prev = j;
                else A.low_tail = j;
                A.low = j;
                A.low_running -= lowrun;
                continue;
            } else if (f) {
                vkDestroyPipeline(P.device, f, NULL);
            }
        }
        plat_mutex_unlock(&P.lock);
        VkPipeline pipe = create_graphics(&j->s, &j->k, j->l, j->fs_off);
        plat_mutex_lock(&P.lock);
        if (pipe || !j->p->fast) j->p->info.pipeline = pipe;   // a failed optimised build keeps the fast-linked one
        if (pipe && j->p->fast) P.g.swaps++;
        j->p->building = 0;
        j->p->job = NULL;
        if (pipe) {
            P.stats.graphics++, P.stats.async_built++;
            if (!j->prebuild) keys_note(&j->s);
        } else {
            P.stats.failures++;
            rt_log("vk_pipeline: graphics pipeline not built: pipeline creation failed");
        }
        if (j->prebuild) {
            if (pipe) K.built++;
            else K.failed++;
            K.promoted += j->demanded;
            if (!--K.left && !K.loading) prebuild_report();
        }
        A.low_running -= lowrun;
        if (!--A.inflight) plat_cond_broadcast(&A.idle);
        plat_cond_broadcast(&done_cv);
        if (pipe && (!j->prebuild || j->demanded)) perf_count(PERF_CNT_PIPE_ASYNC);   // a draw waited for it
        free(j);
    }
    return;
}

// Starts the pool on first use: half the logical processors, 2 to 8. Caller holds P.lock.
static int workers_start(void) {
    if (A.threads) return 1;
    uint32_t cpus = plat_cpu_usable();
    int n = cpus / 2 < 2 ? 2 : cpus / 2 > MAX_WORKERS ? MAX_WORKERS : (int)(cpus / 2);
    for (int i = 0; i < n; i++) {
        PlatThread *t = plat_thread_new(pipe_worker, (void *)(intptr_t)A.threads, "pipe worker");
        if (!t) break;
        A.thread[A.threads++] = t;   // kept: promote() raises a worker running a prebuild job
    }
    if (A.threads) rt_log("vk_pipeline: %d background graphics pipeline workers", A.threads);
    else rt_log("vk_pipeline: cannot start pipeline workers; building synchronously");
    return A.threads != 0;
}

static void workers_drain(void) {
    plat_mutex_lock(&P.lock);
    K.loading = 0;
    for (Job *j = A.low, *n; j; j = n) {   // queued prebuild jobs are dropped, not built
        n = j->next;
        j->p->building = 0, j->p->job = NULL;
        A.inflight--, K.left--;
        free(j);
    }
    A.low = A.low_tail = NULL;
    for (LibJob *j = U.head, *n; j; j = n) {   // queued library jobs too: their entries read as failed builds
        n = j->next;
        j->b->job = NULL, j->b->building = 0;
        free(j);
    }
    U.head = U.tail = NULL;
    while (A.inflight) plat_cond_wait(&A.idle, &P.lock);
    while (U.running) plat_cond_wait(&done_cv, &P.lock);
    plat_mutex_unlock(&P.lock);
}

void vk_pipeline_async_enable(void) {
    U.on = strcmp(cfg_value("TOTK_PIPE_WAIT"), "draw") != 0;
    const char *e = cfg_get("TOTK_PIPE_SYNC");
    if (e && *e && strcmp(e, "0")) return;
    A.on = 1;
}

int vk_pipeline_async_on(void) { return A.on; }

// A draw needs a pipeline a prebuild job owns: the job moves to the draw queue, or its worker to normal priority.
// Caller holds P.lock.
static void promote(Pipe *p) {
    Job *j = p->job;
    if (!j || !j->low) return;
    j->low = 0, j->demanded = 1;
    if (j->worker < 0) {
        if (j->prev) j->prev->next = j->next;
        else A.low = j->next;
        if (j->next) j->next->prev = j->prev;
        else A.low_tail = j->prev;
        j->next = j->prev = NULL;
        if (A.tail) A.tail->next = j;
        else A.head = j;
        A.tail = j;
        plat_cond_signal(&work_cv);
    } else if (A.prio_low[j->worker]) {
        A.prio_low[j->worker] = 0;
        plat_thread_set_priority(A.thread[j->worker], PLAT_PRIO_NORMAL);
    }
}

// Enters a missing pipeline: built here (mode 0), or queued for a draw (1) or for the prebuild (2). Failures are
// entered too. *queued: 1 when a job owns it. Caller holds P.lock.
static Pipe *pipe_miss(const VkPipeState *s, const GKey *k, uint64_t h, int mode, int *queued) {
    *queued = 0;
    const char *why = NULL;
    Bindings B = {0};
    Layout *l = NULL;
    uint32_t off = binding_span(s->vs) - 1;
    uint32_t tcs_off = off;
    if (s->tcs) off += binding_span(s->tcs) - 1;
    uint32_t tes_off = off;
    if (s->tes) off += binding_span(s->tes) - 1;
    uint32_t gs_off = off;
    if (s->gs) off += binding_span(s->gs) - 1;
    uint32_t fs_off = off;
    if (gfx_shader_stage(s->vs) != GFX_STAGE_VS || (s->tcs && gfx_shader_stage(s->tcs) != GFX_STAGE_TCS) ||
        (s->tes && gfx_shader_stage(s->tes) != GFX_STAGE_TES) || (s->gs && gfx_shader_stage(s->gs) != GFX_STAGE_GS) ||
        (s->fs && gfx_shader_stage(s->fs) != GFX_STAGE_FS)) why = "stage mismatch";
    else if (s->tcs && !s->tes) why = "tessellation control shader without evaluation shader";
    else if ((s->tcs || s->tes) && !P.f_tess) why = "device has no tessellationShader";
    else if (k->topo_class == 3 && !s->tcs && !s->tes) why = "patches require tessellation stages";
    if (!why && s->gs) why = geometry_validate(s, &vk_ctx()->props.limits);
    else if (!why && (s->tcs || s->tes) && !P.f_vertex_stores) {
        const GfxShader *shs[] = {s->vs, s->tcs, s->tes};
        for (unsigned j = 0; j < 3 && !why; j++) if (shs[j]) for (int kind = GFX_RES_SSBO; kind < GFX_RES_KINDS && !why; kind++) {
            const GfxShaderRes *res;
            int cnt = gfx_shader_resources(shs[j], kind, &res);
            for (int i = 0; i < cnt; i++)
                if ((kind == GFX_RES_SSBO && (res[i].flags & 1)) || (kind == GFX_RES_IMG && (res[i].flags & 4)))
                    why = "pre-raster stores require vertexPipelineStoresAndAtomics";
        }
    }
    if (!why && k->indep) {
        Bindings F = {0};
        if (!add_stage(&B, s->vs, 0) || (s->fs && !add_stage(&F, s->fs, 0))) why = "too many bindings";
        else if (!(l = layout_pair(&B, &F))) why = "descriptor layout creation failed";
        fs_off = 0;
    } else if (!why && (!add_stage(&B, s->vs, 0) || (s->tcs && !add_stage(&B, s->tcs, tcs_off)) ||
               (s->tes && !add_stage(&B, s->tes, tes_off)) || (s->gs && !add_stage(&B, s->gs, gs_off)) ||
               (s->fs && !add_stage(&B, s->fs, fs_off)))) why = "too many bindings";
    else if (!why && !l && !(l = layout_get(&B))) why = "descriptor layout creation failed";
    char lack[128];
    if (!why && !layout_covers(s, l, fs_off, lack, sizeof lack)) why = lack, l = NULL;
    VkPipeline pipe = VK_NULL_HANDLE;
    Job *j = NULL;
    if (!why && mode && workers_start() && (j = calloc(1, sizeof *j))) {
        *j = (Job){.l = l, .fs_off = fs_off, .low = mode == 2, .prebuild = mode == 2, .worker = -1, .s = *s, .k = *k};
    } else if (!why && !(pipe = create_graphics(s, k, l, fs_off))) {
        why = "pipeline creation failed";
    }
    if (why) P.stats.failures++, rt_log("vk_pipeline: graphics pipeline not built: %s", why);
    else if (!j) {
        P.stats.graphics++;
        if (mode != 2) keys_note(s);
    }
    Pipe *p = pipe_add(k, sizeof *k, h, pipe, l, l ? &B : NULL, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_shader_inputs(s->vs, NULL));
    if (!j || !p) {
        free(j);
        return p;
    }
    j->p = p;
    p->building = 1, p->job = j;
    if (mode == 2) {
        j->prev = A.low_tail;
        if (A.low_tail) A.low_tail->next = j;
        else A.low = j;
        A.low_tail = j;
        K.left++;
    } else {
        if (A.tail) A.tail->next = j;
        else A.head = j;
        A.tail = j;
    }
    A.inflight++;
    plat_cond_signal(&work_cv);
    *queued = 1;
    return p;
}

// A job still in the draw queue goes to the head of the low queue: its pipeline has (or is about to have) a fast-linked
// one, so the optimised build waits behind other draws' misses. Caller holds P.lock.
static void job_lower(Job *j) {
    if (!j || j->worker >= 0 || j->low) return;
    if (A.head == j) {
        if (!(A.head = j->next)) A.tail = NULL;
    } else {
        Job *q = A.head;
        while (q && q->next != j) q = q->next;
        if (!q) return;
        if (!(q->next = j->next)) A.tail = q;
    }
    j->low = 1, P.g.requeued++;
    j->prev = NULL, j->next = A.low;
    if (A.low) A.low->prev = j;
    else A.low_tail = j;
    A.low = j;
}

// A draw waits for pipeline s: its missing pre-rasterization and fragment shader libraries go to the head of the
// worker queues (U), so they build in parallel on idle workers, and this thread sleeps until both are published or
// end (now_ms) passes. When allow_steal is set (long one-shot waits), a job no worker took within 1 ms is built here;
// short frame waits leave cold compiles to workers so the replay thread never stalls. Caller holds P.lock.
static void lib_wait(const VkPipeState *s, const GKey *k, Layout *l, double end, int allow_steal) {
    ViKey vk_;
    PrKey pk;
    FsKey fk;
    FoKey ok;
    lib_keys(s, k, &vk_, &pk, &fk, &ok);
    U.waits++;
    const void *key[2] = {&pk, &fk};
    uint32_t size[2] = {sizeof pk, sizeof fk};
    Lib *b[2];
    int queued = 0;
    for (int i = 0; i < 2; i++) {
        uint64_t h = key_hash(key[i], size[i]);
        if ((b[i] = lib_find(h, key[i], size[i]))) continue;
        if (!half_layout(l, i)) return;   // gpl_link reports it
        LibJob *j = calloc(1, sizeof *j);
        if (!j || !(b[i] = lib_new(h, key[i], size[i]))) {
            free(j);
            return;
        }
        *j = (LibJob){.b = b[i], .kind = i ? LIB_FS : LIB_PR, .l = l, .s = *s, .k = *k};
        b[i]->job = j;
        if (U.tail) U.tail->next = j;
        else U.head = j;
        U.tail = j;
        U.queued++, queued++;
    }
    if (queued) plat_cond_broadcast(&work_cv);
    double steal_at = now_ms() + 1.0;
    for (;;) {
        if (!b[0]->building && !b[1]->building) return;
        double now = now_ms();
        if (now >= end) {
            U.timeouts++;
            return;
        }
        Lib *q = b[0]->job ? b[0] : b[1]->job ? b[1] : NULL;
        if (allow_steal && q && (now >= steal_at || !U.idle)) {
            U.stolen++;
            lib_steal(q);   // releases P.lock while building
            continue;
        }
        double until = (allow_steal && q && steal_at < end) ? steal_at : end;
        plat_cond_wait_ms(&done_cv, &P.lock, (uint32_t)(until - now) + 1);
    }
}

static VkPipeline graphics(const VkPipeState *s, const VkPipeInfo **info, int async, int *pending, uint32_t wait_ms) {
    if (info) *info = NULL;
    if (pending) *pending = 0;
    if (!s->vs || !ensure_init()) return VK_NULL_HANDLE;
    GKey k;
    gkey_fill(s, &k);
    uint64_t h = key_hash(&k, sizeof k);
    plat_mutex_lock(&P.lock);
    Pipe *p = pipe_find(&k, sizeof k, h);
    int queued;
    if (p) {
        if (!p->building) P.stats.hits++;
    } else {
        p = pipe_miss(s, &k, h, async, &queued);
    }
    // A draw that would wait (wait_ms) gets its missing shader libraries built at once, the vertex and fragment ones in
    // parallel on idle workers (lib_wait; about 0.12 ms per library from the driver's disk cache, 5-180 ms cold), and
    // links them here: its own job may queue behind optimised builds of earlier pipelines. The job then only does the
    // optimised build, from the low queue. Other draws leave the libraries to the job and are skipped meanwhile.
    // TOTK_PIPE_WAIT=draw builds them on this thread one after the other instead, as before; TOTK_GPL_DRAW_BUILD=0
    // leaves them to the job.
    static int draw_build = -1;
    if (draw_build < 0) {
        const char *e = cfg_get("TOTK_GPL_DRAW_BUILD");
        draw_build = !(e && !strcmp(e, "0"));
        rt_log("vk_pipeline: a draw that waits for its pipeline %s", !draw_build ? "leaves its libraries to its job"
               : U.on ? "has its libraries built in parallel on the workers, ahead of other jobs"
                      : "builds its libraries itself (TOTK_PIPE_WAIT=draw)");
    }
    double end = wait_ms ? now_ms() + wait_ms : 0;
    if (p && p->building && P.gpl && !s->gs && !s->tcs && !s->tes && !p->info.pipeline && !p->fast_tried && p->lay) {
        int final = 0, build = wait_ms != 0 && draw_build;
        uint64_t p0 = perf_begin(), t0 = qpc();
        if (build && U.on) {
            job_lower(p->job);   // its worker would only wait for the same libraries; it links them if this draw cannot
            lib_wait(s, &k, (Layout *)p->lay, end, wait_ms > 50);   // releases P.lock while waiting
            build = 0;                                // links here when both libraries exist (gpl_link build 0)
        } else if (build) {
            p->fast_tried = 1;   // the job, if a worker takes it meanwhile, goes straight to the optimised build
        }
        VkPipeline f = p->info.pipeline ? VK_NULL_HANDLE : gpl_link(s, &k, p->lay, build, &final);   // build 1 releases P.lock
        perf_end(PERF_PIPE, p0);
        if (wait_ms && draw_build) {
            double ms = ms_since(t0);
            P.g.dlinks++, P.g.dlink_ms += ms;
            if (ms > P.g.dlink_max) P.g.dlink_max = ms;
            if (ms > 5.0 && P.g.slow++ < 16)
                rt_log("vk_pipeline: gpl: a waiting draw %s its libraries in %.1f ms", U.on ? "got" : "built", ms);
        }
        if (final) p->fast_tried = 1;
        if (f && !p->info.pipeline) {
            p->fast = p->info.pipeline = f;
            job_lower(p->job);
            plat_cond_broadcast(&done_cv);
        } else if (f) {
            vkDestroyPipeline(P.device, f, NULL);   // a worker published one while the lock was free
        }
    }
    if (p && p->building && !p->info.pipeline) {
        promote(p);
        uint64_t p0 = wait_ms ? perf_begin() : 0;   // the wait counts as the render thread's pipeline time
        double now;
        while (p->building && !p->info.pipeline && wait_ms && (now = now_ms()) < end)
            plat_cond_wait_ms(&done_cv, &P.lock, (uint32_t)(end - now) + 1);
        if (wait_ms) perf_end(PERF_PIPE, p0);
        if (wait_ms && !p->building) perf_count(PERF_CNT_PIPE_WAIT);
    }
    int wait = p && p->building && !p->info.pipeline;
    if (wait) P.stats.pending_skips++;
    VkPipeline pipe = p ? p->info.pipeline : VK_NULL_HANDLE;
    plat_mutex_unlock(&P.lock);
    if (wait) {
        perf_count(PERF_CNT_PIPE_SKIP);
        if (pending) *pending = 1;
        return VK_NULL_HANDLE;
    }
    if (!p) return VK_NULL_HANDLE;
    if (info) *info = &p->info;
    return pipe;
}

VkPipeline vk_pipeline_graphics(const VkPipeState *s, const VkPipeInfo **info) {
    return graphics(s, info, 0, NULL, 0);
}

VkPipeline vk_pipeline_graphics_async(const VkPipeState *s, const VkPipeInfo **info, int *pending, uint32_t wait_ms) {
    return graphics(s, info, A.on, pending, wait_ms);
}

// ---- boot prewarm from the key file (comment at "pipeline keys")

static int id_cmp(const void *x, const void *y) { return memcmp(x, y, 32); }

// Builds queued prebuild jobs until the low queue is empty, beside the pipe_worker pool (same bookkeeping).
static void warm_builder(void *arg) {
    (void)arg;
    plat_mutex_lock(&P.lock);
    while (A.low) {
        Job *j = A.low;
        if ((A.low = j->next)) A.low->prev = NULL;
        else A.low_tail = NULL;
        j->next = j->prev = NULL;
        j->low = 0;                    // not on a pool thread: promote() has nothing to raise
        plat_mutex_unlock(&P.lock);
        VkPipeline pipe = create_graphics(&j->s, &j->k, j->l, j->fs_off);
        plat_mutex_lock(&P.lock);
        if (pipe || !j->p->fast) j->p->info.pipeline = pipe;   // a failed optimised build keeps the fast-linked one
        if (pipe && j->p->fast) P.g.swaps++;
        j->p->building = 0;
        j->p->job = NULL;
        if (pipe) {
            P.stats.graphics++, P.stats.async_built++, K.built++;
        } else {
            P.stats.failures++, K.failed++;
            rt_log("vk_pipeline: graphics pipeline not built: pipeline creation failed");
        }
        K.promoted += j->demanded;
        K.left--;
        if (!--A.inflight) plat_cond_broadcast(&A.idle);
        plat_cond_broadcast(&done_cv);
        free(j);
    }
    plat_mutex_unlock(&P.lock);
    return;
}

static void lb_start(const uint32_t pr_hist[16], const uint32_t fs_hist[4]);

void vk_pipeline_prewarm(void) {
    const char *gpu = rt_config()->gpu;
    uint32_t pr_hist[16] = {0}, fs_hist[4] = {0};   // library state of the recorded pipelines (lb_start)
    if (!A.on || (gpu && !strcmp(gpu, "null"))) return;
    if (!cfg_bool("TOTK_PIPE_PREBUILD")) {   // prebuild_start logs the off case
        if (ensure_init()) lb_start(pr_hist, fs_hist);
        return;
    }
    double t0 = now_ms();
    K.warm = 1;
    if (!ensure_init() || !K.file_n) {
        rt_log("vk_pipeline: prewarm: no pipeline keys (%s)", K.path[0] ? K.path : "<none>");
        if (P.ready) lb_start(pr_hist, fs_hist);
        return;
    }
    const KeyRec *r = (const KeyRec *)K.file;
    size_t n = K.file_n, m = 0;
    uint8_t (*ids)[32] = malloc(2 * n * 32);
    const GfxShader **sh = calloc(2 * n, sizeof *sh);
    if (!ids || !sh) {
        free(ids), free(sh);
        return;
    }
    for (size_t i = 0; i < n; i++) {
        memcpy(ids[m++], r[i].vs, 32);
        if (r[i].has_fs) memcpy(ids[m++], r[i].fs, 32);
    }
    qsort(ids, m, 32, id_cmp);
    size_t u = 0;
    for (size_t i = 0; i < m; i++)
        if (!u || memcmp(ids[u - 1], ids[i], 32)) memcpy(ids[u++], ids[i], 32);
    int cpus = (int)plat_cpu_usable();
    const char *pe = cfg_get("TOTK_PREWARM_XLATE");   // no fixed default: half the CPUs, at most 16, when unset
    int procs = pe && *pe ? atoi(pe) : cpus / 2 > 16 ? 16 : cpus / 2;
    gfx_shader_prewarm((const uint8_t(*)[32])ids, u, sh, cpus, procs < 1 ? 1 : procs);
    double t1 = now_ms();

    if (P.indep) {   // vertex output unions first: workers may take a job before the queue is complete
        uint64_t pair = 0, uni = 0, pairs = 0;
        for (size_t i = 0; i < n; i++) {
            const uint8_t (*v)[32] = bsearch(r[i].vs, ids, u, 32, id_cmp);
            const uint8_t (*f)[32] = r[i].has_fs ? bsearch(r[i].fs, ids, u, 32, id_cmp) : NULL;
            if (!v || !f || !sh[v - ids] || !sh[f - ids]) continue;
            GfxShaderIo io[32];
            vs_outs(sh[v - ids], sh[f - ids], io);
            pair += (uint64_t)__builtin_popcount(gfx_shader_inputs(sh[f - ids], NULL)), pairs++;
        }
        for (uint32_t j = 0; j < VS_OUTS_CAP; j++) uni += VO.vs[j] ? (uint64_t)__builtin_popcount(VO.mask[j]) : 0;
        rt_log("vk_pipeline: vertex output unions: %u vertex shaders, %.2f locations each; %llu pairs read %.2f each",
               VO.n, VO.n ? (double)uni / VO.n : 0.0, (unsigned long long)pairs, pairs ? (double)pair / pairs : 0.0);
    }
    uint32_t queued = 0, dropped = 0, known = 0;
    plat_mutex_lock(&P.lock);
    K.t0 = t1;
    K.loading = 1;
    for (size_t i = 0; i < n; i++) {
        const uint8_t (*v)[32] = bsearch(r[i].vs, ids, u, 32, id_cmp);
        const uint8_t (*f)[32] = r[i].has_fs ? bsearch(r[i].fs, ids, u, 32, id_cmp) : NULL;
        const GfxShader *vs = v ? sh[v - ids] : NULL, *fs = f ? sh[f - ids] : NULL;
        if (!vs || (r[i].has_fs && !fs)) {
            dropped++;
            continue;
        }
        VkPipeState s = {0};
        memcpy(&s, r[i].state, sizeof r[i].state);
        s.vs = vs, s.fs = fs;
        GKey k;
        gkey_fill(&s, &k);
        pr_hist[(k.clamp & 1) | (k.poly_mode & 3) << 1 | (k.minus_w & 1) << 3]++;
        fs_hist[k.samples >= 8 ? 3 : k.samples >= 4 ? 2 : k.samples >= 2 ? 1 : 0]++;
        uint64_t h = key_hash(&k, sizeof k);
        int q = 0;
        if (pipe_find(&k, sizeof k, h)) known++;
        else pipe_miss(&s, &k, h, 2, &q), queued += (uint32_t)q;
    }
    K.loading = 0;
    plat_mutex_unlock(&P.lock);
    free(ids), free(sh);

    PlatThread *t[64];
    int nt = 0;
    for (int i = 0; i < cpus && i < 64 && queued; i++)
        if ((t[nt] = plat_thread_new(warm_builder, NULL, "pipe prewarm"))) nt++;
    if (!nt) warm_builder(NULL);
    for (int i = 0; i < nt; i++)
        while (!plat_thread_join_ns(t[i], 2000000000u))
            rt_log("vk_pipeline: prewarm: %u of %u pipelines, %.0f ms", K.built + K.failed, queued, now_ms() - t1);
    plat_mutex_lock(&P.lock);
    while (K.left) plat_cond_wait(&done_cv, &P.lock);   // jobs a pool worker took
    rt_log("vk_pipeline: prewarm: %zu records in %s: %u pipelines built, %u failed, %u already built, %u dropped "
           "(shader neither cached nor stored); shaders %.0f ms, pipelines %.0f ms on %d threads, total %.0f ms",
           n, K.path, K.built, K.failed, known, dropped, t1 - t0, now_ms() - t1, nt, now_ms() - t0);
    free(K.file);
    K.file = NULL;
    plat_mutex_unlock(&P.lock);
    lb_start(pr_hist, fs_hist);
}

// ensure_init's hook: without a prewarm (TOTK_PIPE_PREBUILD=0, or the device came up first elsewhere) the records
// are not built. Caller holds no lock.
static void prebuild_start(void) {
    plat_mutex_lock(&P.lock);
    if (K.file && !K.warm) {
        rt_log("vk_pipeline: prebuild off%s; %zu records not built",
               !cfg_bool("TOTK_PIPE_PREBUILD") ? " (TOTK_PIPE_PREBUILD=0)" : " (no boot prewarm)", K.file_n);
        free(K.file);
        K.file = NULL;
    }
    plat_mutex_unlock(&P.lock);
}

// Clamps oversized compute Workgroup shared-memory arrays to maxComputeSharedMemorySize (P.smem_limit) and fills in
// the translator's SMEM_WRAP_SENTINEL constant (0x7ffe5a3bu) so wrap indexing stays valid on 32 KiB devices.
#define SMEM_WRAP_SENTINEL 0x7ffe5a3bu
static uint32_t *spirv_clamp_shared(const uint32_t *w, uint64_t n, uint32_t limit, uint64_t *out_n,
                                    uint32_t *from_b, uint32_t *to_b) {
    enum { OP_TYPE_VECTOR = 23, OP_TYPE_ARRAY = 28, SC_WORKGROUP = 4 };
    if (!w || n < 5 || !limit || !w[3] || w[3] > (1u << 20)) return NULL;
    uint32_t bound = w[3];
    uint32_t *elem_t = calloc(bound, 4), *len_id = calloc(bound, 4), *const_v = calloc(bound, 4), *const_t = calloc(bound, 4);
    uint32_t *ptr_elem = calloc(bound, 4), *bytes_of = calloc(bound, 4);
    uint64_t *arr_at = calloc(bound, 8);
    uint8_t *has_const = calloc(bound, 1), *is_arr = calloc(bound, 1), *ptr_sc = calloc(bound, 1);
    uint32_t *o = NULL;
    int bad = !elem_t || !len_id || !const_v || !const_t || !ptr_elem || !bytes_of || !arr_at || !has_const || !is_arr || !ptr_sc;
    uint64_t sent_at = 0, total_bytes = 0, big_bytes = 0;
    uint32_t big_arr = 0, big_eb = 0, big_cnt = 0, big_len = 0;
    for (uint64_t i = 5; !bad && i < n;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > n) { bad = 1; break; }
        const uint32_t *a = w + i + 1;
        if (op == SPV_OP_FUNCTION) break;
        if ((op == SPV_OP_TYPE_INT || op == SPV_OP_TYPE_FLOAT) && len >= 3 && a[0] < bound) {
            bytes_of[a[0]] = a[1] / 8u;
        } else if (op == OP_TYPE_VECTOR && len == 4 && a[0] < bound && a[1] < bound) {
            bytes_of[a[0]] = bytes_of[a[1]] * a[2];
        } else if (op == SPV_OP_CONSTANT && len == 4 && a[1] < bound) {
            const_t[a[1]] = a[0], const_v[a[1]] = a[2], has_const[a[1]] = 1;
            if (a[2] == SMEM_WRAP_SENTINEL) sent_at = i;
        } else if (op == OP_TYPE_ARRAY && len == 4 && a[0] < bound && a[1] < bound && a[2] < bound) {
            is_arr[a[0]] = 1, elem_t[a[0]] = a[1], len_id[a[0]] = a[2], arr_at[a[0]] = i;
            if (has_const[a[2]] && bytes_of[a[1]]) {
                uint64_t sz = (uint64_t)bytes_of[a[1]] * const_v[a[2]];
                bytes_of[a[0]] = sz > UINT32_MAX ? UINT32_MAX : (uint32_t)sz;
            }
        } else if (op == SPV_OP_TYPE_POINTER && len == 4 && a[0] < bound) {
            ptr_sc[a[0]] = (uint8_t)a[1], ptr_elem[a[0]] = a[2];
        } else if (op == SPV_OP_VARIABLE && len >= 4 && a[2] == SC_WORKGROUP && a[0] < bound && ptr_sc[a[0]] == SC_WORKGROUP) {
            uint32_t pt = ptr_elem[a[0]];
            uint32_t sz = pt < bound ? bytes_of[pt] : 0;
            total_bytes += sz;
            if (pt < bound && is_arr[pt] && sz > big_bytes) {
                big_bytes = sz, big_arr = pt, big_eb = elem_t[pt] < bound ? bytes_of[elem_t[pt]] : 0;
                big_len = len_id[pt], big_cnt = big_len < bound && has_const[big_len] ? const_v[big_len] : 0;
            }
        }
        i += len;
    }
    if (!bad && total_bytes && (sent_at || total_bytes > limit)) {
        *from_b = (uint32_t)(total_bytes > UINT32_MAX ? UINT32_MAX : total_bytes);
        *to_b = *from_b;
        uint32_t keep_cnt = big_cnt;
        if (total_bytes > limit && big_arr && big_eb && arr_at[big_arr] && big_len < bound && const_t[big_len]) {
            uint64_t other = total_bytes - big_bytes;
            if (limit >= other + big_eb) {
                keep_cnt = (uint32_t)((limit - other) / big_eb);
                *to_b = (uint32_t)(other + (uint64_t)keep_cnt * big_eb);
            }
        }
        uint32_t wrap_val = keep_cnt;
        if (keep_cnt == big_cnt && sent_at) {
            uint32_t p2 = 1;
            while (p2 < big_cnt && p2 < (1u << 30)) p2 <<= 1;
            wrap_val = big_cnt ? (p2 >= big_cnt ? p2 : big_cnt) : 1;
        }
        if (keep_cnt < big_cnt && arr_at[big_arr]) {
            o = malloc((n + 4) * 4);
            if (o) {
                uint64_t ins = arr_at[big_arr];
                uint32_t new_len = bound++;
                memcpy(o, w, ins * 4);
                o[ins] = 4u << 16 | SPV_OP_CONSTANT, o[ins + 1] = const_t[big_len], o[ins + 2] = new_len, o[ins + 3] = keep_cnt;
                memcpy(o + ins + 4, w + ins, (n - ins) * 4);
                o[ins + 4 + 3] = new_len;
                if (sent_at) o[(sent_at >= ins ? sent_at + 4 : sent_at) + 3] = wrap_val;
                o[3] = bound;
                *out_n = n + 4;
            }
        } else if (sent_at) {
            o = malloc(n * 4);
            if (o) {
                memcpy(o, w, n * 4);
                o[sent_at + 3] = wrap_val;
                *out_n = n;
            }
        }
    }
    free(elem_t), free(len_id), free(const_v), free(const_t), free(ptr_elem), free(bytes_of), free(arr_at);
    free(has_const), free(is_arr), free(ptr_sc);
    return o;
}

static int compute_pascal_cta_overflow(VkPipeline pipe, const GfxShader *cs, const uint32_t local[3], uint64_t wg_threads) {
    VkCtx *c = vk_ctx();
    if (!c || !c->pascal_cta_guard || !c->has_pipeline_exec_info || wg_threads <= 256) return 0;
    PFN_vkGetPipelineExecutablePropertiesKHR get_props =
        (PFN_vkGetPipelineExecutablePropertiesKHR)vkGetDeviceProcAddr(c->device, "vkGetPipelineExecutablePropertiesKHR");
    PFN_vkGetPipelineExecutableStatisticsKHR get_stats =
        (PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(c->device, "vkGetPipelineExecutableStatisticsKHR");
    if (!get_props || !get_stats) return 0;
    uint32_t ne = 0;
    VkPipelineInfoKHR pinfo = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = pipe};
    if (get_props(c->device, &pinfo, &ne, NULL) != VK_SUCCESS || !ne) return 0;
    uint64_t max_regs = 0;
    for (uint32_t i = 0; i < ne; i++) {
        VkPipelineExecutableInfoKHR ei = {.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
                                          .pipeline = pipe, .executableIndex = i};
        uint32_t ns = 0;
        if (get_stats(c->device, &ei, &ns, NULL) != VK_SUCCESS || !ns) continue;
        VkPipelineExecutableStatisticKHR *st = calloc(ns, sizeof *st);
        if (!st) continue;
        for (uint32_t j = 0; j < ns; j++) st[j].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        if (get_stats(c->device, &ei, &ns, st) == VK_SUCCESS) {
            for (uint32_t j = 0; j < ns; j++) {
                if (!strcmp(st[j].name, "Register Count") || !strcmp(st[j].name, "Registers")) {
                    uint64_t r = 0;
                    if (st[j].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) r = st[j].value.u64;
                    else if (st[j].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR && st[j].value.i64 > 0)
                        r = (uint64_t)st[j].value.i64;
                    if (r > max_regs) max_regs = r;
                }
            }
        }
        free(st);
    }
    if (!max_regs) return 0;
    // Pascal/Maxwell SM register file is 65,536 32-bit registers per CTA, allocated in 256-reg granules per 32-thread
    // warp (8 regs/thread granularity). Launching a CTA above 65,536 regs faults Class 0xC1C0 with Xid 13 SKEDCHECK19.
    uint64_t regs_aligned = (max_regs + 7ull) & ~7ull;
    uint64_t warps = (wg_threads + 31ull) / 32ull;
    uint64_t cta_regs = regs_aligned * (warps * 32ull);
    const uint8_t *k = gfx_shader_key(cs);
    char kh[17];
    snprintf(kh, sizeof kh, "%02x%02x%02x%02x%02x%02x%02x%02x", k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7]);
    if (cta_regs > 65536ull) {
        rt_log("vk_pipeline: GUARDED Pascal CTA register overflow on compute %s (origin %016llx, local=%ux%ux%u=%llu threads, "
               "regs=%llu aligned=%llu, cta_regs=%llu > 65536): skipping fatal dispatch to prevent Xid 13 SKEDCHECK19",
               kh, (unsigned long long)gfx_shader_origin(cs), local[0], local[1], local[2],
               (unsigned long long)wg_threads, (unsigned long long)max_regs, (unsigned long long)regs_aligned,
               (unsigned long long)cta_regs);
        return 1;
    }
    rt_log("vk_pipeline: Pascal CTA check OK on compute %s (local=%ux%ux%u=%llu threads, regs=%llu aligned=%llu, cta_regs=%llu / 65536)",
           kh, local[0], local[1], local[2], (unsigned long long)wg_threads, (unsigned long long)max_regs,
           (unsigned long long)regs_aligned, (unsigned long long)cta_regs);
    return 0;
}

// A compute pipeline for cs in layout l; VK_NULL_HANDLE on failure. No lock needed (P.cache is driver-synchronised).
static VkPipeline compute_create(const GfxShader *cs, const Layout *l) {
    uint64_t words;
    const uint32_t *code = gfx_shader_spirv(cs, &words);
    uint32_t local[3] = {1, 1, 1};
    gfx_shader_local_size(cs, local);
    uint64_t wg_threads = (uint64_t)local[0] * (uint64_t)local[1] * (uint64_t)local[2];
    VkCtx *ctx = vk_ctx();
    int pascal_check = ctx && ctx->pascal_cta_guard && wg_threads > 256;
    uint32_t from_b = 0, to_b = 0;
    uint64_t cw = words;
    uint32_t *clamped = P.smem_limit ? spirv_clamp_shared(code, words, P.smem_limit, &cw, &from_b, &to_b) : NULL;
    if (clamped) {
        if (from_b > to_b)
            LOG_ONCE("vk_pipeline: compute shared memory clamped from %u to %u bytes (maxComputeSharedMemorySize %u)",
                     from_b, to_b, P.smem_limit);
        code = clamped, words = cw;
    }
    PipeMod m = make_stage_mod(cs, code, words);
    free(clamped);
    if (!m.ok) return VK_NULL_HANDLE;
    VkPipelineCreateFlags flags = vk_pipeline_capture_flags();
    if (pascal_check) {
        // Never disable driver optimization on >256-thread compute shaders under Pascal guard (inflates register pressure),
        // and capture executable statistics so we can verify exact CTA register consumption before dispatch.
        flags &= ~VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
        if (ctx->has_pipeline_exec_info) flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    }
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rqc;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .pName = "main"},
                                      .flags = flags, .layout = l->layout};
    pin_subgroup32(&ci.stage, &rqc, code, words);
    pipe_mod_attach(&m, &ci.stage);
    VkPipeline pipe = VK_NULL_HANDLE;
    plat_mutex_lock_shared(&cache_rw);
    VkResult cr = vkCreateComputePipelines(P.device, P.cache, 1, &ci, NULL, &pipe);
    plat_mutex_unlock_shared(&cache_rw);
    if (cr != VK_SUCCESS) pipe = VK_NULL_HANDLE;
    if (pipe && pascal_check && compute_pascal_cta_overflow(pipe, cs, local, wg_threads)) {
        vkDestroyPipeline(P.device, pipe, NULL);
        pipe = VK_NULL_HANDLE;
    }
    pipe_mod_free(&m);
    return pipe;
}

// The layout of a compute shader in *B; NULL with *why on failure. Caller holds P.lock.
static Layout *compute_layout(const GfxShader *cs, Bindings *B, const char **why) {
    Layout *l = NULL;
    if (gfx_shader_stage(cs) != GFX_STAGE_CS) *why = "not a compute shader";
    else if (!add_stage(B, cs, 0)) *why = "too many bindings";
    else if (!(l = layout_get(B))) *why = "descriptor layout creation failed";
    return l;
}

// ---- stage library prebuild
// Two places build what a draw would otherwise build while the game waits:
// - totk.exe --prepare-shaders (lb_warm_prepared), after the translation, on every core: for each prepared variant
//   (shader-prepared.bin) the pre-rasterization library of a vertex shader, the fragment-shader library of a fragment
//   shader and the pipeline of a compute shader, each built from a private shader copy and destroyed at once. What
//   stays is the driver's own disk cache: on AMD a library built again in a later process takes 0.1 ms instead of
//   55 ms (vertex) / 28 ms (fragment). Our pipeline-cache.bin is not written there:
//   it would grow by about 10 KB per library (~240 MB) and be read into memory at every boot.
// - boot (lb_worker), after the pipeline-key prewarm, on cpus/4 threads at PLAT_PRIO_IDLE (the short P.lock
//   sections and shader loads at normal priority, so a preempted thread never holds the lock the replay needs):
//   compute pipelines of every recorded and prepared compute shader, kept (vk_pipeline_compute builds compute
//   synchronously on the replay thread; 163 prepared), and the libraries of the first TOTK_LIB_PREBUILD_KEEP variants
//   play recorded (priority 0), kept in libs[] with their shaders. KEEP defaults to 0: a kept library costs 140-460 KB
//   of process memory (10,000 kept took 9 GB in run 1) to save a rebuild the driver cache makes 0.1 ms.
// Library state: the vertex output union known now (vs_union_peek; the prewarm fills it from pipeline-keys.bin, the
// preparation has none), the clamp, polygon mode and depth mode most recorded pipelines use (defaults without a key
// file: clamp 0, fill, -w..w), single-sampled, no dual source; the state dynamic on this GPU is 0 in every key.
// A draw that meets such a variant in a new pipeline then gets its libraries from libs[] or the driver cache and
// fast-links (gpl_link). TOTK_LIB_PREBUILD=0 turns the boot part off, =N stops it after N variants;
// TOTK_LIB_PREBUILD_THREADS sets its thread count.
#define LB_MAX_THREADS 24

static struct {
    GfxWarmEnt *e;
    size_t n;
    volatile int64_t next;
    volatile int32_t stop, running;
    int threads;
    PlatThread *th[LB_MAX_THREADS];
    uint8_t clamp, poly, minus_w, samples;             // library state (GKey fields)
    double t0, ms[3];                                  // ms: build time per kind (vertex, fragment, compute)
    // warmed: driver cache only; nolib: vertex and fragment variants skipped with the graphics pipeline library off
    uint64_t built[3], have[3], fail[3], warmed[3], noshader, nolib, done, cs_draw;
    double warm_ms[3];
    volatile int32_t kept;                                // libraries entered in libs[] so far
    int32_t keep_n;
    int idle;                                          // build at PLAT_PRIO_IDLE (boot), normal (preparation)
    PlatMutex stat;
} LB = {.stat = PLAT_MUTEX_INIT};

VkPipeline vk_pipeline_compute(const GfxShader *cs, const VkPipeInfo **info) {
    if (info) *info = NULL;
    if (!cs || !ensure_init()) return VK_NULL_HANDLE;
    struct { const GfxShader *cs; uint32_t compute; } k = {cs, 1};
    uint64_t h = key_hash(&k, sizeof k);
    plat_mutex_lock(&P.lock);
    Pipe *p = pipe_find(&k, sizeof k, h);
    if (p) {
        P.stats.hits++;
        const VkPipeInfo *pi = &p->info;
        VkPipeline ret = p->info.pipeline;
        plat_mutex_unlock(&P.lock);
        if (info) *info = pi;
        return ret;
    }
    const char *why = NULL;
    Bindings B = {0};
    Layout *l = compute_layout(cs, &B, &why);
    // Drop P.lock while the Vulkan driver compiles the compute pipeline (P.cache is driver-synchronised and Layout
    // entries live until shutdown) so autosave_once() and background pipeline workers never stall during long compiles.
    plat_mutex_unlock(&P.lock);
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!why) {
        uint64_t p0 = perf_begin();
        pipe = compute_create(cs, l);
        perf_end(PERF_PIPE, p0);
        if (!pipe) why = "pipeline creation failed";
    }
    plat_mutex_lock(&P.lock);
    p = pipe_find(&k, sizeof k, h);
    if (p) {
        if (pipe) vkDestroyPipeline(P.device, pipe, NULL);
        P.stats.hits++;
    } else {
        if (why) {
            P.stats.failures++;
            rt_log("vk_pipeline: compute pipeline not built: %s", why);
        } else {
            P.stats.compute++;
            LB.cs_draw++;
        }
        p = pipe_add(&k, sizeof k, h, pipe, l, l ? &B : NULL, VK_PIPELINE_BIND_POINT_COMPUTE, 0);
    }
    const VkPipeInfo *pi = p ? &p->info : NULL;
    VkPipeline ret = p ? p->info.pipeline : VK_NULL_HANDLE;
    plat_mutex_unlock(&P.lock);
    if (info) *info = pi;
    return ret;
}

static void lb_lock(void) {
    plat_thread_priority(PLAT_PRIO_NORMAL);
    plat_mutex_lock(&P.lock);
}

static void lb_unlock(void) {
    plat_mutex_unlock(&P.lock);
    if (LB.idle) plat_thread_priority(PLAT_PRIO_BELOW_NORMAL);
}

static void lb_count(int kind, int what, double ms) {   // what: 0 built, 1 already there, 2 failed, 3 cache only
    plat_mutex_lock(&LB.stat);
    if (what == 3) LB.warmed[kind]++, LB.warm_ms[kind] += ms;
    else (what == 0 ? LB.built : what == 1 ? LB.have : LB.fail)[kind]++, LB.ms[kind] += ms;
    plat_mutex_unlock(&LB.stat);
}

// vs_union_missing for vs alone, without entering vs into the union table (it holds VS_OUTS_CAP shaders).
static uint32_t vs_union_peek(const GfxShader *vs, GfxShaderIo fin[32]) {
    GfxShaderIo vout[32];
    uint32_t need = 0, have = gfx_shader_outputs(vs, vout), missing = 0;
    memset(fin, 0, 32 * sizeof *fin);
    plat_mutex_lock_shared(&VO.lock);
    uint32_t j = (uint32_t)(((uintptr_t)vs >> 4) * 0x9e3779b1u) & (VS_OUTS_CAP - 1);
    while (VO.vs[j] && VO.vs[j] != vs) j = (j + 1) & (VS_OUTS_CAP - 1);
    if (VO.vs[j]) need = VO.mask[j], memcpy(fin, VO.io[j], 32 * sizeof *fin);
    plat_mutex_unlock_shared(&VO.lock);
    if (P.vs_outs_all)
        for (int i = 0; i < 32; i++)
            if (!(need >> i & 1)) fin[i] = (GfxShaderIo){GFX_TYPE_FLOAT, 4, 0, 32}, need |= 1u << i;
    for (int i = 0; i < 32; i++)
        if (need >> i & 1 && !(have >> i & 1)) missing |= 1u << i;
    return missing;
}

static void lb_compute(const GfxShader *cs) {
    struct { const GfxShader *cs; uint32_t compute; } k = {cs, 1};
    uint64_t h = key_hash(&k, sizeof k);
    Bindings B = {0};
    const char *why = NULL;
    lb_lock();
    Layout *l = pipe_find(&k, sizeof k, h) ? NULL : compute_layout(cs, &B, &why);
    int have = !l && !why;
    lb_unlock();
    if (!l) {
        lb_count(2, have ? 1 : 2, 0);
        return;
    }
    double t0 = now_ms();
    VkPipeline pipe = compute_create(cs, l);
    double ms = now_ms() - t0;
    lb_lock();
    if (pipe && !pipe_find(&k, sizeof k, h)) {
        pipe_add(&k, sizeof k, h, pipe, l, &B, VK_PIPELINE_BIND_POINT_COMPUTE, 0);
        P.stats.compute++;
    } else if (pipe) {
        vkDestroyPipeline(P.device, pipe, NULL);
        have = 1;
    }
    lb_unlock();
    lb_count(2, pipe ? have : 2, ms);
}

// The pre-rasterization (vertex) or fragment-shader library of one shader with the LB state.
// keep 0: build into the driver's pipeline cache only (sh is a private copy; the library is destroyed).
static void lb_library(const GfxShader *sh, int vertex, int keep) {
    int kind = vertex ? LIB_PR : LIB_FS, stat = vertex ? 0 : 1;
    VkPipeState s;
    vk_pipe_state_defaults(&s);
    GKey k;
    memset(&k, 0, sizeof k);
    k.clamp = LB.clamp, k.poly_mode = LB.poly, k.minus_w = LB.minus_w, k.samples = LB.samples;
    PrKey pk;
    FsKey fk;
    memset(&pk, 0, sizeof pk), memset(&fk, 0, sizeof fk);
    const void *key;
    uint32_t size;
    if (vertex) {
        GfxShaderIo fin[32];
        s.vs = sh;
        pk.kind = LIB_PR, pk.vs = sh, pk.clamp = k.clamp, pk.poly_mode = k.poly_mode, pk.minus_w = k.minus_w;
        pk.missing = vs_union_peek(sh, fin);
        for (int i = 0; i < 32; i++)
            if (pk.missing >> i & 1) pk.fin[i] = fin[i];
        key = &pk, size = sizeof pk;
    } else {
        s.fs = sh;
        fk.kind = LIB_FS, fk.fs = sh, fk.samples = k.samples;
        key = &fk, size = sizeof fk;
    }
    uint64_t h = key_hash(key, size);
    Bindings B = {0}, F = {0};
    VkPipelineLayout lay = VK_NULL_HANDLE;
    lb_lock();
    int have = keep && lib_find(h, key, size) != NULL;
    if (!have && add_stage(vertex ? &B : &F, sh, 0)) {
        Layout *l = layout_pair(&B, &F);
        if (l) lay = half_layout(l, vertex ? 0 : 1);
    }
    lb_unlock();
    if (have || !lay) {
        lb_count(stat, have ? 1 : 2, 0);
        return;
    }
    double t0 = now_ms();
    VkPipeline pipe = lib_create(kind, &s, &k, lay, key);
    double ms = now_ms() - t0;
    if (!keep) {
        if (pipe) vkDestroyPipeline(P.device, pipe, NULL);
        lb_count(stat, pipe ? 3 : 2, ms);
        return;
    }
    lb_lock();
    have = lib_find(h, key, size) != NULL;
    VkPipeline got = lib_put(h, key, size, pipe);
    if (!have && pipe) {
        Lib *b = lib_find(h, key, size);
        if (b) b->pre = 1;
    }
    lb_unlock();
    lb_count(stat, !pipe ? 2 : have || got != pipe ? 1 : 0, ms);
}

// A vertex or fragment variant with the graphics pipeline library off: no stage library to build ahead.
static void lb_skip_lib(void) {
    plat_mutex_lock(&LB.stat);
    LB.nolib++;
    plat_mutex_unlock(&LB.stat);
}

static void lb_report(const char *how) {
    float mem_used, mem_total, mem_proc;
    plat_mem_info(&mem_used, &mem_total, &mem_proc);
    plat_mutex_lock_shared(&LB.stat);
    rt_log("vk_pipeline: stage library prebuild %s: %llu of %zu variants in %.0f ms; kept: vertex %llu built (avg %.1f ms), "
           "%llu there; fragment %llu built (avg %.1f ms), %llu there; compute %llu built (avg %.1f ms), %llu there; driver "
           "cache only: vertex %llu (avg %.1f ms), fragment %llu (avg %.1f ms), compute %llu (avg %.1f ms); %llu failed, %llu not in the shader cache, "
           "%llu vertex/fragment skipped (graphics pipeline library off); process working set %.0f MB", how, (unsigned long long)LB.done, LB.n,
           now_ms() - LB.t0, (unsigned long long)LB.built[0], LB.built[0] ? LB.ms[0] / LB.built[0] : 0.0,
           (unsigned long long)LB.have[0], (unsigned long long)LB.built[1], LB.built[1] ? LB.ms[1] / LB.built[1] : 0.0,
           (unsigned long long)LB.have[1], (unsigned long long)LB.built[2], LB.built[2] ? LB.ms[2] / LB.built[2] : 0.0,
           (unsigned long long)LB.have[2], (unsigned long long)LB.warmed[0], LB.warmed[0] ? LB.warm_ms[0] / LB.warmed[0] : 0.0,
           (unsigned long long)LB.warmed[1], LB.warmed[1] ? LB.warm_ms[1] / LB.warmed[1] : 0.0,
           (unsigned long long)LB.warmed[2], LB.warmed[2] ? LB.warm_ms[2] / LB.warmed[2] : 0.0,
           (unsigned long long)(LB.fail[0] + LB.fail[1] + LB.fail[2]),
           (unsigned long long)LB.noshader, (unsigned long long)LB.nolib, (double)mem_proc);
    plat_mutex_unlock_shared(&LB.stat);
}

// Boot: compute pipelines and kept libraries, all entered for the process.
static void lb_worker(void *arg) {
    (void)arg;
    if (LB.idle) plat_thread_priority(PLAT_PRIO_BELOW_NORMAL);
    for (;;) {
        size_t i = (size_t)plat_inc64(&LB.next) - 1;
        if (i >= LB.n || LB.stop) break;
        if (LB.idle) plat_thread_priority(PLAT_PRIO_NORMAL);   // gfx_shader's cache lock, disk reads
        const GfxShader *sh = gfx_shader_load_input(LB.e[i].iid, 0);
        if (LB.idle) plat_thread_priority(PLAT_PRIO_BELOW_NORMAL);
        if (!sh) {
            plat_mutex_lock(&LB.stat);
            LB.noshader++;
            plat_mutex_unlock(&LB.stat);
        } else if (gfx_shader_stage(sh) == GFX_STAGE_CS) {
            lb_compute(sh);
        } else if (gfx_shader_stage(sh) == GFX_STAGE_VS || gfx_shader_stage(sh) == GFX_STAGE_FS) {
            if (P.gpl) lb_library(sh, gfx_shader_stage(sh) == GFX_STAGE_VS, 1);
            else lb_skip_lib();
        }
        plat_mutex_lock(&LB.stat);
        LB.done++;
        plat_mutex_unlock(&LB.stat);
    }
    if (!plat_dec32(&LB.running)) lb_report(LB.stop ? "stopped" : "done");
    return;
}

// The library state from the key file's records (prewarm); defaults without one.
static void lb_state(const uint32_t pr_hist[16], const uint32_t fs_hist[4]) {
    // state index: clamp | poly (0 fill, 1 line, 2 point -> VkPolygonMode) << 1 | minus_w << 3 (pr); samples log2 (fs)
    uint32_t best = 0, bf = 0;
    for (uint32_t i = 1; i < 16; i++) best = pr_hist[i] > pr_hist[best] ? i : best;
    for (uint32_t i = 1; i < 4; i++) bf = fs_hist[i] > fs_hist[bf] ? i : bf;
    if (!pr_hist[best]) best = game_profile_has(GAME_QUIRK_UE5_CVAR_RES) ? 0 : 8;   // no key file: UE5 clips 0..w, TotK clips -w..w
    LB.clamp = (uint8_t)(best & 1), LB.poly = (uint8_t)(best >> 1 & 3), LB.minus_w = (uint8_t)(best >> 3 & 1);
    LB.samples = (uint8_t)(1u << bf);
}

// Boot: compute shaders of the warm list (recorded and prepared), then the first KEEP recorded graphics variants.
static void lb_start(const uint32_t pr_hist[16], const uint32_t fs_hist[4]) {
    const char *e = cfg_value("TOTK_LIB_PREBUILD"), *ke = cfg_get("TOTK_LIB_PREBUILD_KEEP");
    const char *te = cfg_get("TOTK_LIB_PREBUILD_THREADS");   // no fixed default: a quarter of the CPUs when unset
    if (!A.on || !cfg_bool("TOTK_LIB_PREBUILD")) return;
    GfxWarmEnt *all = NULL;
    size_t total = gfx_shader_warm_list(&all), n = 0, n_cs = 0, n_cs_all = 0;
    for (size_t i = 0; i < total; i++)
        if (all[i].stage == GFX_STAGE_CS) n_cs_all++;
    // On UE5-scale shader libraries (thousands of offline-prepared compute shaders), prebuilding every unused compute
    // pipeline at boot spends 20+ seconds and 5+ GiB of RAM competing with live gameplay. Prebuild recorded (prio == 0)
    // compute shaders unconditionally, and include speculative offline-prepared compute shaders only on compact sets.
    int cs_recorded_only = n_cs_all > 512;
    LB.keep_n = ke && *ke ? atoi(ke) : 0;
    LB.e = malloc((total + 1) * sizeof *LB.e);
    for (size_t i = 0; LB.e && i < total; i++)
        if (all[i].stage == GFX_STAGE_CS && (!cs_recorded_only || all[i].prio == 0)) LB.e[n++] = all[i];
    n_cs = n;
    for (size_t i = 0; LB.e && i < total && (int32_t)(n - n_cs) < LB.keep_n; i++)
        if (all[i].stage != GFX_STAGE_CS && all[i].prio == 0) LB.e[n++] = all[i];
    free(all);
    if (atoi(e) > 1 && (size_t)atoi(e) < n) n = (size_t)atoi(e);   // a count above 1 caps the list; 1 is plain on
    if (!n) {
        free(LB.e), LB.e = NULL;
        return;
    }
    LB.n = n;
    lb_state(pr_hist, fs_hist);
    int cpus = (int)plat_cpu_usable();
    // When only a compact recorded set of compute pipelines is queued (<= 512, typical on UE5 titles where
    // ~100-300 compute shaders are used in play), build them synchronously across all cores at normal priority
    // right here (~20-50 ms) instead of racing frames 1-60 on idle-priority threads (eliminates replay-thread stalls).
    int sync_cs = game_profile_has(GAME_QUIRK_UE5_CVAR_RES) && (n == n_cs && n_cs <= 512);
    LB.idle = !sync_cs;
    int t = te && *te ? atoi(te) : (sync_cs ? cpus : cpus / 4);
    t = t < 1 ? 1 : t > LB_MAX_THREADS ? LB_MAX_THREADS : t;
    if ((size_t)t > n) t = (int)n;
    LB.t0 = now_ms();
    LB.running = t;
    int started = 0;
    for (int i = 0; i < t; i++)
        if ((LB.th[started] = plat_thread_new(lb_worker, NULL, "lib prebuild"))) started++;
    plat_add32(&LB.running, started - t);
    LB.threads = started;
    if (sync_cs) {
        if (!started) {
            LB.running = 1;
            lb_worker(NULL);
        } else {
            for (int i = 0; i < started; i++)
                if (LB.th[i]) plat_thread_join(LB.th[i]), LB.th[i] = NULL;
            LB.threads = 0;
        }
        free(LB.e), LB.e = NULL;
    } else {
        rt_log("vk_pipeline: stage library prebuild: %zu compute pipelines and %zu recorded variants' libraries "
               "(TOTK_LIB_PREBUILD_KEEP %d) on %d idle-priority threads; library state clamp %u, polygon mode %u, depth "
               "-w..w %u, samples %u", n_cs < n ? n_cs : n, n > n_cs ? n - n_cs : 0, LB.keep_n, started, LB.clamp, LB.poly,
               LB.minus_w, LB.samples);
    }
}

static void lb_stop(void) {
    plat_xchg32(&LB.stop, 1);
    for (int i = 0; i < LB.threads; i++)
        if (LB.th[i]) plat_thread_join(LB.th[i]), LB.th[i] = NULL;
    LB.threads = 0;
}

// Preparation: one prepared variant at a time into the driver's disk cache (private shader copy, nothing kept).
static void lb_warm_worker(void *arg) {
    (void)arg;
    for (;;) {
        size_t i = (size_t)plat_inc64(&LB.next) - 1;
        if (i >= LB.n) return;
        int owned = 0;
        const GfxShader *sh = gfx_shader_load_private(LB.e[i].iid, &owned);
        int st = sh ? gfx_shader_stage(sh) : -1;
        if (!sh) {
            plat_mutex_lock(&LB.stat);
            LB.noshader++;
            plat_mutex_unlock(&LB.stat);
        } else if (st == GFX_STAGE_CS) {
            Bindings B = {0};
            const char *why = NULL;
            lb_lock();
            Layout *l = compute_layout(sh, &B, &why);
            lb_unlock();
            double t0 = now_ms();
            VkPipeline pipe = l ? compute_create(sh, l) : VK_NULL_HANDLE;
            if (pipe) vkDestroyPipeline(P.device, pipe, NULL);
            lb_count(2, pipe ? 3 : 2, now_ms() - t0);
        } else if (st == GFX_STAGE_VS || st == GFX_STAGE_FS) {
            if (P.gpl) lb_library(sh, st == GFX_STAGE_VS, 0);
            else lb_skip_lib();
        }
        if (owned) gfx_shader_release_private(sh);
        plat_mutex_lock(&LB.stat);
        uint64_t d = ++LB.done;
        plat_mutex_unlock(&LB.stat);
        if (d % 50 == 0 || d == LB.n) {
            lb_report("preparation progress");
            fflush(stdout);
        }
    }
}

// Preparation: every variant of <dir>/shader-prepared.bin on every core at normal priority.
static void lb_warm_prepared(const char *dir) {
    char path[PLAT_PATH_MAX * 2 + 32];
    snprintf(path, sizeof path, "%s/shader-prepared.bin", dir);
    uint64_t size = 0;
    uint8_t *f = plat_file_read(path, &size);
    size_t n = f && size >= 16 ? (size_t)(size - 16) / 36 : 0;
    LB.e = n ? calloc(n, sizeof *LB.e) : NULL;
    for (size_t i = 0; LB.e && i < n; i++)
        memcpy(LB.e[i].iid, f + 16 + 36 * i + 4, 32), LB.e[i].stage = f[16 + 36 * i], LB.e[i].prio = f[16 + 36 * i + 1];
    free(f);
    if (!LB.e) return;
    LB.n = n, LB.idle = 0, LB.t0 = now_ms();
    static const uint32_t no_pr[16], no_fs[4];
    lb_state(no_pr, no_fs);
    int cpus = (int)plat_cpu_usable(), k = 0;
    PlatThread *t[64];
    for (int i = 0; i < cpus && i < 64; i++)
        if ((t[k] = plat_thread_new(lb_warm_worker, NULL, "lib warm"))) k++;
    if (!k) lb_warm_worker(NULL);
    for (int i = 0; i < k; i++) plat_thread_join(t[i]);
    lb_report("preparation done");
    // with gpl off only compute variants are built: say so, rather than count the skipped ones as built
    if (LB.nolib)
        printf("prepare-shaders: %zu variants on %d threads in %.0f ms, %llu vertex/fragment variants skipped (graphics "
               "pipeline library off, they build at their first draw)\n", n, k, now_ms() - LB.t0, (unsigned long long)LB.nolib);
    else
        printf("prepare-shaders: %zu variants built into the driver cache on %d threads in %.0f ms\n", n, k, now_ms() - LB.t0);
    free(LB.e), LB.e = NULL, LB.n = 0, LB.next = 0, LB.done = 0;
}

// totk.exe --prepare-shaders (tools/prepare_shaders.py): the device sets the translator's host answers (they are in every
// cache key), the seed next to totk.exe is translated on every core, then every prepared variant's stage library or
// compute pipeline is built once into the driver's disk cache (lb_warm_prepared). No game runs.
int vk_pipeline_prepare_shaders(void) {
    if (!ensure_init()) {
        fprintf(stderr, "prepare-shaders: no Vulkan device\n");
        return 1;
    }
    char dir[PLAT_PATH_MAX * 2];
    snprintf(dir, sizeof dir, "%s", P.cache_path);
    char *cut = plat_last_sep(dir);
    if (!cut) return 1;
    *cut = 0;
    int cpus = (int)plat_cpu_usable();
    const char *pe = cfg_get("TOTK_PREWARM_XLATE");   // default clamp(cpus, 2, 24) when unset
    int def_procs = cpus < 2 ? 2 : cpus > 24 ? 24 : cpus;
    int procs = pe && *pe ? atoi(pe) : def_procs;
    int rc = gfx_shader_prepare_seed(dir, cpus, procs < 1 ? 1 : procs);
    const char *warm = cfg_get("TOTK_PREPARE_WARM_DRIVER");
    int do_warm = !(warm && !strcmp(warm, "0"));
    if (!rc && do_warm) lb_warm_prepared(dir);
    return rc;
}

// totk.exe --warm-shaders: every variant of shader-prepared.bin built into the driver's disk cache again from the shader
// cache, without translating the seed. The AMD cache is keyed to the exe path (a relink keeps it: 29,587 variants in
// 1.8 s) and holds a limited amount: preparing another build dir evicted this one's libraries, and a library a draw
// needed then took 40-220 ms in play instead of 0.2 ms. Seconds when the libraries are still there.
int vk_pipeline_warm_shaders(void) {
    if (!ensure_init()) {
        fprintf(stderr, "warm-shaders: no Vulkan device\n");
        return 1;
    }
    char dir[PLAT_PATH_MAX * 2];
    snprintf(dir, sizeof dir, "%s", P.cache_path);
    char *cut = plat_last_sep(dir);
    if (!cut) return 1;
    *cut = 0;
    char prp[PLAT_PATH_MAX * 2 + 32];
    snprintf(prp, sizeof prp, "%s/shader-prepared.bin", dir);
    if (!plat_file_exists(prp)) {
        // Prepare shaders into cache if prepared bundle is not present
        return vk_pipeline_prepare_shaders();
    }
    lb_warm_prepared(dir);
    return 0;
}

int vk_pipeline_print_shader_host(void) {
    if (!ensure_init()) {
        fprintf(stderr, "print-shader-host: no Vulkan device\n");
        return 1;
    }
    gfx_shader_print_host();
    return 0;
}

// ---- dynamic state

void vk_pipeline_set_dynamic(VkCommandBuffer cb, const VkPipeState *s) {
    if (!ensure_init()) return;
    const poly_st *pl = &s->poly;
    const ds_st *d = &s->ds;
    // The front face maps unchanged: TOTK sets the upper-left window origin, and the y-flipped viewport (y_flip) puts
    // NDC +y at row 0 as NVN does, so the framebuffer winding Vulkan tests is the one NVN tests (MacNativeGames passes
    // it to Metal unchanged; LAS Recomp exec.c mirrors it only for the lower-left origin).
    int front_cw = pl->front == NVN_FRONT_FACE_CW;
    vkCmdSetCullMode(cb, (VkCullModeFlags)(pl->cull & 3));   // NVN_FACE_* has VkCullModeFlagBits' values
    vkCmdSetFrontFace(cb, front_cw ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE);
    vkCmdSetPrimitiveTopology(cb, (s->tcs || s->tes) ? VK_PRIMITIVE_TOPOLOGY_PATCH_LIST : vk_pipeline_topology(s->prim));
    vkCmdSetDepthTestEnable(cb, d->dt);
    vkCmdSetDepthWriteEnable(cb, d->dw);
    vkCmdSetDepthCompareOp(cb, compare_op(d->df));
    vkCmdSetStencilTestEnable(cb, d->st);
    vkCmdSetStencilOp(cb, VK_STENCIL_FACE_FRONT_BIT, stencil_op(d->fail_f), stencil_op(d->zpass_f), stencil_op(d->zfail_f),
                      compare_op(d->sf_f));
    vkCmdSetStencilOp(cb, VK_STENCIL_FACE_BACK_BIT, stencil_op(d->fail_b), stencil_op(d->zpass_b), stencil_op(d->zfail_b),
                      compare_op(d->sf_b));
    // NVN_POLYGON_OFFSET_ENABLE_* bit of the polygon mode in use: point 1, line 2, fill 4
    unsigned mode = pl->mode <= NVN_POLYGON_MODE_FILL ? pl->mode : NVN_POLYGON_MODE_FILL;
    vkCmdSetDepthBiasEnable(cb, (pl->offset_en >> mode & 1) != 0);
    vkCmdSetRasterizerDiscardEnable(cb, s->raster_discard != 0);
    vkCmdSetPrimitiveRestartEnable(cb, s->prim_restart != 0);
    if (P.dyn_vi && s->vs) {
        VtxInput v;
        vertex_input(s, &v);
        rec_vertex_input(P.set_vi, cb, v.n_bind, v.b, v.n_attr, v.a);
    }
    if (P.dyn_clamp) rec_bool(P.set_clamp, cb, s->depth_clamp != 0);
    if (P.dyn_poly) rec_polygon_mode(P.set_poly, cb, polygon_mode(pl->mode));
    if (P.dyn_a2c) rec_bool((PFN_vkCmdSetDepthClampEnableEXT)P.set_a2c, cb, s->ms.a2c != 0);   // the same signature
    int n = target_count(s);
    if (!n) return;
    VkBool32 en[8];
    VkColorBlendEquationEXT eq[8];
    VkColorComponentFlags wm[8];
    for (int i = 0; i < n; i++) {
        const blend_st *b = &s->blend[i];
        en[i] = (s->color.blend_en >> i & 1) && blendable(target_format(s->color_fmt[i], NULL, NULL));
        eq[i] = (VkColorBlendEquationEXT){blend_factor(b->src_rgb), blend_factor(b->dst_rgb), blend_op(b->eq_rgb),
                                          blend_factor(b->src_a), blend_factor(b->dst_a), blend_op(b->eq_a)};
        wm[i] = target_wmask(s, i);
    }
    if (P.dyn_blend_en) rec_blend_enable(P.set_blend_en, cb, 0, (uint32_t)n, en);
    if (P.dyn_blend_eq) rec_blend_equation(P.set_blend_eq, cb, 0, (uint32_t)n, eq);
    if (P.dyn_wmask) rec_write_mask(P.set_wmask, cb, 0, (uint32_t)n, wm);
}

// ---- statistics, persistence, teardown

void vk_pipeline_stats(VkPipeStats *s) {
    plat_mutex_lock_shared(&P.lock);
    *s = P.stats;
    plat_mutex_unlock_shared(&P.lock);
}

static PlatMutex save_lock = PLAT_MUTEX_INIT;   // one cache save at a time; shutdown takes it to destroy the cache

void vk_pipeline_save(void) {
    if (P.ready) keys_flush();
    if (P.ready && P.gpl) {
        rt_log("vk_pipeline: gpl: %llu fast links (%llu by workers; avg %.2f ms, max %.2f ms, %llu failed), %llu draws "
               "lookups found shader libraries missing (left to a worker), %llu optimised pipelines swapped in (%llu queued "
               "low after their fast link), %llu drawing-thread links over 5 ms; %llu waiting draws built their libraries "
               "(avg %.2f ms, max %.2f ms)",
               (unsigned long long)P.g.links, (unsigned long long)P.g.wlinks, P.g.links ? P.g.link_ms / P.g.links : 0.0,
               P.g.link_max, (unsigned long long)P.g.link_fail, (unsigned long long)P.g.defer,
               (unsigned long long)P.g.swaps, (unsigned long long)P.g.requeued, (unsigned long long)P.g.slow,
               (unsigned long long)P.g.dlinks, P.g.dlinks ? P.g.dlink_ms / P.g.dlinks : 0.0, P.g.dlink_max);
        if (U.waits || U.queued)
            rt_log("vk_pipeline: gpl: library jobs for waiting draws: %llu queued, %llu built by a worker, %llu by the "
                   "thread that needed them (no worker free), %llu waits ended at their limit",
                   (unsigned long long)U.queued, (unsigned long long)U.by_worker, (unsigned long long)U.stolen,
                   (unsigned long long)U.timeouts);
        static const char *const kn[4] = {"vertex input", "pre-rasterization", "fragment shader", "fragment output"};
        for (int i = 0; i < 4; i++)
            rt_log("vk_pipeline: gpl: %s libraries %llu (avg %.2f ms, max %.2f ms)", kn[i], (unsigned long long)P.g.lib_n[i],
                   P.g.lib_n[i] ? P.g.lib_ms[i] / P.g.lib_n[i] : 0.0, P.g.lib_max[i]);
        if (LB.n)
            rt_log("vk_pipeline: gpl: prebuilt libraries a draw used: pre-rasterization %llu, fragment shader %llu; "
                   "compute pipelines built on the replay thread %llu", (unsigned long long)P.g.pre_used[LIB_PR],
                   (unsigned long long)P.g.pre_used[LIB_FS], (unsigned long long)LB.cs_draw);
    }
    gfx_shader_record_flush(1);
    if (!P.ready || !P.cache || !P.cache_path[0] || P.skip_cache_save) return;
    // Hold cache_rw exclusively only during vkGetPipelineCacheData (copy to memory) so pipeline workers never race
    // driver cache serialization (e.g. Intel Arc igvk64.dll), then release before writing to disk.
    plat_mutex_lock(&save_lock);
    plat_mutex_lock(&cache_rw);
    size_t size = 0;
    void *data = NULL;
    int got = 0;
    if (P.cache && vkGetPipelineCacheData(P.device, P.cache, &size, NULL) == VK_SUCCESS && size && (data = malloc(size)) &&
        vkGetPipelineCacheData(P.device, P.cache, &size, data) == VK_SUCCESS) {
        got = 1;
    }
    plat_mutex_unlock(&cache_rw);
    if (got && !plat_file_write_atomic(P.cache_path, data, size))
        rt_log("vk_pipeline: cannot write %s", P.cache_path);
    free(data);
    plat_mutex_unlock(&save_lock);
}

// The game never shuts the device down (boot.c and the window end the process), so the cache is saved while it
// runs. New pipeline keys are appended every 2 s (no driver cache lock); full VkPipelineCache serialization
// (35-55 ms driver cache lock) runs with a 10 s cooldown while the F1 menu is open, or outside menus only when
// >= 64 new pipelines were built and >= 120 s elapsed (plus unconditionally on exit).
static void autosave_once(void) {
    static uint64_t last_n, last_ms, last_keys;
    if (!P.ready) return;
    uint64_t now = plat_now_ms();
    if (!last_ms) last_ms = now;
    if (*(volatile uint32_t *)&K.pend_n && now - last_keys >= 2000) last_keys = now, keys_flush();
    gfx_shader_record_flush(0);
    VkPipeStats s;
    vk_pipeline_stats(&s);
    uint64_t cur = s.graphics + s.compute;
    if (cur == last_n) return;
    if (menu_is_open()) {
        if (now - last_ms < 10000) return;
    } else {
        if (cur - last_n < 64 || now - last_ms < 120000) return;
    }
    last_n = cur, last_ms = now;
    vk_pipeline_save();
}

// On its own thread: the save (vkGetPipelineCacheData and the file write, about 60 ms) and the key appends (a flush to
// the disk each) ran on the present thread, and the render thread waited for it to take the next frame.
static void autosave_main(void *arg) {
    (void)arg;
    plat_thread_priority(PLAT_PRIO_BELOW_NORMAL);
    for (;;) {
        plat_sleep_ms(500);
        autosave_once();
    }
}

void vk_pipeline_autosave(void) {
    static int32_t started;
    if (!P.ready || plat_xchg32(&started, 1)) return;
    if (!plat_thread_spawn(autosave_main, NULL, "pipe autosave", 0))
        rt_log("vk_pipeline: cannot start the autosave thread; the cache is saved at exit only");
}

void vk_pipeline_shutdown(void) {
    if (!P.ready) return;
    lb_stop();
    workers_drain();   // jobs point at layouts and Pipe entries freed below
    vk_pipeline_save();
    plat_mutex_lock(&P.lock);
    vkDeviceWaitIdle(P.device);
    for (int i = 0; i < PIPE_BUCKETS; i++) {
        for (Pipe *p = pipes[i], *n; p; p = n) {
            n = p->next;
            if (p->info.pipeline) vkDestroyPipeline(P.device, p->info.pipeline, NULL);
            if (p->fast && p->fast != p->info.pipeline) vkDestroyPipeline(P.device, p->fast, NULL);
            free(p->bindings), free(p);
        }
        pipes[i] = NULL;
    }
    libs_destroy();
    for (int i = 0; i < LAYOUT_BUCKETS; i++) {
        for (Layout *l = layouts[i], *n; l; l = n) {
            n = l->next;
            for (int k = 0; k < 2; k++)
                if (l->tpl[k]) P.tpl_destroy(P.device, l->tpl[k], NULL);
            vkDestroyPipelineLayout(P.device, l->layout, NULL);
            for (int h = 0; h < 2; h++)
                if (l->half[h]) vkDestroyPipelineLayout(P.device, l->half[h], NULL);
            vkDestroyDescriptorSetLayout(P.device, l->set, NULL);
            if (l->set1) vkDestroyDescriptorSetLayout(P.device, l->set1, NULL);
            free(l);
        }
        layouts[i] = NULL;
    }
    plat_mutex_lock(&save_lock);   // not while the autosave thread copies it
    plat_mutex_lock(&cache_rw);
    if (P.cache) vkDestroyPipelineCache(P.device, P.cache, NULL);
    P.cache = VK_NULL_HANDLE;
    plat_mutex_unlock(&cache_rw);
    plat_mutex_unlock(&save_lock);
    memset(&P.stats, 0, sizeof P.stats);
    plat_xchg32(&P.ready, 0);
    plat_mutex_unlock(&P.lock);
}

// ---- self-test: census shaders (probe_census_dir, tools/shader_census.py) through gfx_shader_get into pipelines.
// Graphics pairs are a fragment shader and a vertex shader of the same source file, spread over the census; compute
// shaders are spread the same way. Every pipeline is built twice (the second call must hit the cache) and the
// dynamic state of the first graphics pipeline is recorded into a throwaway command buffer.

typedef struct { const char *key, *c1, *src; size_t c1_len, src_len; int stage; uint32_t local[3]; } CensusEntry;

static const char *st_field(const char *from, const char *to, const char *name, size_t *len) {
    char pat[32];
    snprintf(pat, sizeof pat, "\"%s\": \"", name);
    const char *p = strstr(from, pat);
    if (!p || p >= to) return NULL;
    p += strlen(pat);
    const char *e = memchr(p, '"', (size_t)(to - p));
    if (!e) return NULL;
    *len = (size_t)(e - p);
    return p;
}

static int census_cmp(const void *x, const void *y) {
    const CensusEntry *a = x, *b = y;
    size_t n = a->src_len < b->src_len ? a->src_len : b->src_len;
    int c = memcmp(a->src, b->src, n);
    if (c) return c;
    if (a->src_len != b->src_len) return a->src_len < b->src_len ? -1 : 1;
    return a->stage - b->stage;
}

static char *census_read(const char *root, size_t *size) {
    char path[PLAT_PATH_MAX * 2 + 64];
    snprintf(path, sizeof path, "%s/jobs.json", root);
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)n + 1);
    if (b && fread(b, 1, (size_t)n, f) != (size_t)n) free(b), b = NULL;
    fclose(f);
    if (b) b[n] = 0, *size = (size_t)n;
    return b;
}

static int census_parse(const char *jobs, CensusEntry *out, int max) {
    int n = 0;
    for (const char *p = jobs; n < max && (p = strstr(p, "\"job\": {")); p += 8) {
        const char *end = strstr(p, "\"origin\": ");
        if (!end) break;
        size_t kl, sl, cl, rl;
        const char *k = st_field(p, end, "key", &kl), *s = st_field(p, end, "stage", &sl), *c = st_field(p, end, "c1", &cl),
                   *r = st_field(p, end, "source", &rl);
        if (!k || !s || !c || !r || kl != 64) continue;
        CensusEntry *e = &out[n++];
        e->key = k, e->c1 = c, e->c1_len = cl / 2, e->src = r, e->src_len = rl;
        e->stage = !strncmp(s, "vs", sl) ? GFX_STAGE_VS : !strncmp(s, "ps", sl) ? GFX_STAGE_FS : GFX_STAGE_CS;
        e->local[0] = e->local[1] = e->local[2] = 1;
        const char *l = strstr(p, "\"local\": [");
        if (l && l < end) {
            l += 10;
            for (int i = 0; i < 3; i++) {
                while (*l == ' ' || *l == '\n' || *l == '\r' || *l == ',') l++;
                e->local[i] = (uint32_t)strtoul(l, (char **)&l, 10);
            }
        }
    }
    return n;
}

static int hexv(char c) { return c <= '9' ? c - '0' : (c | 32) - 'a' + 10; }

// The program the game would hand NVN for a census entry, translated with default answers (as gfx_shader_probe.c).
static const GfxShader *census_shader(const char *root, const CensusEntry *e) {
    char path[PLAT_PATH_MAX * 2 + 128];
    static uint8_t c1[8192];
    uint8_t control[0x880] = {0};
    if (e->c1_len > sizeof c1) return NULL;
    for (size_t b = 0; b < e->c1_len; b++) c1[b] = (uint8_t)(hexv(e->c1[b * 2]) << 4 | hexv(e->c1[b * 2 + 1]));
    snprintf(path, sizeof path, "%s/code/%.64s.code", root, e->key);
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long body = ftell(f);
    fseek(f, 0, SEEK_SET);
    size_t skip = e->stage == GFX_STAGE_CS ? 0 : 0x30, total = skip + (size_t)body;
    uint8_t *code = calloc(1, total);
    int ok = code && fread(code + skip, 1, (size_t)body, f) == (size_t)body;
    fclose(f);
    if (!ok) return free(code), NULL;
    uint32_t c1_off = (uint32_t)(total - e->c1_len), length = (uint32_t)total;
    memcpy(control + 0x700, &c1_off, 4), memcpy(control + 0x704, &length, 4);
    GfxShaderAnswers a = {0};
    if (e->stage == GFX_STAGE_CS) for (int k = 0; k < 3; k++) a.local[k] = (uint16_t)e->local[k];
    const GfxShader *s = gfx_shader_get(e->stage, control, code, total, c1, &a);
    free(code);
    return s;
}

// A state for a census pair: one target per fragment output (RGBA8 of the output's type), D32S8 depth with the test on,
// alpha blending on target 0, one RGBA32 attribute per vertex input, interleaved in stream 0.
static void selftest_state(VkPipeState *s, const GfxShader *vs, const GfxShader *fs) {
    vk_pipe_state_defaults(s);
    s->vs = vs, s->fs = fs;
    GfxShaderIo io[32];
    uint32_t outs = gfx_shader_outputs(fs, io);
    for (int i = 0; i < 8; i++)
        if (outs >> i & 1)
            s->color_fmt[i] = io[i].type == GFX_TYPE_UINT ? NVN_FORMAT_RGBA8UI : io[i].type == GFX_TYPE_SINT ? NVN_FORMAT_RGBA8I
                                                                                                            : NVN_FORMAT_RGBA8;
    s->depth_fmt = NVN_FORMAT_DEPTH32F_STENCIL8;
    s->ds.dt = 1;
    s->color.blend_en = 1;
    s->blend[0].src_rgb = NVN_BLEND_FUNC_SRC_ALPHA, s->blend[0].dst_rgb = NVN_BLEND_FUNC_ONE_MINUS_SRC_ALPHA;
    s->poly.cull = NVN_FACE_BACK;
    uint32_t ins = gfx_shader_inputs(vs, io), off = 0;
    for (int l = 0; l < 16; l++)
        if (ins >> l & 1) {
            va_st a = {io[l].type == GFX_TYPE_UINT ? NVN_FORMAT_RGBA32UI : io[l].type == GFX_TYPE_SINT ? NVN_FORMAT_RGBA32I
                                                                                                      : NVN_FORMAT_RGBA32F,
                       off, 0};
            memcpy(&s->vattr[l], &a, sizeof a);
            off += 16;
        }
    s->vstream[0].stride = off ? off : 16;
}

// Records the dynamic state of a pipeline into a command buffer that is never submitted (validation checks the calls).
static int selftest_record(const VkPipeState *s, VkPipeline pipe) {
    VkCtx *c = vk_ctx();
    VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = c->gfx_family};
    VkCommandPool pool;
    if (vkCreateCommandPool(c->device, &pi, NULL, &pool) != VK_SUCCESS) return 0;
    VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool,
                                      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkCommandBuffer cb;
    int ok = vkAllocateCommandBuffers(c->device, &ai, &cb) == VK_SUCCESS;
    if (ok) {
        VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                       .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        vkBeginCommandBuffer(cb, &bi);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vk_pipeline_set_dynamic(cb, s);
        ok = vkEndCommandBuffer(cb) == VK_SUCCESS;
    }
    vkDestroyCommandPool(c->device, pool, NULL);
    return ok;
}

int vk_pipeline_selftest(void) {
    enum { MAXN = 20000, WANT_PAIRS = 64, WANT_CS = 16 };
    char root[PLAT_PATH_MAX * 2];
    if (!vk_init() || !ensure_init()) { printf("vk_pipeline selftest: FAILED: no Vulkan device\n"); return 1; }
    if (!probe_census_dir(root, sizeof root)) {   // the census folder, build/<version>/shaders
        printf("vk_pipeline selftest: FAILED: no build/v%d/shaders/jobs.json above the exe\n", rt_game_version);
        return 1;
    }
    size_t size;
    char *jobs = census_read(root, &size);
    CensusEntry *e = malloc(sizeof *e * MAXN);
    int n = jobs && e ? census_parse(jobs, e, MAXN) : 0;
    if (!n) { printf("vk_pipeline selftest: FAILED: no census entries\n"); free(jobs), free(e); return 1; }
    qsort(e, (size_t)n, sizeof *e, census_cmp);
    long err0 = vk_validation_errors_total();
    VkPipeStats st0;
    vk_pipeline_stats(&st0);

    // candidate pairs: each fragment shader of a source file with one of the file's vertex shaders (round robin)
    int (*pairs)[2] = malloc(sizeof *pairs * (size_t)n), np = 0, *cs = malloc(sizeof *cs * (size_t)n), nc = 0;
    for (int i = 0; i < n;) {
        int j = i, v0 = -1, nv = 0, nf = 0;
        for (; j < n && e[j].src_len == e[i].src_len && !memcmp(e[j].src, e[i].src, e[i].src_len); j++) {
            if (e[j].stage == GFX_STAGE_VS && v0 < 0) v0 = j;   // sorted by stage within a file: vertex shaders first
            nv += e[j].stage == GFX_STAGE_VS;
            if (e[j].stage == GFX_STAGE_CS) cs[nc++] = j;
        }
        for (int k = i; k < j && nv; k++)
            if (e[k].stage == GFX_STAGE_FS) pairs[np][0] = v0 + nf++ % nv, pairs[np][1] = k, np++;
        i = j;
    }
    int tried = 0, built = 0, cached = 1, shader_fail = 0, ctried = 0, cbuilt = 0, recorded = 0, varying_fix = 0;
    for (int t = 0; t < WANT_PAIRS && t < np; t++) {
        const int *pr = pairs[(long long)t * np / (np < WANT_PAIRS ? np : WANT_PAIRS)];
        tried++;
        const GfxShader *vs = census_shader(root, &e[pr[0]]), *fs = census_shader(root, &e[pr[1]]);
        if (!vs || !fs) { shader_fail++; continue; }
        if (gfx_shader_inputs(fs, NULL) & ~gfx_shader_outputs(vs, NULL)) varying_fix++;
        VkPipeState s;
        selftest_state(&s, vs, fs);
        GfxShaderAnswers fa = {0};
        vk_pipeline_answers(&s, NULL, &fa);
        const VkPipeInfo *info;
        VkPipeline p = vk_pipeline_graphics(&s, &info);
        if (!p) continue;
        built++;
        const VkPipeInfo *again;
        if (vk_pipeline_graphics(&s, &again) != p || again != info) cached = 0;
        if (!recorded) recorded = selftest_record(&s, p);
    }
    for (int t = 0; t < WANT_CS && t < nc; t++) {
        const CensusEntry *c = &e[cs[(long long)t * nc / (nc < WANT_CS ? nc : WANT_CS)]];
        ctried++;
        const GfxShader *s = census_shader(root, c);
        if (!s) { shader_fail++; continue; }
        const VkPipeInfo *info;
        VkPipeline p = vk_pipeline_compute(s, &info);
        if (!p) continue;
        cbuilt++;
        const VkPipeInfo *again;
        if (vk_pipeline_compute(s, &again) != p || again != info) cached = 0;
    }
    vk_pipeline_save();
    VkPipeStats st;
    vk_pipeline_stats(&st);
    long errors = vk_validation_errors_total() - err0;
    printf("vk_pipeline selftest: graphics %d/%d census pairs (%d needed vertex outputs added), compute %d/%d, "
           "%d shaders failed to translate; layouts %llu (%llu push); cache hits %llu; dynamic state recorded %d; "
           "validation errors %ld\n",
           built, tried, varying_fix, cbuilt, ctried, shader_fail, (unsigned long long)(st.layouts - st0.layouts),
           (unsigned long long)(st.push_layouts - st0.push_layouts), (unsigned long long)(st.hits - st0.hits), recorded,
           errors);
    free(pairs), free(cs), free(e), free(jobs);
    int ok = built > 0 && cbuilt > 0 && cached && recorded && errors == 0;
    printf("vk_pipeline selftest: %s\n", ok ? "passed" : "FAILED");
    return ok ? 0 : 1;
}
