// SteelTemple Native Pure-Vulkan Frame Warp (Reflex 2-style late camera reprojection, zero external DLLs).
// Runs a lightweight compute pass (~0.09 ms at 4K) right before presentation (before ImGui menu overlay so menus
// stay pixel-locked): samples the latest controller/mouse camera state right before GPU submission via lock-free
// input_latest_sticks(), computes M = P * R_inv(dyaw, dpitch) * inv(P) in double precision, reprojects the scene
// with IGN blue-noise border inpainting, and blits back to the swapchain image. Works on NVIDIA, AMD, Intel & Deck.
#include "vk_framewarp.h"
#include "vk.h"
#include "framewarp_spv.h"
#include "cfg.h"
#include "hdr.h"
#include "host.h"
#include "input.h"
#include "platform/platform.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int ready;
    VkDevice dev;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
    VkSampler linear;
    VkImage src_img, out_img;
    VmaAllocation src_alloc, out_alloc;
    VkImageView src_view, out_view;
    uint32_t img_w, img_h;
    VkFormat img_fmt;
    VkQueryPool qp;
    unsigned qp_used;
    double ms_sum;
    uint64_t ms_n;
    uint64_t frames;
    uint64_t t_start_ns;
    unsigned cfg_ver;
    int enabled;
    int mode;        // 0=auto, 1=rstick, 2=steer, 3=demo
    int debug_mode;  // 0=off, 1=magenta borders, 2=split Warped|Original
    float strength;  // default 1.0
    float filt_yaw;
    float filt_pitch;
    int logged_start;
} FwState;

static FwState FW;

static void cfg_refresh(void) {
    unsigned v = cfg_version();
    if (FW.cfg_ver == v && v != 0) return;
    FW.cfg_ver = v ? v : 1;
    FW.enabled = cfg_bool("TOTK_FRAMEWARP");
    const char *m = cfg_value("TOTK_FRAMEWARP_MODE");
    if (!m || !*m || !strcmp(m, "auto")) FW.mode = 0;
    else if (!strcmp(m, "rstick") || !strcmp(m, "camera")) FW.mode = 1;
    else if (!strcmp(m, "steer") || !strcmp(m, "move")) FW.mode = 2;
    else if (!strcmp(m, "demo")) FW.mode = 3;
    else FW.mode = 0;
    double st = cfg_double("TOTK_FRAMEWARP_STRENGTH");
    if (st <= 0.0) st = 1.0;
    if (st > 4.0) st = 4.0;
    FW.strength = (float)st;
    const char *dbg = cfg_value("TOTK_FRAMEWARP_DEBUG");
    FW.debug_mode = (dbg && *dbg) ? atoi(dbg) : 0;
    if (FW.debug_mode < 0) FW.debug_mode = 0;
    if (FW.debug_mode > 2) FW.debug_mode = 2;
}

int vk_framewarp_active(void) {
    cfg_refresh();
    return FW.enabled != 0;
}

static void free_images(VkCtx *c) {
    if (!c || !c->device) return;
    if (FW.src_view) { vkDestroyImageView(c->device, FW.src_view, NULL); FW.src_view = VK_NULL_HANDLE; }
    if (FW.out_view) { vkDestroyImageView(c->device, FW.out_view, NULL); FW.out_view = VK_NULL_HANDLE; }
    if (FW.src_img && c->vma) { vmaDestroyImage(c->vma, FW.src_img, FW.src_alloc); FW.src_img = VK_NULL_HANDLE; FW.src_alloc = NULL; }
    if (FW.out_img && c->vma) { vmaDestroyImage(c->vma, FW.out_img, FW.out_alloc); FW.out_img = VK_NULL_HANDLE; FW.out_alloc = NULL; }
    FW.img_w = FW.img_h = 0;
}

static int ensure_images(VkCtx *c, VkFormat fmt, uint32_t w, uint32_t h) {
    if (FW.src_img && FW.out_img && FW.img_w == w && FW.img_h == h && FW.img_fmt == fmt) return 1;
    free_images(c);
    VkImageCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = {w, h, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ci, &ai, &FW.src_img, &FW.src_alloc, NULL) != VK_SUCCESS) return 0;
    ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (vmaCreateImage(c->vma, &ci, &ai, &FW.out_img, &FW.out_alloc, NULL) != VK_SUCCESS) { free_images(c); return 0; }
    VkImageViewCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = FW.src_img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    if (vkCreateImageView(c->device, &vi, NULL, &FW.src_view) != VK_SUCCESS) { free_images(c); return 0; }
    vi.image = FW.out_img;
    if (vkCreateImageView(c->device, &vi, NULL, &FW.out_view) != VK_SUCCESS) { free_images(c); return 0; }
    FW.img_w = w;
    FW.img_h = h;
    FW.img_fmt = fmt;
    return 1;
}

static int fw_init(VkCtx *c) {
    if (FW.ready) return FW.ready > 0;
    FW.dev = c->device;
    FW.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    if (!FW.push) { FW.ready = -1; return 0; }
    VkDescriptorSetLayoutBinding b[2] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };
    VkDescriptorSetLayoutCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
        .bindingCount = 2,
        .pBindings = b,
    };
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 96};
    VkSamplerCreateInfo si = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .maxLod = 0,
    };
    if (vkCreateDescriptorSetLayout(c->device, &dci, NULL, &FW.dsl) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &FW.linear) != VK_SUCCESS) {
        FW.ready = -1;
        return 0;
    }
    VkPipelineLayoutCreateInfo li = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &FW.dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pr,
    };
    VkShaderModuleCreateInfo mi = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof framewarp_spv,
        .pCode = framewarp_spv,
    };
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreatePipelineLayout(c->device, &li, NULL, &FW.layout) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS) {
        FW.ready = -1;
        return 0;
    }
    VkComputePipelineCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
        .layout = FW.layout,
    };
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &FW.pipe);
    vkDestroyShaderModule(c->device, m, NULL);
    if (r != VK_SUCCESS) { FW.ready = -1; return 0; }
    VkQueryPoolCreateInfo qi = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 16,
    };
    if (vkCreateQueryPool(c->device, &qi, NULL, &FW.qp) != VK_SUCCESS) FW.qp = VK_NULL_HANDLE;
    FW.t_start_ns = plat_now_ns();
    FW.ready = 1;
    return 1;
}

static void mat4_mul(const double a[4][4], const double b[4][4], double out[4][4]) {
    double r[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            double s = 0.0;
            for (int k = 0; k < 4; k++) s += a[i][k] * b[k][j];
            r[i][j] = s;
        }
    memcpy(out, r, sizeof r);
}

static void img_bar(VkCommandBuffer cb, VkImage img, VkPipelineStageFlags2 ss, VkAccessFlags2 sa,
                    VkPipelineStageFlags2 ds, VkAccessFlags2 da, VkImageLayout ol, VkImageLayout nl) {
    VkImageMemoryBarrier2 b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = ss, .srcAccessMask = sa,
        .dstStageMask = ds, .dstAccessMask = da,
        .oldLayout = ol, .newLayout = nl,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &d);
}

int vk_framewarp_apply(VkCommandBuffer cb, VkImage img, VkFormat fmt, uint32_t w, uint32_t h,
                       uint64_t frame, uint32_t slot) {
    fmt = hdr_is_pq_format(fmt) ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R8G8B8A8_UNORM;
    cfg_refresh();
    if (!FW.enabled || !img || !w || !h) return 0;
    VkCtx *c = vk_ctx();
    if (!c || !fw_init(c) || !ensure_images(c, fmt, w, h)) return 0;

    float lx = 0.0f, ly = 0.0f, rx = 0.0f, ry = 0.0f;
    input_latest_sticks(&lx, &ly, &rx, &ry);

    float target_yaw = 0.0f, target_pitch = 0.0f;
    if (FW.mode == 3) {
        double t = (double)(plat_now_ns() - FW.t_start_ns) * 1e-9;
        target_yaw = (float)(0.045 * sin(t * 2.2)) * FW.strength;
        target_pitch = (float)(0.008 * sin(t * 1.3)) * FW.strength;
    } else {
        if (FW.mode == 0 || FW.mode == 1) {
            target_yaw += rx * 0.028f * FW.strength;
            target_pitch += ry * 0.018f * FW.strength;
        }
        if (FW.mode == 0 || FW.mode == 2) {
            target_yaw += lx * 0.012f * FW.strength;
        }
    }
    const float MAX_RAD = 0.105f;
    if (target_yaw > MAX_RAD) target_yaw = MAX_RAD;
    if (target_yaw < -MAX_RAD) target_yaw = -MAX_RAD;
    if (target_pitch > MAX_RAD * 0.6f) target_pitch = MAX_RAD * 0.6f;
    if (target_pitch < -MAX_RAD * 0.6f) target_pitch = -MAX_RAD * 0.6f;

    float alpha = (FW.mode == 3) ? 1.0f : 0.65f;
    FW.filt_yaw += (target_yaw - FW.filt_yaw) * alpha;
    FW.filt_pitch += (target_pitch - FW.filt_pitch) * alpha;

    // Skip GPU work when idle with zero warp and no debug overlay active.
    if (FW.debug_mode == 0 && fabsf(FW.filt_yaw) < 1e-5f && fabsf(FW.filt_pitch) < 1e-5f) {
        if (!FW.logged_start) {
            static const char *mnames[] = {"auto", "rstick", "steer", "demo"};
            rt_log("framewarp: Reflex 2-style pure-Vulkan Frame Warp armed (%ux%u, mode %s, strength %.2f)",
                   w, h, mnames[FW.mode & 3], FW.strength);
            FW.logged_start = 1;
        }
        return 0;
    }

    // Standard perspective projection P (60 deg vertical FOV, current display aspect) + inverse P.
    double aspect = (double)w / (double)h;
    double fy = 1.0 / tan(60.0 * 3.14159265358979323846 / 360.0);
    double fx = fy / aspect;
    double p[4][4] = {
        {fx,  0.0,  0.0,  0.0},
        {0.0, fy,   0.0,  0.0},
        {0.0, 0.0, -1.0, -0.2},
        {0.0, 0.0, -1.0,  0.0},
    };
    double ip[4][4] = {
        {1.0 / fx, 0.0,      0.0,  0.0},
        {0.0,      1.0 / fy, 0.0,  0.0},
        {0.0,      0.0,      0.0, -1.0},
        {0.0,      0.0,     -5.0,  5.0},
    };
    double cy = cos(-(double)FW.filt_yaw), sy = sin(-(double)FW.filt_yaw);
    double cp = cos((double)FW.filt_pitch), sp = sin((double)FW.filt_pitch);
    double ry_m[4][4] = {{cy, 0.0, sy, 0.0}, {0.0, 1.0, 0.0, 0.0}, {-sy, 0.0, cy, 0.0}, {0.0, 0.0, 0.0, 1.0}};
    double rx_m[4][4] = {{1.0, 0.0, 0.0, 0.0}, {0.0, cp, -sp, 0.0}, {0.0, sp, cp, 0.0}, {0.0, 0.0, 0.0, 1.0}};
    double r_inv[4][4], tmp[4][4], m[4][4];
    mat4_mul(ry_m, rx_m, r_inv);
    mat4_mul(p, r_inv, tmp);
    mat4_mul(tmp, ip, m);

    // 1. Copy swapchain image (TRANSFER_DST -> TRANSFER_SRC) -> FW.src_img (TRANSFER_DST -> SHADER_READ_ONLY)
    img_bar(cb, img, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    img_bar(cb, FW.src_img, VK_PIPELINE_STAGE_2_NONE, 0,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageBlit bl = {
        .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .srcOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}},
        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .dstOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}},
    };
    vkCmdBlitImage(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, FW.src_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bl, VK_FILTER_NEAREST);
    img_bar(cb, FW.src_img, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    img_bar(cb, FW.out_img, VK_PIPELINE_STAGE_2_NONE, 0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

    unsigned qs = slot % 8;
    if (FW.qp && ((FW.qp_used >> qs) & 1u)) {
        uint64_t t[2];
        if (vkGetQueryPoolResults(c->device, FW.qp, qs * 2, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && t[1] > t[0]) {
            FW.ms_sum += (double)(t[1] - t[0]) * c->props.limits.timestampPeriod * 1e-6;
            FW.ms_n++;
            if (FW.ms_n >= 600) {
                static const char *mnames[] = {"auto", "rstick", "steer", "demo"};
                rt_log("framewarp: %.3f ms GPU/frame (%ux%u, mode %s, mean of %llu)",
                       FW.ms_sum / (double)FW.ms_n, w, h, mnames[FW.mode & 3], (unsigned long long)FW.ms_n);
                FW.ms_sum = 0.0;
                FW.ms_n = 0;
            }
        }
    }
    if (FW.qp) {
        vkCmdResetQueryPool(cb, FW.qp, qs * 2, 2);
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, FW.qp, qs * 2);
        FW.qp_used |= 1u << qs;
    }

    struct {
        float m[16], size[2], inv_size[2], debug_mode, frame_seed, flags, strength;
    } pc;
    for (int col = 0; col < 4; col++)
        for (int row = 0; row < 4; row++) pc.m[col * 4 + row] = (float)m[row][col];
    pc.size[0] = (float)w; pc.size[1] = (float)h;
    pc.inv_size[0] = 1.0f / (float)w; pc.inv_size[1] = 1.0f / (float)h;
    pc.debug_mode = (float)FW.debug_mode;
    pc.frame_seed = (float)(frame & 63u);
    pc.flags = 0.0f;
    pc.strength = FW.strength;

    VkDescriptorImageInfo di[2] = {
        {FW.linear, FW.src_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, FW.out_view, VK_IMAGE_LAYOUT_GENERAL},
    };
    VkWriteDescriptorSet ws[2] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di[0]},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di[1]},
    };
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, FW.pipe);
    FW.push(cb, VK_PIPELINE_BIND_POINT_COMPUTE, FW.layout, 0, 2, ws);
    vkCmdPushConstants(cb, FW.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);

    if (FW.qp) vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, FW.qp, qs * 2 + 1);

    // 2. Blit FW.out_img back to swapchain image (leaving img in TRANSFER_DST_OPTIMAL as caller expects).
    img_bar(cb, FW.out_img, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    img_bar(cb, img, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    vkCmdBlitImage(cb, FW.out_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bl, VK_FILTER_NEAREST);

    if (!FW.logged_start) {
        static const char *mnames[] = {"auto", "rstick", "steer", "demo"};
        rt_log("framewarp: Reflex 2-style pure-Vulkan Frame Warp active (%ux%u, mode %s, strength %.2f, debug %d)",
               w, h, mnames[FW.mode & 3], FW.strength, FW.debug_mode);
        FW.logged_start = 1;
    }
    FW.frames++;
    return 1;
}

void vk_framewarp_release(void) {
    VkCtx *c = vk_ctx();
    if (!c || !FW.dev) return;
    free_images(c);
    if (FW.qp) vkDestroyQueryPool(c->device, FW.qp, NULL);
    if (FW.pipe) vkDestroyPipeline(c->device, FW.pipe, NULL);
    if (FW.layout) vkDestroyPipelineLayout(c->device, FW.layout, NULL);
    if (FW.dsl) vkDestroyDescriptorSetLayout(c->device, FW.dsl, NULL);
    if (FW.linear) vkDestroySampler(c->device, FW.linear, NULL);
    memset(&FW, 0, sizeof FW);
}
