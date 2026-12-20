// SteelTemple Universal Present-Stage Temporal Super Resolution & Streamline DLSS-G Bridge (vk_temporal.c).
// Computes per-pixel RG16F optical-flow motion vectors (temporal_mv.comp) + D32_SFLOAT depth on the GPU and dispatches
// NVIDIA Streamline DLSS 4/4.5, Streamline DLSS-G 2x/3x/4x/6x MFG, AMD FSR 4.1.2 / 3.1.6, and Intel XeSS 2 for titles
// that do not invoke Switch 2 NVN2 EvaluateDlss (e.g. Camelot / Nintendo EPD titles). UE5 titles keep their pre-HUD NVN2 path.
#include <string.h>

#include "cfg.h"
#include "hdr.h"
#include "host.h"
#include "temporal_mv_spv.h"
#include "vk.h"
#include "vk_dlss.h"
#include "vk_fsr4.h"
#include "vk_temporal.h"
#include "vk_xess.h"

static struct {
    VkFormat fmt;                           // of hist and out: 8 bits a channel, 10 for a frame of ST 2084 values
    int tried, ok;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
    VkSampler sampler;

    VkImage hist[2], mv, depth, out;
    VmaAllocation hist_alloc[2], mv_alloc, depth_alloc, out_alloc;
    VkImageView hist_view[2], mv_view, depth_view, out_view;
    uint32_t in_w, in_h, out_w, out_h;
    int depth_init, out_init;
    uint64_t hist_count;
} T;

static void img_barrier(VkCommandBuffer cb, VkImage img, VkImageAspectFlags asp, VkImageLayout from, VkImageLayout to,
                        VkPipelineStageFlags2 ss, VkAccessFlags2 sa, VkPipelineStageFlags2 ds, VkAccessFlags2 da) {
    VkImageMemoryBarrier2 b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = ss, .srcAccessMask = sa,
        .dstStageMask = ds, .dstAccessMask = da,
        .oldLayout = from, .newLayout = to,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = img,
        .subresourceRange = {asp, 0, 1, 0, 1},
    };
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
                          .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &d);
}

static int temporal_init(VkCtx *c) {
    T.tried = 1;
    T.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    if (!T.push) {
        rt_log("temporal: disabled (no VK_KHR_push_descriptor)");
        return 0;
    }
    VkDescriptorSetLayoutBinding b[3] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 3, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &T.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_LINEAR,
                              .minFilter = VK_FILTER_LINEAR, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                   .codeSize = sizeof temporal_mv_spv, .pCode = temporal_mv_spv};
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(c->device, &dci, NULL, &T.dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &li, NULL, &T.layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &T.sampler) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi, NULL, &mod) != VK_SUCCESS) {
        if (mod) vkDestroyShaderModule(c->device, mod, NULL);
        rt_log("temporal: motion-vector compute pipeline init failed");
        return 0;
    }
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mod, .pName = "main"},
                                      .layout = T.layout};
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &T.pipe);
    vkDestroyShaderModule(c->device, mod, NULL);
    if (r != VK_SUCCESS) {
        rt_log("temporal: compute pipeline creation failed (%d)", (int)r);
        return 0;
    }
    rt_log("temporal: universal present-stage GPU motion-vector pipeline ready (DLSS / DLSS-G / FSR 4 / FSR 3.1 / XeSS 2)");
    return T.ok = 1;
}

static void free_images(VkCtx *c) {
    if (!c || !c->device) return;
    for (int i = 0; i < 2; i++) {
        if (T.hist_view[i]) vkDestroyImageView(c->device, T.hist_view[i], NULL);
        if (T.hist[i]) vmaDestroyImage(c->vma, T.hist[i], T.hist_alloc[i]);
        T.hist_view[i] = VK_NULL_HANDLE;
        T.hist[i] = VK_NULL_HANDLE;
        T.hist_alloc[i] = NULL;
    }
    if (T.mv_view) vkDestroyImageView(c->device, T.mv_view, NULL);
    if (T.mv) vmaDestroyImage(c->vma, T.mv, T.mv_alloc);
    T.mv_view = VK_NULL_HANDLE; T.mv = VK_NULL_HANDLE; T.mv_alloc = NULL;

    if (T.depth_view) vkDestroyImageView(c->device, T.depth_view, NULL);
    if (T.depth) vmaDestroyImage(c->vma, T.depth, T.depth_alloc);
    T.depth_view = VK_NULL_HANDLE; T.depth = VK_NULL_HANDLE; T.depth_alloc = NULL;

    if (T.out_view) vkDestroyImageView(c->device, T.out_view, NULL);
    if (T.out) vmaDestroyImage(c->vma, T.out, T.out_alloc);
    T.out_view = VK_NULL_HANDLE; T.out = VK_NULL_HANDLE; T.out_alloc = NULL;

    T.in_w = T.in_h = T.out_w = T.out_h = 0;
    T.depth_init = T.out_init = 0;
    T.hist_count = 0;
}

static int make_img(VkCtx *c, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags asp,
                    VkImage *img, VmaAllocation *alloc, VkImageView *view) {
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = fmt, .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1,
                            .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = usage, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ci, &ai, img, alloc, NULL) != VK_SUCCESS) return 0;
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = *img,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
                                .subresourceRange = {asp, 0, 1, 0, 1}};
    return vkCreateImageView(c->device, &vi, NULL, view) == VK_SUCCESS;
}

static int ensure_images(VkCtx *c, uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h) {
    VkFormat fmt = hdr_frame_is_pq() ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R8G8B8A8_UNORM;   // hdr.h
    if (T.out && T.fmt == fmt && T.in_w == in_w && T.in_h == in_h && T.out_w == out_w && T.out_h == out_h) return 1;
    if (T.out) {
        vk_queue_lock();
        vkDeviceWaitIdle(c->device);
        vk_queue_unlock();
        free_images(c);
    }
    T.fmt = fmt;
    VkImageUsageFlags iu = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    VkImageUsageFlags ou = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    VkImageUsageFlags du = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    VkImageUsageFlags mu = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    for (int i = 0; i < 2; i++) {
        if (!make_img(c, in_w, in_h, T.fmt, iu, VK_IMAGE_ASPECT_COLOR_BIT,
                      &T.hist[i], &T.hist_alloc[i], &T.hist_view[i])) {
            free_images(c);
            return 0;
        }
    }
    if (!make_img(c, in_w, in_h, VK_FORMAT_R16G16_SFLOAT, mu, VK_IMAGE_ASPECT_COLOR_BIT, &T.mv, &T.mv_alloc, &T.mv_view) ||
        !make_img(c, in_w, in_h, VK_FORMAT_D32_SFLOAT, du, VK_IMAGE_ASPECT_DEPTH_BIT, &T.depth, &T.depth_alloc, &T.depth_view) ||
        !make_img(c, out_w, out_h, T.fmt, ou, VK_IMAGE_ASPECT_COLOR_BIT, &T.out, &T.out_alloc, &T.out_view)) {
        free_images(c);
        return 0;
    }
    T.in_w = in_w;
    T.in_h = in_h;
    T.out_w = out_w;
    T.out_h = out_h;
    T.depth_init = 0;
    T.out_init = 0;
    T.hist_count = 0;
    return 1;
}

int vk_temporal_present(VkCommandBuffer cb, VkImage src, VkImageLayout src_layout, VkFormat src_fmt,
                        const int src_rect[4], VkImage dst, const int dst_rect[4], uint32_t sw_w, uint32_t sw_h,
                        uint32_t frame_id, int menu_open) {
    (void)src_fmt;
    if (!cb || !src || !dst || !src_rect || !dst_rect) return 0;
    // Skip when the title already ran native engine NVN2 EvaluateDlss for this exact frame.
    if (vk_dlss_nvn2_for_frame(frame_id) || vk_fsr4_nvn2_recent() || vk_xess_nvn2_recent()) return 0;

    int want_dlss_sr = vk_dlss_sr_wanted() && vk_dlss_available();
    int want_fsr4 = vk_fsr4_wanted();
    int want_xess = vk_xess_wanted() && vk_xess_available();
    int want_dlss_fg = vk_dlssg_frames() > 0 && !menu_open;
    if (!want_dlss_sr && !want_fsr4 && !want_xess && !want_dlss_fg) return 0;

    int cw = src_rect[2], ch = src_rect[3];
    int ow = dst_rect[2], oh = dst_rect[3];
    if (cw < 32 || ch < 32 || ow < 32 || oh < 32) return 0;

    // Temporal upscalers require even dimensions and in <= out (clamp down if the window is smaller than render res).
    uint32_t out_w = (uint32_t)ow & ~1u, out_h = (uint32_t)oh & ~1u;
    uint32_t in_w = ((uint32_t)(cw <= ow ? cw : ow)) & ~1u;
    uint32_t in_h = ((uint32_t)(ch <= oh ? ch : oh)) & ~1u;
    if (in_w < 32 || in_h < 32 || out_w < 32 || out_h < 32) return 0;
    // Guard NVIDIA NGX (33.3%..50%) dead zone between UltraPerformance and MaxPerformance (Notebook §9.4).
    if (want_dlss_sr && in_w < out_w && (uint64_t)in_w * 2u < (uint64_t)out_w && (uint64_t)in_w * 3u > (uint64_t)out_w) {
        in_w = (out_w / 2u) & ~1u;
        in_h = (out_h / 2u) & ~1u;
    }

    VkCtx *c = vk_ctx();
    if (!c || !c->device) return 0;
    if (!T.tried) temporal_init(c);
    if (!T.ok || !ensure_images(c, in_w, in_h, out_w, out_h)) return 0;

    const VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    const VkPipelineStageFlags2 XF = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    const VkPipelineStageFlags2 CS = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    const VkAccessFlags2 RW = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

    if (!T.depth_init) {
        img_barrier(cb, T.depth, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    ALL, 0, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkClearDepthStencilValue zv = {.depth = 0.5f, .stencil = 0};
        VkImageSubresourceRange dr = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        vkCmdClearDepthStencilImage(cb, T.depth, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zv, 1, &dr);
        img_barrier(cb, T.depth, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                    XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, ALL, RW);
        T.depth_init = 1;
    }
    if (!T.out_init) {
        img_barrier(cb, T.out, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    ALL, 0, ALL, RW);
        T.out_init = 1;
    }

    int cur = (int)(T.hist_count & 1u);
    int prev = cur ^ 1;
    int reset = (T.hist_count == 0);

    if (src_layout == VK_IMAGE_LAYOUT_GENERAL) {
        img_barrier(cb, src, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                    ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, XF, VK_ACCESS_2_TRANSFER_READ_BIT);
    }
    img_barrier(cb, T.hist[cur], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                ALL, RW, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageBlit sb = {
        .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .srcOffsets = {{src_rect[0], src_rect[1], 0}, {src_rect[0] + cw, src_rect[1] + ch, 1}},
        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .dstOffsets = {{0, 0, 0}, {(int32_t)in_w, (int32_t)in_h, 1}},
    };
    VkFilter sfilt = (in_w == (uint32_t)cw && in_h == (uint32_t)ch) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    vkCmdBlitImage(cb, src, src_layout, T.hist[cur], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &sb, sfilt);
    img_barrier(cb, T.hist[cur], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, CS,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

    // Compute pixel-space RG16F optical-flow motion vectors (prev - cur).
    img_barrier(cb, T.mv, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                ALL, RW, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    VkDescriptorImageInfo pi = {T.sampler, reset ? T.hist_view[cur] : T.hist_view[prev],
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo ci = {T.sampler, T.hist_view[cur], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo mi = {VK_NULL_HANDLE, T.mv_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet wr[3] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &pi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ci},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &mi},
    };
    uint32_t mv_mode = reset ? 1u : ((want_dlss_fg && !want_fsr4 && !want_xess) ? 2u : 0u);
    struct {
        uint32_t w, h, reset;
        float flow_scale;
    } pc = {in_w, in_h, mv_mode, 1.0f};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.pipe);
    T.push(cb, VK_PIPELINE_BIND_POINT_COMPUTE, T.layout, 0, 3, wr);
    vkCmdPushConstants(cb, T.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (in_w + 15u) / 16u, (in_h + 15u) / 16u, 1);

    // Prepare hist[cur] and mv in GENERAL layout for the SDK backends.
    img_barrier(cb, T.hist[cur], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, ALL, RW);
    img_barrier(cb, T.mv, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, ALL, RW);

    int sr_ok = 0, fg_tagged = 0;
    if (want_dlss_sr) {
        sr_ok = vk_dlss_eval_present(cb, T.hist[cur], T.hist_view[cur], T.fmt, in_w, in_h,
                                     T.out, T.out_view, T.fmt, out_w, out_h,
                                     T.depth, T.depth_view, T.mv, T.mv_view, reset, want_dlss_fg, frame_id);
        if (sr_ok && want_dlss_fg) fg_tagged = 1;
    } else if (want_fsr4) {
        sr_ok = vk_fsr4_eval_present(cb, T.hist[cur], T.fmt, in_w, in_h,
                                     T.out, T.fmt, out_w, out_h,
                                     T.depth, T.mv, reset, frame_id);
    } else if (want_xess) {
        sr_ok = vk_xess_eval_present(cb, T.hist[cur], T.hist_view[cur], T.fmt, in_w, in_h,
                                     T.out, T.out_view, T.fmt, out_w, out_h,
                                     T.depth, T.depth_view, T.mv, T.mv_view, reset, frame_id);
    }

    if (want_dlss_fg && !fg_tagged) {
        vk_dlss_tag_fg_present(cb, T.depth, T.depth_view, T.mv, T.mv_view, in_w, in_h, sw_w, sw_h, reset, frame_id);
    }

    // Leave hist[cur] in SHADER_READ_ONLY_OPTIMAL for next frame's uPrev sample.
    img_barrier(cb, T.hist[cur], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, ALL, RW, CS, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    T.hist_count++;

    if (!sr_ok) return 0;

    img_barrier(cb, T.out, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                ALL, RW, XF, VK_ACCESS_2_TRANSFER_READ_BIT);
    VkImageBlit ob = {
        .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .srcOffsets = {{0, 0, 0}, {(int32_t)out_w, (int32_t)out_h, 1}},
        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .dstOffsets = {{dst_rect[0], dst_rect[1], 0}, {dst_rect[0] + ow, dst_rect[1] + oh, 1}},
    };
    vkCmdBlitImage(cb, T.out, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ob,
                   VK_FILTER_NEAREST);
    img_barrier(cb, T.out, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                XF, VK_ACCESS_2_TRANSFER_READ_BIT, ALL, RW);
    return 1;
}

void vk_temporal_shutdown(VkCtx *c) {
    if (!c || !c->device) return;
    free_images(c);
    if (T.pipe) vkDestroyPipeline(c->device, T.pipe, NULL);
    if (T.layout) vkDestroyPipelineLayout(c->device, T.layout, NULL);
    if (T.dsl) vkDestroyDescriptorSetLayout(c->device, T.dsl, NULL);
    if (T.sampler) vkDestroySampler(c->device, T.sampler, NULL);
    memset(&T, 0, sizeof T);
}
