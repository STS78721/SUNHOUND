// Multi-vendor present spatial upscalers (vk_upscale.c):
// - VK_UPSCALE_NIS  (NS2_UPSCALER=nis):  NVIDIA Image Scaling style directional 6-tap edge-aware scaler + adaptive sharpener
// - VK_UPSCALE_MAKO (NS2_UPSCALER=mako): MAKO 4x4 sharpened-cubic reconstruction + anti-ringing + edge-contrast sharpener
// Both run as single-pass Vulkan compute shaders on any Vulkan 1.3+ GPU (NVIDIA, AMD, Intel, Steam Deck) with zero
// external DLLs, reading the crop rectangle of src (GENERAL) into an RGBA16F intermediate and blitting 1:1 to dst.
#include "vk.h"

#include <string.h>

#include "cfg.h"
#include "hdr.h"
#include "host.h"
#include "mako_scale_spv.h"
#include "nis_scale_spv.h"

#define SLOTS 8

typedef struct {
    int32_t src_off[2];
    int32_t src_size[2];
    int32_t dst_size[2];
    float sharpness;
    float limit;
} UpscalePC;

static struct {
    int tried, ok;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline nis, mako;
    VkSampler sampler;
    VkImage img;
    VmaAllocation alloc;
    VkImageView view;
    uint32_t w, h;
    VkImageView src_view[SLOTS];
    int logged_mode;
} U;

static VkPipeline make_pipe(VkCtx *c, const uint32_t *code, size_t size) {
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size, .pCode = code};
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = U.layout};
    VkPipeline p = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &p) != VK_SUCCESS) p = VK_NULL_HANDLE;
    vkDestroyShaderModule(c->device, m, NULL);
    return p;
}

static int init(VkCtx *c) {
    U.tried = 1;
    U.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    if (!U.push) {
        rt_log("vk: NIS/MAKO upscaler off: no VK_KHR_push_descriptor");
        return 0;
    }
    VkDescriptorSetLayoutBinding b[2] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT}};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 2, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(UpscalePC)};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &U.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_LINEAR,
                              .minFilter = VK_FILTER_LINEAR, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
    if (vkCreateDescriptorSetLayout(c->device, &dci, NULL, &U.dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &li, NULL, &U.layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &U.sampler) != VK_SUCCESS ||
        !(U.nis = make_pipe(c, nis_scale_spv, sizeof nis_scale_spv)) ||
        !(U.mako = make_pipe(c, mako_scale_spv, sizeof mako_scale_spv))) {
        rt_log("vk: NIS/MAKO upscaler pipelines could not be created; falling back to bilinear");
        return 0;
    }
    rt_log("vk: multi-vendor compute upscalers ready (NVIDIA NIS + MAKO Spatial Scaler)");
    return U.ok = 1;
}

static void free_image(VkCtx *c) {
    if (U.view) vkDestroyImageView(c->device, U.view, NULL);
    if (U.img) vmaDestroyImage(c->vma, U.img, U.alloc);
    U.view = VK_NULL_HANDLE;
    U.img = VK_NULL_HANDLE;
    U.alloc = NULL;
    U.w = U.h = 0;
}

static int ensure_image(VkCtx *c, uint32_t w, uint32_t h) {
    if (U.img && U.w == w && U.h == h) return 1;
    vk_queue_lock();
    vkDeviceWaitIdle(c->device);
    vk_queue_unlock();
    free_image(c);
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = VK_FORMAT_R16G16B16A16_SFLOAT, .extent = {w, h, 1}, .mipLevels = 1,
                            .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ci, &ai, &U.img, &U.alloc, NULL) != VK_SUCCESS) {
        U.img = VK_NULL_HANDLE;
        return 0;
    }
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = U.img,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &vi, NULL, &U.view) != VK_SUCCESS) {
        free_image(c);
        return 0;
    }
    U.w = w;
    U.h = h;
    return 1;
}

static void ubarrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 ss,
                     VkAccessFlags2 sa, VkPipelineStageFlags2 ds, VkAccessFlags2 da) {
    VkImageMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = ss, .srcAccessMask = sa,
                               .dstStageMask = ds, .dstAccessMask = da, .oldLayout = from, .newLayout = to,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = img,
                               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
                          .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &d);
}

int vk_upscale_record(int mode, VkCommandBuffer cb, unsigned slot, VkImage src, VkFormat fmt, const int crop[4],
                      VkImage dst, const int out[4]) {
    if (mode != VK_UPSCALE_NIS && mode != VK_UPSCALE_MAKO) return 0;
    int cw = crop[2], ch = crop[3];
    uint32_t dw = (uint32_t)out[2], dh = (uint32_t)out[3];
    if (!fmt || cw <= 0 || ch <= 0 || dw <= 0 || dh <= 0) return 0;

    int sharp = cfg_int("NS2_SHARPNESS");
    if (sharp < 0) sharp = 0;
    if (sharp > 100) sharp = 100;
    if (dw < (uint32_t)cw || dh < (uint32_t)ch || (dw == (uint32_t)cw && dh == (uint32_t)ch && sharp <= 0)) return 0;

    VkCtx *c = vk_ctx();
    if (!U.tried) init(c);
    if (!U.ok || !ensure_image(c, dw, dh)) return 0;
    slot %= SLOTS;
    if (U.src_view[slot]) vkDestroyImageView(c->device, U.src_view[slot], NULL);
    VkImageViewUsageCreateInfo use = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
                                      .usage = VK_IMAGE_USAGE_SAMPLED_BIT};
    VkFormat vfmt = (fmt == VK_FORMAT_R8G8B8A8_SRGB) ? VK_FORMAT_R8G8B8A8_UNORM
                  : (fmt == VK_FORMAT_B8G8R8A8_SRGB) ? VK_FORMAT_B8G8R8A8_UNORM
                                                     : fmt;
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .pNext = &use, .image = src,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = vfmt,
                                .components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                                               VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_ONE},
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &vi, NULL, &U.src_view[slot]) != VK_SUCCESS) {
        U.src_view[slot] = VK_NULL_HANDLE;
        return 0;
    }
    if (U.logged_mode != mode) {
        U.logged_mode = mode;
        rt_log("vk: %s %s %dx%d to %ux%u (sharpness %d%%)",
               mode == VK_UPSCALE_NIS ? "NVIDIA NIS" : "MAKO Scaler",
               (dw == (uint32_t)cw && dh == (uint32_t)ch) ? "native sharpen" : "upscales",
               cw, ch, dw, dh, sharp);
    }

    const VkPipelineStageFlags2 CS = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, XF = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    ubarrier(cb, src, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
             VK_ACCESS_2_MEMORY_WRITE_BIT, CS, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    ubarrier(cb, U.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, CS | XF, 0, CS,
             VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    VkDescriptorImageInfo ii = {U.sampler, U.src_view[slot], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo oi = {VK_NULL_HANDLE, U.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[2] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &oi}};
    UpscalePC pc = {
        .src_off = {crop[0], crop[1]},
        .src_size = {cw, ch},
        .dst_size = {(int32_t)dw, (int32_t)dh},
        .sharpness = (float)sharp / 100.0f,
        .limit = hdr_frame_limit(),
    };
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, mode == VK_UPSCALE_NIS ? U.nis : U.mako);
    rec_push(U.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, U.layout, 0, 2, w);
    vkCmdPushConstants(cb, U.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (dw + 7u) / 8u, (dh + 7u) / 8u, 1);

    ubarrier(cb, U.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
             XF, VK_ACCESS_2_TRANSFER_READ_BIT);
    ubarrier(cb, src, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, CS, 0, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0);

    VkImageBlit region = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                          .srcOffsets = {{0, 0, 0}, {(int)dw, (int)dh, 1}},
                          .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                          .dstOffsets = {{out[0], out[1], 0}, {out[0] + (int)dw, out[1] + (int)dh, 1}}};
    vkCmdBlitImage(cb, U.img, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region,
                   VK_FILTER_LINEAR);
    return 1;
}

void vk_upscale_release(void) {
    VkCtx *c = vk_ctx();
    if (!c || !U.tried) return;
    free_image(c);
    for (int i = 0; i < SLOTS; i++)
        if (U.src_view[i]) vkDestroyImageView(c->device, U.src_view[i], NULL);
    if (U.nis) vkDestroyPipeline(c->device, U.nis, NULL);
    if (U.mako) vkDestroyPipeline(c->device, U.mako, NULL);
    if (U.sampler) vkDestroySampler(c->device, U.sampler, NULL);
    if (U.layout) vkDestroyPipelineLayout(c->device, U.layout, NULL);
    if (U.dsl) vkDestroyDescriptorSetLayout(c->device, U.dsl, NULL);
    memset(&U, 0, sizeof U);
}
