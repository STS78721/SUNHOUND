// Real GPU Compute Optical-Flow Frame Generation (vk_fg.c).
// Captures each real game frame (before the ImGui menu overlay) into a 2-slot RGBA8_UNORM history ring, then dispatches
// fg_interp.comp (bidirectional coarse-to-fine optical flow with static/HUD protection and scene-cut guard) to synthesize
// intermediate frames at fractional times alpha = k / mult (2x, 3x, 4x) on any Vulkan 1.3 GPU (NVIDIA, AMD, Intel).
#include <stdio.h>
#include <string.h>

#include "cfg.h"
#include "fg_interp_spv.h"
#include "hdr.h"
#include "host.h"
#include "vk.h"
#include "vk_fg.h"

#define FG_HIST_SLOTS 4

static struct {
    int tried, ok;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
    VkSampler sampler;
    // hist[0..3]: 4-slot ring of clean real frames (RGBA8_UNORM) so present_main can capture frame N+1
    // concurrently while flip_main interpolates (N-1, N); out: compute interpolation output (RGBA8_UNORM)
    VkImage hist[FG_HIST_SLOTS], out;
    VmaAllocation hist_alloc[FG_HIST_SLOTS], out_alloc;
    VkFormat fmt;                  // of the images
    VkImageView hist_view[FG_HIST_SLOTS], out_view;
    uint32_t w, h;
    uint64_t hist_seq;   // monotonic capture counter; slot = hist_seq & (FG_HIST_SLOTS - 1)
    int cur_idx;         // slot holding the most recent real frame N
    int hist_count;      // 0=empty, 1=have cur only, >=2=have both prev & cur
    uint64_t gen_frames;
    volatile uint32_t gen_overlay;
} FG;

static void img_barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to,
                        VkPipelineStageFlags2 ss, VkAccessFlags2 sa, VkPipelineStageFlags2 ds, VkAccessFlags2 da) {
    VkImageMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                               .srcStageMask = ss, .srcAccessMask = sa,
                               .dstStageMask = ds, .dstAccessMask = da,
                               .oldLayout = from, .newLayout = to,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .image = img,
                               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
                          .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &d);
}

static int fg_init(VkCtx *c) {
    FG.tried = 1;
    FG.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    if (!FG.push) {
        rt_log("vk_fg: compute Frame Generation off (no VK_KHR_push_descriptor)");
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
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &FG.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_LINEAR,
                              .minFilter = VK_FILTER_LINEAR, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                   .codeSize = sizeof fg_interp_spv, .pCode = fg_interp_spv};
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(c->device, &dci, NULL, &FG.dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &li, NULL, &FG.layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &FG.sampler) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi, NULL, &mod) != VK_SUCCESS) {
        if (mod) vkDestroyShaderModule(c->device, mod, NULL);
        rt_log("vk_fg: compute Frame Generation init failed");
        return 0;
    }
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mod, .pName = "main"},
                                      .layout = FG.layout};
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &FG.pipe);
    vkDestroyShaderModule(c->device, mod, NULL);
    if (r != VK_SUCCESS) {
        rt_log("vk_fg: compute pipeline creation failed (%d)", (int)r);
        return 0;
    }
    rt_log("vk_fg: GPU optical-flow compute Frame Generation pipeline ready");
    return FG.ok = 1;
}

static void free_images(VkCtx *c) {
    for (int i = 0; i < FG_HIST_SLOTS; i++) {
        if (FG.hist_view[i]) vkDestroyImageView(c->device, FG.hist_view[i], NULL);
        if (FG.hist[i]) vmaDestroyImage(c->vma, FG.hist[i], FG.hist_alloc[i]);
        FG.hist_view[i] = VK_NULL_HANDLE;
        FG.hist[i] = VK_NULL_HANDLE;
    }
    if (FG.out_view) vkDestroyImageView(c->device, FG.out_view, NULL);
    if (FG.out) vmaDestroyImage(c->vma, FG.out, FG.out_alloc);
    FG.out_view = VK_NULL_HANDLE;
    FG.out = VK_NULL_HANDLE;
    FG.w = FG.h = 0;
    FG.hist_seq = 0;
    FG.cur_idx = 0;
    __atomic_store_n(&FG.hist_count, 0, __ATOMIC_RELEASE);
}

static int make_image(VkCtx *c, VkFormat fmt, uint32_t w, uint32_t h, VkImageUsageFlags usage,
                      VkImage *img, VmaAllocation *alloc, VkImageView *view) {
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = fmt, .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1,
                            .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = usage, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ci, &ai, img, alloc, NULL) != VK_SUCCESS) return 0;
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = *img,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    return vkCreateImageView(c->device, &vi, NULL, view) == VK_SUCCESS;
}

// The history and the interpolated frame, with 10 bits a channel for an HDR10 swapchain.
static int ensure_images(VkCtx *c, VkFormat sc_fmt, uint32_t w, uint32_t h) {
    VkFormat fmt = hdr_is_pq_format(sc_fmt) ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R8G8B8A8_UNORM;
    if (FG.out && FG.w == w && FG.h == h && FG.fmt == fmt) return 1;
    if (FG.out) {
        vk_queue_lock();
        vkDeviceWaitIdle(c->device);
        vk_queue_unlock();
        free_images(c);
    }
    VkImageUsageFlags hu = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    VkImageUsageFlags ou = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    for (int i = 0; i < FG_HIST_SLOTS; i++) {
        if (!make_image(c, fmt, w, h, hu, &FG.hist[i], &FG.hist_alloc[i], &FG.hist_view[i])) {
            free_images(c);
            return 0;
        }
    }
    if (!make_image(c, fmt, w, h, ou, &FG.out, &FG.out_alloc, &FG.out_view)) {
        free_images(c);
        return 0;
    }
    FG.fmt = fmt;
    FG.w = w;
    FG.h = h;
    FG.hist_seq = 0;
    FG.cur_idx = 0;
    __atomic_store_n(&FG.hist_count, 0, __ATOMIC_RELEASE);
    return 1;
}

int vk_fg_capture_record(VkCommandBuffer cb, VkImage src_swap_img, VkImageLayout src_layout, VkFormat sc_fmt, uint32_t w, uint32_t h,
                         int *out_prev, int *out_cur) {
    if (out_prev) *out_prev = -1;
    if (out_cur) *out_cur = -1;
    VkCtx *c = vk_ctx();
    if (!c || !w || !h) return 0;
    if (!FG.tried) fg_init(c);
    if (!FG.ok || !ensure_images(c, sc_fmt, w, h)) return 0;

    // Advance 4-slot ring so cur receives frame N while previous frames stay intact for flip_main interpolation.
    uint64_t seq = FG.hist_seq++;
    int cur = (int)(seq & (FG_HIST_SLOTS - 1));
    int prev = (int)((seq - 1u) & (FG_HIST_SLOTS - 1));
    FG.cur_idx = cur;
    VkImage dst = FG.hist[cur];
    const VkPipelineStageFlags2 XF = VK_PIPELINE_STAGE_2_TRANSFER_BIT, CS = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    img_barrier(cb, dst, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                CS | XF, 0, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageBlit r = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                     .srcOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}},
                     .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                     .dstOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}}};
    vkCmdBlitImage(cb, src_swap_img, src_layout, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r, VK_FILTER_NEAREST);
    img_barrier(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, CS, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    int hc = __atomic_load_n(&FG.hist_count, __ATOMIC_ACQUIRE);
    if (hc < FG_HIST_SLOTS) hc++;
    __atomic_store_n(&FG.hist_count, hc, __ATOMIC_RELEASE);
    if (out_cur) *out_cur = cur;
    if (out_prev) *out_prev = hc >= 2 ? prev : -1;
    return hc >= 2;
}

int vk_fg_can_interp(uint32_t w, uint32_t h) {
    if (!FG.ok || __atomic_load_n(&FG.hist_count, __ATOMIC_ACQUIRE) < 2) return 0;
    if (w && h && (FG.w != w || FG.h != h)) return 0;
    return 1;
}

int vk_fg_blit_cur_record(VkCommandBuffer cb, int cur_slot, VkImage dst_swap_img, uint32_t w, uint32_t h) {
    int slot = (cur_slot >= 0 && cur_slot < FG_HIST_SLOTS) ? cur_slot : FG.cur_idx;
    if (!FG.ok || slot < 0 || slot >= FG_HIST_SLOTS || !FG.hist[slot] || FG.w != w || FG.h != h) return 0;
    const VkPipelineStageFlags2 CS = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, XF = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    VkImage src = FG.hist[slot];
    img_barrier(cb, src, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                CS | XF, 0, XF, VK_ACCESS_2_TRANSFER_READ_BIT);
    VkImageBlit r = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                     .srcOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}},
                     .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                     .dstOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}}};
    vkCmdBlitImage(cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_swap_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   1, &r, VK_FILTER_NEAREST);
    img_barrier(cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                XF, 0, CS, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    return 1;
}

int vk_fg_interp_record(VkCommandBuffer cb, float alpha, int prev_slot, int cur_slot, VkImage dst_swap_img,
                        uint32_t w, uint32_t h) {
    if (!vk_fg_can_interp(w, h)) return 0;
    int cur_idx = (cur_slot >= 0 && cur_slot < FG_HIST_SLOTS) ? cur_slot : FG.cur_idx;
    int prev_idx = (prev_slot >= 0 && prev_slot < FG_HIST_SLOTS) ? prev_slot : ((cur_idx + FG_HIST_SLOTS - 1) & (FG_HIST_SLOTS - 1));
    if (!FG.hist_view[prev_idx] || !FG.hist_view[cur_idx] || !FG.out_view) return 0;
    const VkPipelineStageFlags2 CS = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, XF = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    img_barrier(cb, FG.out, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                XF | CS, 0, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    VkDescriptorImageInfo pi = {FG.sampler, FG.hist_view[prev_idx], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo ci = {FG.sampler, FG.hist_view[cur_idx], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo oi = {VK_NULL_HANDLE, FG.out_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet wr[3] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &pi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ci},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &oi},
    };
    int flow_pct = cfg_int("TOTK_FG_FLOW");
    if (flow_pct < 10) flow_pct = 80;
    if (flow_pct > 100) flow_pct = 100;
    int still_on = cfg_bool("TOTK_FG_STILL");

    struct { float alpha, flow_scale, still_thresh, cut_thresh; uint32_t width, height, pad0, pad1; } pc = {
        .alpha = alpha,
        .flow_scale = (float)flow_pct / 100.0f,
        .still_thresh = still_on ? 0.018f : 0.0f,
        .cut_thresh = 0.24f,
        .width = w,
        .height = h,
    };
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, FG.pipe);
    FG.push(cb, VK_PIPELINE_BIND_POINT_COMPUTE, FG.layout, 0, 3, wr);
    vkCmdPushConstants(cb, FG.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (w + 15) / 16, (h + 15) / 16, 1);

    img_barrier(cb, FG.out, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, XF, VK_ACCESS_2_TRANSFER_READ_BIT);
    VkImageBlit r = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                     .srcOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}},
                     .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                     .dstOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}}};
    vkCmdBlitImage(cb, FG.out, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_swap_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   1, &r, VK_FILTER_NEAREST);
    return 1;
}

void vk_fg_reset_history(void) { __atomic_store_n(&FG.hist_count, 0, __ATOMIC_RELEASE); }

uint64_t vk_fg_generated_frames(void) { return __atomic_load_n(&FG.gen_frames, __ATOMIC_RELAXED); }

uint32_t vk_fg_take_generated(void) { return __atomic_exchange_n(&FG.gen_overlay, 0, __ATOMIC_ACQ_REL); }

void vk_fg_note_generated(void) {
    __atomic_add_fetch(&FG.gen_overlay, 1, __ATOMIC_RELEASE);
    uint64_t n = __atomic_add_fetch(&FG.gen_frames, 1, __ATOMIC_RELAXED);
    if (n == 1 || n == 60 || n % 600 == 0)
        rt_log("vk_fg: GPU optical-flow Frame Generation active (%llu interpolated frames presented at %ux%u)",
               (unsigned long long)n, FG.w, FG.h);
}

void vk_fg_release(void) {
    VkCtx *c = vk_ctx();
    if (!c || !FG.tried) return;
    free_images(c);
    if (FG.pipe) vkDestroyPipeline(c->device, FG.pipe, NULL);
    if (FG.sampler) vkDestroySampler(c->device, FG.sampler, NULL);
    if (FG.layout) vkDestroyPipelineLayout(c->device, FG.layout, NULL);
    if (FG.dsl) vkDestroyDescriptorSetLayout(c->device, FG.dsl, NULL);
    memset(&FG, 0, sizeof FG);
}
