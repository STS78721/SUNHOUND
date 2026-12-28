// NVN front end, second slice: descriptor pools, textures, samplers, programs,
// windows with present pacing, and the state objects. Ported from MacNativeGames
// games/totk/third_party/d2r_gfx/gfx/nvn/hle_nvn.c @ b75be8cf (MIT, Copyright (c) 2026 jhaizhou; origin d2r-mobile),
// lines 254-535, 1775-1829, 2070-2215 and 2579-2727, and nvn_pace.h; Metal, mach, the translation thread, frame
// interpolation and Apple diagnostics dropped. Calls that reached Metal go to gfx_backend() (gfx.h).
//
// Objects are stored in place in the NVN object memory the game provides (nvn_obj.h); every argument is read from the
// AAPCS64 registers (host.h arg_x / arg_s / arg_p) and every result returned with ret_x. Command-buffer procs are in
// nvn_api_cmd.c, the TOTK extension procs in nvn_ext.c.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "game_profile.h"
#include "gfx.h"
#include "host.h"
#include "nvn_api.h"
#include "nvn_hmap.h"
#include "nvn_geometry_control.h"
#include "nvn_tex.h"
#include "stereo.h"
#include "platform/platform.h"

// ---------- Descriptor pools
// NVNboolean nvnTexturePoolInitialize(NVNtexturePool *tp, const NVNmemoryPool *p, ptrdiff_t offset, int n)
NVN_API(nvnTexturePoolInitialize) {
    dpool_t p = {arg_p(c, 1), (int64_t)arg_x(c, 2), (int32_t)arg_x(c, 3)};
    dpool_ref ref;
    int ok = nvn_dpool_snapshot(&p, 1u << 20, &ref);
    *(dpool_t *)arg_p(c, 0) = ok ? p : (dpool_t){0};
    NVN_LOG("TexturePool n=%d", (int)arg_x(c, 3));
    ret_x(c, ok);
}
// void nvnTexturePoolFinalize(NVNtexturePool *tp)
NVN_API(nvnTexturePoolFinalize) { memset(arg_p(c, 0), 0, sizeof(dpool_t)); }
// void nvnTexturePoolRegisterTexture(const NVNtexturePool *tp, int id, const NVNtexture *t, const NVNtextureView *v)
NVN_API(nvnTexturePoolRegisterTexture) {
    dpool_ref pool;
    if (!nvn_dpool_snapshot(arg_p(c, 0), 1u << 20, &pool)) rt_fatal("nvn: invalid texture descriptor pool");
    gfx_backend()->texture_register(&pool, (int)arg_x(c, 1), arg_p(c, 2), arg_p(c, 3));
}
NVN_API(nvnTexturePoolGetMemoryPool) { ret_x(c, (uintptr_t)((const dpool_t *)arg_p(c, 0))->pool); }
NVN_API(nvnTexturePoolGetMemoryOffset) { ret_x(c, (uint64_t)((const dpool_t *)arg_p(c, 0))->off); }
NVN_API(nvnTexturePoolGetSize) { ret_x(c, (uint32_t)((const dpool_t *)arg_p(c, 0))->n); }
// void nvnTexturePoolRegisterImage(const NVNtexturePool *tp, int id, const NVNtexture *t, const NVNtextureView *v)
NVN_API(nvnTexturePoolRegisterImage) {
    dpool_ref pool;
    if (!nvn_dpool_snapshot(arg_p(c, 0), 1u << 20, &pool)) rt_fatal("nvn: invalid texture descriptor pool");
    gfx_backend()->texture_register(&pool, (int)arg_x(c, 1), arg_p(c, 2), arg_p(c, 3));
}
// NVNboolean nvnSamplerPoolInitialize(NVNsamplerPool *sp, const NVNmemoryPool *p, ptrdiff_t offset, int n)
NVN_API(nvnSamplerPoolInitialize) {
    dpool_t p = {arg_p(c, 1), (int64_t)arg_x(c, 2), (int32_t)arg_x(c, 3)};
    dpool_ref ref;
    int ok = nvn_dpool_snapshot(&p, 1u << 12, &ref);
    *(dpool_t *)arg_p(c, 0) = ok ? p : (dpool_t){0};
    NVN_LOG("SamplerPool n=%d", (int)arg_x(c, 3));
    ret_x(c, ok);
}
// void nvnSamplerPoolFinalize(NVNsamplerPool *sp)
NVN_API(nvnSamplerPoolFinalize) { memset(arg_p(c, 0), 0, sizeof(dpool_t)); }
// void nvnSamplerPoolRegisterSampler(const NVNsamplerPool *sp, int id, const NVNsampler *s)
NVN_API(nvnSamplerPoolRegisterSampler) {
    dpool_ref pool;
    if (!nvn_dpool_snapshot(arg_p(c, 0), 1u << 12, &pool)) rt_fatal("nvn: invalid sampler descriptor pool");
    gfx_backend()->sampler_register(&pool, (int)arg_x(c, 1), &((const samp_t *)arg_p(c, 2))->p);
}
NVN_API(nvnSamplerPoolGetMemoryPool) { ret_x(c, (uintptr_t)((const dpool_t *)arg_p(c, 0))->pool); }
NVN_API(nvnSamplerPoolGetMemoryOffset) { ret_x(c, (uint64_t)((const dpool_t *)arg_p(c, 0))->off); }
NVN_API(nvnSamplerPoolGetSize) { ret_x(c, (uint32_t)((const dpool_t *)arg_p(c, 0))->n); }
// void nvnSamplerPoolRegisterSamplerBuilder(const NVNsamplerPool *sp, int id, const NVNsamplerBuilder *b)
NVN_API(nvnSamplerPoolRegisterSamplerBuilder) {
    dpool_ref pool;
    if (!nvn_dpool_snapshot(arg_p(c, 0), 1u << 12, &pool)) rt_fatal("nvn: invalid sampler descriptor pool");
    gfx_backend()->sampler_register(&pool, (int)arg_x(c, 1), &((const samp_builder_t *)arg_p(c, 2))->p);
}

// ---------- Texture builder
#define TB(c) ((tex_builder_t *)arg_p(c, 0))
// void nvnTextureBuilderSetDefaults(NVNtextureBuilder *b): keeps the device
NVN_API(nvnTextureBuilderSetDefaults) {
    tex_builder_t *b = TB(c);
    NVNdevice *dev = b->dev;
    memset(b, 0, sizeof *b);
    b->dev = dev;
    b->d.swizzle_r = 2;
    b->d.swizzle_g = 3;
    b->d.swizzle_b = 4;
    b->d.swizzle_a = 5;
    b->d.target = NVN_TEXTURE_TARGET_2D;
    b->d.width = b->d.height = b->d.depth = b->d.levels = 1;
}
NVN_API(nvnTextureBuilderSetDevice) { TB(c)->dev = arg_p(c, 1); }
NVN_API(nvnTextureBuilderSetFlags) { TB(c)->d.flags = (int)arg_x(c, 1); }
NVN_API(nvnTextureBuilderSetTarget) { TB(c)->d.target = (int)arg_x(c, 1); }
NVN_API(nvnTextureBuilderSetWidth) { TB(c)->d.width = (uint32_t)arg_x(c, 1); }
NVN_API(nvnTextureBuilderSetHeight) { TB(c)->d.height = (uint32_t)arg_x(c, 1); }
NVN_API(nvnTextureBuilderSetDepth) { TB(c)->d.depth = (uint32_t)arg_x(c, 1); }
NVN_API(nvnTextureBuilderSetSize1D) {
    tex_builder_t *b = TB(c);
    b->d.width = (uint32_t)arg_x(c, 1);
    b->d.height = b->d.depth = 1;
}
NVN_API(nvnTextureBuilderSetSize2D) {
    tex_builder_t *b = TB(c);
    b->d.width = (uint32_t)arg_x(c, 1);
    b->d.height = (uint32_t)arg_x(c, 2);
    b->d.depth = 1;
}
NVN_API(nvnTextureBuilderSetSize3D) {
    tex_builder_t *b = TB(c);
    b->d.width = (uint32_t)arg_x(c, 1);
    b->d.height = (uint32_t)arg_x(c, 2);
    b->d.depth = (uint32_t)arg_x(c, 3);
}
NVN_API(nvnTextureBuilderSetLevels) { TB(c)->d.levels = (uint32_t)arg_x(c, 1); }
NVN_API(nvnTextureBuilderSetFormat) { TB(c)->d.format = (int)arg_x(c, 1); }
// The back end samples the depth plane; stencil-plane sampling stops.
NVN_API(nvnTextureBuilderSetDepthStencilMode) {
    uint32_t m = (uint32_t)arg_x(c, 1);
    if (m > NVN_TEXTURE_DEPTH_STENCIL_MODE_STENCIL)
        rt_fatal("nvn: invalid texture depth-stencil mode %u", m);
    TB(c)->d.dsmode = m;
    TB(c)->d.set_dsmode = 1;
}
NVN_API(nvnTextureBuilderSetSwizzle) {
    uint32_t s[4] = {(uint32_t)arg_x(c, 1), (uint32_t)arg_x(c, 2), (uint32_t)arg_x(c, 3), (uint32_t)arg_x(c, 4)};
    for (int i = 0; i < 4; i++)
        if (s[i] > 5) rt_fatal("nvn: invalid texture swizzle %u", s[i]);
    nvn_texdesc *d = &TB(c)->d;
    d->swizzle_r = s[0];
    d->swizzle_g = s[1];
    d->swizzle_b = s[2];
    d->swizzle_a = s[3];
}
NVN_API(nvnTextureBuilderSetSamples) { TB(c)->d.samples = (int)arg_x(c, 1); }
NVN_API(nvnTextureBuilderSetStride) { TB(c)->d.stride = (uint32_t)arg_x(c, 1); }
// void nvnTextureBuilderSetStorage(NVNtextureBuilder *b, NVNmemoryPool *p, ptrdiff_t offset)
NVN_API(nvnTextureBuilderSetStorage) {
    tex_builder_t *b = TB(c);
    b->pool = arg_p(c, 1);
    b->off = (int64_t)arg_x(c, 2);
}
// void nvnTextureBuilderSetPackagedTextureLayout(NVNtextureBuilder *b, const NVNpackagedTextureLayout *l)
NVN_API(nvnTextureBuilderSetPackagedTextureLayout) {
    tex_builder_t *b = TB(c);
    const NVNpackagedTextureLayout *l = arg_p(c, 1);
    b->has_layout = l != NULL;
    if (l) memcpy(b->layout, l->layout, 8);
    b->d.pkg_block_h = l ? l->layout[0] + 1 : 0;
}
// void nvnTextureBuilderSetPackagedTextureData(NVNtextureBuilder *b, const void *data): packaged (already GPU-laid-out)
// data, copied into the texture's pool storage at Initialize
NVN_API(nvnTextureBuilderSetPackagedTextureData) { TB(c)->pkg_data = arg_p(c, 1); }
NVN_API(nvnTextureBuilderGetPackagedTextureData) { ret_x(c, (uintptr_t)TB(c)->pkg_data); }
// Storage classes are opaque compatibility identifiers: all texture storage lives in byte-addressed pools and is decoded
// per texture description, so class 1 names that convention; buffer textures use class 0. Not a Tegra memory kind.
static uint64_t storage_class(const nvn_texdesc *d) { return d->target == NVN_TEXTURE_TARGET_BUFFER ? 0 : 1; }
NVN_API(nvnTextureBuilderGetStorageClass) { ret_x(c, storage_class(&TB(c)->d)); }
NVN_API(nvnTextureBuilderGetFlags) { ret_x(c, (uint32_t)TB(c)->d.flags); }
// size_t nvnTextureBuilderGetStorageSize(const NVNtextureBuilder *b)
NVN_API(nvnTextureBuilderGetStorageSize) {
    nvn_texlayout L;
    nvn_tex_layout(&TB(c)->d, &L);
    if (!L.bpb) rt_log("nvn: TextureBuilderGetStorageSize: unknown format %#x", TB(c)->d.format);
    ret_x(c, L.size);
}
// size_t nvnTextureBuilderGetStorageAlignment(const NVNtextureBuilder *b)
NVN_API(nvnTextureBuilderGetStorageAlignment) {
    nvn_texlayout L;
    nvn_tex_layout(&TB(c)->d, &L);
    ret_x(c, L.align);
}

// ---------- Textures
// The game re-initializes transient textures (G-buffer and the like) every frame at the same pool memory without
// registering the descriptor again, as an NVN descriptor refers to memory and stays valid on hardware. The table maps
// storage address -> a copy of the live texture so the back end can redirect a registration whose serial was finalized.
static nvn_hmap live = {.klen = 8};
static PlatMutex live_lock = PLAT_MUTEX_INIT;

static void live_put(const tex_t *o) {
    if (!o->mem) return;
    uint64_t k = (uintptr_t)o->mem;
    tex_t *copy = malloc(sizeof *copy);
    if (!copy) rt_fatal("nvn: out of memory for the live texture table");
    *copy = *o;
    plat_mutex_lock(&live_lock);
    tex_t *old = nvn_hm_put(&live, &k, copy);
    plat_mutex_unlock(&live_lock);
    free(old);
}

static void live_del(const tex_t *o) {
    if (!o->mem) return;
    uint64_t k = (uintptr_t)o->mem;
    plat_mutex_lock(&live_lock);
    tex_t *cur = nvn_hm_get(&live, &k);
    if (cur && cur->serial == o->serial) nvn_hm_del(&live, &k);
    else cur = NULL;
    plat_mutex_unlock(&live_lock);
    free(cur);
}

int nvn_tex_live_at(const void *mem, tex_t *out) {
    if (!mem) return 0;
    uint64_t k = (uintptr_t)mem;
    plat_mutex_lock_shared(&live_lock);
    const tex_t *cur = nvn_hm_get(&live, &k);
    if (cur) *out = *cur;
    plat_mutex_unlock_shared(&live_lock);
    return cur != NULL;
}

// Releases the back end's texture and the live entry of an initialized texture object.
static void tex_release(tex_t *o) {
    live_del(o);
    gfx_backend()->texture_release(o);
}

int nvn_tex_init_host(tex_t *o, const tex_builder_t *s) {
    if (o->magic == NVN_TEX_MAGIC && o->serial) {   // initialized again without Finalize: release the old serial
        NVN_LOG("texture %p initialized again without Finalize (serial %llu released)", (void *)o,
                (unsigned long long)o->serial);
        tex_release(o);
    }
    memset(o, 0, sizeof *o);
    o->magic = NVN_TEX_MAGIC;
    o->d = s->d;
    o->pool = s->pool;
    o->off = s->off;
    o->has_layout = s->has_layout;
    memcpy(o->layout, s->layout, 8);
    nvn_tex_layout(&o->d, &o->L);
    o->mem = s->pool && s->pool->mem ? s->pool->mem + s->off : NULL;
    if (s->pkg_data) {
        if (!o->mem || nvn_gpu_only((uintptr_t)o->mem))
            rt_fatal("nvn: packaged texture data without CPU-visible storage");
        memcpy(o->mem, s->pkg_data, (size_t)o->L.size);
        nvn_guest_written((uintptr_t)o->mem, o->L.size);
    }
    o->serial = nvn_new_serial();
    live_put(o);
    NVN_LOG("Texture %p %ux%ux%u lv%u fmt=%#x tgt=%d flags=%#x size=%#llx", (void *)o, o->d.width, o->d.height,
            o->d.depth, o->d.levels, o->d.format, o->d.target, o->d.flags, (unsigned long long)o->L.size);
    return 1;
}

// NVNboolean nvnTextureInitialize(NVNtexture *t, const NVNtextureBuilder *b)
NVN_API(nvnTextureInitialize) {
    ret_x(c, (uint64_t)nvn_tex_init_host(arg_p(c, 0), arg_p(c, 1)));
}
NVN_API(nvnTextureGetDeviceNVX) { ret_x(c, (uintptr_t)nvn_default_device()); }
// void nvnTextureFinalize(NVNtexture *t)
NVN_API(nvnTextureFinalize) {
    tex_t *o = arg_p(c, 0);
    if (o->magic == NVN_TEX_MAGIC && o->serial) tex_release(o);
    o->magic = 0;
}
#define CTX(c) ((const tex_t *)arg_p(c, 0))
NVN_API(nvnTextureGetStorageClass) { ret_x(c, storage_class(&CTX(c)->d)); }
NVN_API(nvnTextureGetFlags) { ret_x(c, (uint32_t)CTX(c)->d.flags); }
NVN_API(nvnTextureGetWidth) { ret_x(c, CTX(c)->d.width); }
NVN_API(nvnTextureGetHeight) { ret_x(c, CTX(c)->d.height); }
NVN_API(nvnTextureGetDepth) { ret_x(c, CTX(c)->d.depth); }
NVN_API(nvnTextureGetStorageSize) { ret_x(c, (uint32_t)(int)CTX(c)->L.size); }
// NVNboolean nvnTextureCompare(const NVNtexture *a, const NVNtexture *b)
NVN_API(nvnTextureCompare) {
    const tex_t *x = arg_p(c, 0), *y = arg_p(c, 1);
    ret_x(c, !memcmp(&x->d, &y->d, sizeof x->d) && x->mem == y->mem);
}
// int nvnTextureGetRawStorageClass(const NVNtexture *t): no prototype in nvn.h. Call sites compare the result with 1
// and set a status bit when it differs; the meaning is unverified, so 1.
NVN_API(nvnTextureGetRawStorageClass) { ret_x(c, 1); }

// ---------- Texture views
#undef VW
#define VW(c) ((view_t *)arg_p(c, 0))
NVN_API(nvnTextureViewSetDefaults) { memset(arg_p(c, 0), 0, sizeof(view_t)); }
NVN_API(nvnTextureViewSetLevels) {
    uint32_t base = (uint32_t)arg_x(c, 1), n = (uint32_t)arg_x(c, 2);
    if (base > 255 || n > 255) rt_fatal("nvn: texture view levels %d/%d", (int)base, (int)n);
    view_t *v = VW(c);
    v->set_levels = 1;
    v->base_level = (uint8_t)base;
    v->nlevels = (uint8_t)n;
}
NVN_API(nvnTextureViewSetLayers) {
    uint32_t first = (uint32_t)arg_x(c, 1), n = (uint32_t)arg_x(c, 2);
    if (first > 65535 || n > 65535) rt_fatal("nvn: texture view layers %d/%d", (int)first, (int)n);
    view_t *v = VW(c);
    v->set_layers = 1;
    v->min_layer = (uint16_t)first;
    v->nlayers = (uint16_t)n;
}
NVN_API(nvnTextureViewSetFormat) {
    uint32_t f = (uint32_t)arg_x(c, 1);
    if (f > 65535) rt_fatal("nvn: texture view format %d", (int)f);
    view_t *v = VW(c);
    v->set_format = 1;
    v->format = (uint16_t)f;
}
NVN_API(nvnTextureViewSetTarget) {
    uint32_t t = (uint32_t)arg_x(c, 1);
    if (t > 255) rt_fatal("nvn: texture view target %d", (int)t);
    view_t *v = VW(c);
    v->set_target = 1;
    v->target = (uint8_t)t;
}
// NVNboolean nvnTextureViewGetLayers(const NVNtextureView *v, int *min, int *n)
NVN_API(nvnTextureViewGetLayers) {
    const view_t *v = arg_p(c, 0);
    *(int *)arg_p(c, 1) = v->min_layer;
    *(int *)arg_p(c, 2) = v->nlayers;
    ret_x(c, v->set_layers);
}

uint64_t nvn_tex_view_offset(const tex_t *t, const view_t *v) {
    if (!v) return 0;
    uint64_t off = v->set_levels ? nvn_tex_level_offset(&t->d, v->base_level) : 0;
    if (v->set_layers) off += (uint64_t)v->min_layer * t->L.layer_size;
    return off;
}
// ptrdiff_t nvnTextureGetViewOffset(const NVNtexture *t, const NVNtextureView *v)
NVN_API(nvnTextureGetViewOffset) { ret_x(c, nvn_tex_view_offset(arg_p(c, 0), arg_p(c, 1))); }

// ---------- Texel access: the back end decodes the view's level and layer
// row / img: 0 means tightly packed
static void texel_strides(const tex_t *o, const NVNcopyRegion *r, uint64_t *row, uint64_t *img, const char *what) {
    int bw, bh, bpb = nvn_fmt_bpb(o->d.format, &bw, &bh);
    if (!bpb) rt_fatal("nvn: %s: unknown format %#x", what, o->d.format);
    uint64_t wb = (uint64_t)(((uint32_t)r->width + bw - 1) / bw) * bpb, hb = ((uint32_t)r->height + bh - 1) / bh;
    if (!*row) *row = wb;
    if (!*img) *img = *row * hb;
    if (*row < wb || *img < *row * hb) rt_fatal("nvn: %s: stride smaller than the region", what);
}
// void nvnTextureReadTexels[Strided](const NVNtexture *t, const NVNtextureView *v, const NVNcopyRegion *r, void *dst
// [, ptrdiff_t row, ptrdiff_t img])
static void read_texels(Cpu *c, int strided) {
    const tex_t *o = arg_p(c, 0);
    const NVNcopyRegion *r = arg_p(c, 2);
    uint64_t row = strided ? arg_x(c, 4) : 0, img = strided ? arg_x(c, 5) : 0;
    texel_strides(o, r, &row, &img, "ReadTexels");
    NVN_BLOCKING();
    gfx_backend()->read_texels(o, arg_p(c, 1), r, arg_p(c, 3), row, img);
}
// void nvnTextureWriteTexels[Strided](const NVNtexture *t, const NVNtextureView *v, const NVNcopyRegion *r, const void
// *src[, ptrdiff_t row, ptrdiff_t img])
static void write_texels(Cpu *c, int strided) {
    const tex_t *o = arg_p(c, 0);
    const view_t *v = arg_p(c, 1);
    const NVNcopyRegion *r = arg_p(c, 2);
    uint64_t row = strided ? arg_x(c, 4) : 0, img = strided ? arg_x(c, 5) : 0;
    texel_strides(o, r, &row, &img, "WriteTexels");
    if (v && v->set_format && v->format != o->d.format) rt_fatal("nvn: WriteTexels: format-reinterpreting view not supported");
    NVN_BLOCKING();
    gfx_backend()->write_texels(o, v, r, arg_p(c, 3), row, img);
}
NVN_API(nvnTextureReadTexels) { read_texels(c, 0); }
NVN_API(nvnTextureReadTexelsStrided) { read_texels(c, 1); }
NVN_API(nvnTextureWriteTexels) { write_texels(c, 0); }
NVN_API(nvnTextureWriteTexelsStrided) { write_texels(c, 1); }
// void nvnTexture{Flush,Invalidate}Texels(const NVNtexture *t, const NVNtextureView *v, const NVNcopyRegion *r): texel
// access is coherent
NVN_API(nvnTextureFlushTexels) { (void)c; }
NVN_API(nvnTextureInvalidateTexels) { (void)c; }

// ---------- Samplers
#define SB(c) (&((samp_builder_t *)arg_p(c, 0))->p)
// void nvnSamplerBuilderSetDefaults(NVNsamplerBuilder *b): keeps the device; GL defaults
NVN_API(nvnSamplerBuilderSetDefaults) {
    samp_builder_t *b = arg_p(c, 0);
    NVNdevice *dev = b->dev;
    memset(b, 0, sizeof *b);
    b->dev = dev;
    samp_par *o = &b->p;
    o->minf = NVN_MIN_FILTER_NEAREST_MIPMAP_LINEAR;
    o->magf = NVN_MAG_FILTER_LINEAR;
    o->ws = o->wt = o->wr = NVN_WRAP_MODE_REPEAT;
    o->cmp_func = NVN_COMPARE_FUNC_LESS;
    o->lod_min = -1000.f;
    o->lod_max = 1000.f;
    o->aniso = 1.f;
}
NVN_API(nvnSamplerBuilderSetDevice) { ((samp_builder_t *)arg_p(c, 0))->dev = arg_p(c, 1); }
NVN_API(nvnSamplerBuilderSetMinMagFilter) {
    samp_par *p = SB(c);
    p->minf = (uint8_t)arg_x(c, 1);
    p->magf = (uint8_t)arg_x(c, 2);
}
NVN_API(nvnSamplerBuilderSetWrapMode) {
    samp_par *p = SB(c);
    p->ws = (uint8_t)arg_x(c, 1);
    p->wt = (uint8_t)arg_x(c, 2);
    p->wr = (uint8_t)arg_x(c, 3);
}
// void nvnSamplerBuilderSetLodClamp(NVNsamplerBuilder *b, float min, float max): the floats arrive in v0, v1
NVN_API(nvnSamplerBuilderSetLodClamp) {
    samp_par *p = SB(c);
    p->lod_min = arg_s(c, 0);
    p->lod_max = arg_s(c, 1);
}
NVN_API(nvnSamplerBuilderSetLodBias) { SB(c)->lod_bias = arg_s(c, 0); }
NVN_API(nvnSamplerBuilderSetCompare) {
    samp_par *p = SB(c);
    p->cmp_mode = (uint8_t)arg_x(c, 1);
    p->cmp_func = (uint8_t)arg_x(c, 2);
}
NVN_API(nvnSamplerBuilderSetBorderColor) { memcpy(SB(c)->border, arg_p(c, 1), 16); }
NVN_API(nvnSamplerBuilderSetMaxAnisotropy) { SB(c)->aniso = arg_s(c, 0); }
NVN_API(nvnSamplerBuilderSetLodSnap) { SB(c)->lod_snap = arg_s(c, 0); }   // stored for queries; no host equivalent
// void nvnSamplerBuilderGetMinMagFilter(const NVNsamplerBuilder *b, NVNminFilter *min, NVNmagFilter *mag)
NVN_API(nvnSamplerBuilderGetMinMagFilter) {
    const samp_par *p = SB(c);
    *(uint32_t *)arg_p(c, 1) = p->minf;
    *(uint32_t *)arg_p(c, 2) = p->magf;
}
// void nvnSamplerBuilderGetWrapMode(const NVNsamplerBuilder *b, NVNwrapMode *s, NVNwrapMode *t, NVNwrapMode *r)
NVN_API(nvnSamplerBuilderGetWrapMode) {
    const samp_par *p = SB(c);
    *(uint32_t *)arg_p(c, 1) = p->ws;
    *(uint32_t *)arg_p(c, 2) = p->wt;
    *(uint32_t *)arg_p(c, 3) = p->wr;
}
NVN_API(nvnSamplerBuilderSetReductionFilter) {
    uint32_t r = (uint32_t)arg_x(c, 1);
    if (r > 2) rt_fatal("nvn: invalid sampler reduction %u", r);
    SB(c)->reduction = (uint8_t)r;
}
NVN_API(nvnSamplerBuilderGetReductionFilter) { ret_x(c, SB(c)->reduction); }
NVN_API(nvnSamplerGetReductionFilter) { ret_x(c, ((const samp_t *)arg_p(c, 0))->p.reduction); }
// NVNboolean nvnSamplerInitialize(NVNsampler *s, const NVNsamplerBuilder *b)
NVN_API(nvnSamplerInitialize) {
    samp_t *o = arg_p(c, 0);
    o->magic = NVN_SAMP_MAGIC;
    o->p = ((const samp_builder_t *)arg_p(c, 1))->p;
    ret_x(c, 1);
}
NVN_API(nvnSamplerFinalize) { ((samp_t *)arg_p(c, 0))->magic = 0; }

// ---------- Programs
// NVNboolean nvnProgramInitialize(NVNprogram *p, NVNdevice *d)
NVN_API(nvnProgramInitialize) {
    prog_t *o = arg_p(c, 0);
    memset(o, 0, sizeof *o);
    o->magic = NVN_PROG_MAGIC;
    ret_x(c, 1);
}
static void prog_release(prog_t *o) {
    if (o->serial) gfx_backend()->program_release(o);
    o->serial = 0;
    free(o->owned_control);
    o->owned_control = NULL;
}
// void nvnProgramFinalize(NVNprogram *p)
NVN_API(nvnProgramFinalize) {
    prog_t *o = arg_p(c, 0);
    prog_release(o);
    o->magic = 0;
}
static int prog_set_shaders(prog_t *o, int n, const NVNshaderData *sd) {
    if (n < 0 || n > 6 || (n && !sd)) {
        rt_log("nvn: ProgramSetShaders with %d stages at %p", n, (const void *)sd);
        return 0;
    }
    NVNshaderData next[6] = {0};
    uint8_t *owned = NULL;
    if (n) memcpy(next, sd, (size_t)n * sizeof *sd);
    for (int i = 0; i < n; i++) {   // NVN 2 stages are lowered to the NVN 1 shape (nvn2_lower.cpp)
        const uint8_t *ctl = next[i].control, *code = (const uint8_t *)(uintptr_t)next[i].data, *nctl, *ncode;
        gfx_shader_nvn2_dump(ctl, code);   // only with DKB_SHADER_DUMP
        if (gfx_shader_is_nvn2(ctl) && nvn2_lower(ctl, code, &nctl, &ncode))
            next[i] = (NVNshaderData){(NVNbufferAddress)(uintptr_t)ncode, nctl};
        ctl = next[i].control;
        code = (const uint8_t *)(uintptr_t)next[i].data;
        // Raw NVN2 controls have a different compact layout. Only the host's
        // explicitly tagged legacy-shaped controls are copied here.
        if (!ctl || !code || gfx_shader_is_nvn2(ctl) ||
            memcmp(ctl + NVN_GEOMETRY_CONTROL_OFFSET, "TKGSMETA", 8)) continue;
        uint32_t length = nvn_geometry_control_u32(ctl + 0x704);
        if (nvn_geometry_control_get(ctl, 0x880, code, length, NULL) != 1) goto fail;
        if (!owned && !(owned = malloc((size_t)n * 0x880))) goto fail;
        memcpy(owned + (size_t)i * 0x880, ctl, 0x880);
        next[i].control = owned + (size_t)i * 0x880;
    }
    // Prepare first: sd may alias the old stage list or its owned controls.
    // The back end drains replay before the old snapshot is freed.
    prog_release(o);
    o->nstage = (uint32_t)n;
    memcpy(o->sd, next, sizeof next);
    o->owned_control = owned;
    o->serial = nvn_new_serial();
    NVN_LOG("ProgramSetShaders %p n=%d data0=%#llx", (void *)o, n, n ? (unsigned long long)next[0].data : 0ull);
    return 1;
fail:
    free(owned);
    return 0;
}
// NVNboolean nvnProgramSetShaders(NVNprogram *p, int n, const NVNshaderData *sd)
NVN_API(nvnProgramSetShaders) {
    NVN_BLOCKING();
    ret_x(c, prog_set_shaders(arg_p(c, 0), (int)arg_x(c, 1), arg_p(c, 2)));
}
// ---- NVN 2 program builder (Donkey Kong Bananza). The game zeroes a 0x80-byte NVNprogramBuilder on the stack, calls
// SetDefaults, SetDevice and SetShaders(b, n, NVNshaderData[n]) and then nvnProgramInitializeFromBuilder(program, b)
// (main+0x88be28 sub_710088BDCC; programs 0xa0 apart). The builder keeps its own copy of the stage list, so the
// initialize step is NVN 1's Initialize + SetShaders.
#define NVN_PROG_BUILDER_MAGIC 0x50424e32u   // "2NBP"
typedef struct {
    uint32_t magic, nstage;
    void *dev;
    const NVNshaderData *sd_ptr;
    NVNshaderData sd[6];
    uint16_t linkage_count, sample_shading;
    uint8_t rt_flags, max_trace_depth, max_callable_depth, pad;
} prog_builder_t;
_Static_assert(sizeof(prog_builder_t) <= 0x80, "NVNprogramBuilder is 0x80 bytes in Bananza");
static prog_builder_t *prog_builder(Cpu *c, const char *fn) {
    prog_builder_t *b = arg_p(c, 0);
    if (!b) rt_fatal("nvn: %s: null program builder", fn);
    return b;
}
// void nvnProgramBuilderSetDefaults(NVNprogramBuilder *b)
NVN_API(nvnProgramBuilderSetDefaults) {
    prog_builder_t *b = prog_builder(c, "ProgramBuilderSetDefaults");
    void *dev = b->magic == NVN_PROG_BUILDER_MAGIC ? b->dev : NULL;   // like the other builders, keep the device
    memset(b, 0, sizeof *b);
    b->magic = NVN_PROG_BUILDER_MAGIC;
    b->dev = dev;
}
// void nvnProgramBuilderSetDevice(NVNprogramBuilder *b, NVNdevice *d), NVNdevice *...GetDevice(const ... *b)
NVN_API(nvnProgramBuilderSetDevice) { prog_builder(c, "ProgramBuilderSetDevice")->dev = arg_p(c, 1); }
NVN_API(nvnProgramBuilderGetDevice) { ret_x(c, (uint64_t)(uintptr_t)prog_builder(c, "ProgramBuilderGetDevice")->dev); }
// void nvnProgramBuilderSetShaders(NVNprogramBuilder *b, int n, const NVNshaderData *sd)
NVN_API(nvnProgramBuilderSetShaders) {
    prog_builder_t *b = prog_builder(c, "ProgramBuilderSetShaders");
    int n = (int)arg_x(c, 1);
    const NVNshaderData *sd = arg_p(c, 2);
    if (n < 0 || n > 6 || (n && !sd)) rt_fatal("nvn: ProgramBuilderSetShaders with %d stages at %p", n, (const void *)sd);
    b->nstage = (uint32_t)n;
    b->sd_ptr = sd;
    if (n) memcpy(b->sd, sd, (size_t)n * sizeof *sd);
}
// int nvnProgramBuilderGetShaderCount(const NVNprogramBuilder *b), const NVNshaderData *...GetShaders(const ... *b)
NVN_API(nvnProgramBuilderGetShaderCount) { ret_x(c, prog_builder(c, "ProgramBuilderGetShaderCount")->nstage); }
NVN_API(nvnProgramBuilderGetShaders) {
    const prog_builder_t *b = prog_builder(c, "ProgramBuilderGetShaders");
    ret_x(c, (uint64_t)(uintptr_t)(b->sd_ptr ? b->sd_ptr : (b->nstage ? b->sd : NULL)));
}
// Per-sample shading, debug data hashes, subroutine linkage and ray-tracing modules/limits: the Vulkan path has no use
// for them yet; setters store or log so matching getters stay coherent.
NVN_API(nvnProgramBuilderSetSampleShading) {
    prog_builder(c, "ProgramBuilderSetSampleShading")->sample_shading = (uint16_t)arg_x(c, 1);
    NVN_LOG("ProgramBuilderSetSampleShading %d", (int)arg_x(c, 1));
}
NVN_API(nvnProgramBuilderGetSampleShading) { ret_x(c, prog_builder(c, "ProgramBuilderGetSampleShading")->sample_shading); }
NVN_API(nvnProgramBuilderSetDebugDataHashes) { (void)c; }
NVN_API(nvnProgramBuilderGetDebugDataHashes) { ret_x(c, 0); }
NVN_API(nvnProgramBuilderSetSubroutineLinkage) {
    prog_builder(c, "ProgramBuilderSetSubroutineLinkage")->linkage_count = (uint16_t)arg_x(c, 1);
    NVN_LOG("ProgramBuilderSetSubroutineLinkage n=%d %p", (int)arg_x(c, 1), arg_p(c, 2));
}
NVN_API(nvnProgramBuilderGetSubroutineLinkageCount) { ret_x(c, prog_builder(c, "ProgramBuilderGetSubroutineLinkageCount")->linkage_count); }
NVN_API(nvnProgramBuilderGetSubroutineLinkage) { ret_x(c, 0); }
NVN_API(nvnProgramBuilderSetRayTracingModules) { NVN_LOG("ProgramBuilderSetRayTracingModules %p", arg_p(c, 1)); }
NVN_API(nvnProgramBuilderSetProgramRayTracingFlags) { prog_builder(c, "ProgramBuilderSetProgramRayTracingFlags")->rt_flags = (uint8_t)arg_x(c, 1); }
NVN_API(nvnProgramBuilderGetProgramRayTracingFlags) { ret_x(c, prog_builder(c, "ProgramBuilderGetProgramRayTracingFlags")->rt_flags); }
NVN_API(nvnProgramBuilderSetMaxTraceRecursionDepth) { prog_builder(c, "ProgramBuilderSetMaxTraceRecursionDepth")->max_trace_depth = (uint8_t)arg_x(c, 1); }
NVN_API(nvnProgramBuilderGetMaxTraceRecursionDepth) { ret_x(c, prog_builder(c, "ProgramBuilderGetMaxTraceRecursionDepth")->max_trace_depth); }
NVN_API(nvnProgramBuilderSetMaxCallableRecursionDepth) { prog_builder(c, "ProgramBuilderSetMaxCallableRecursionDepth")->max_callable_depth = (uint8_t)arg_x(c, 1); }
NVN_API(nvnProgramBuilderGetMaxCallableRecursionDepth) { ret_x(c, prog_builder(c, "ProgramBuilderGetMaxCallableRecursionDepth")->max_callable_depth); }
NVN_API(nvnProgramGetScratchBytesPerWarp) { ret_x(c, 0); }
NVN_API(nvnProgramGetDeviceComputeMemorySize) { ret_x(c, 0); }
NVN_API(nvnProgramGetShaderGroupHandle) { ret_x(c, 0); }
// NVNboolean nvnProgramInitializeFromBuilder(NVNprogram *p, const NVNprogramBuilder *b)
NVN_API(nvnProgramInitializeFromBuilder) {
    NVN_BLOCKING();
    prog_t *o = arg_p(c, 0);
    const prog_builder_t *b = arg_p(c, 1);
    if (!o || !b || b->magic != NVN_PROG_BUILDER_MAGIC) rt_fatal("nvn: ProgramInitializeFromBuilder(%p, %p)", (void *)o, (const void *)b);
    memset(o, 0, sizeof *o);
    o->magic = NVN_PROG_MAGIC;
    ret_x(c, prog_set_shaders(o, (int)b->nstage, b->sd));
}

// NVNboolean nvnProgramSetShadersExt(NVNprogram *p, int n, const NVNshaderDataExt *sd): no prototype in nvn.h; the
// entries are {data, control, reserved} (0x18 bytes, reserved observed 0)
typedef struct { NVNbufferAddress data; const void *control; uint64_t reserved; } shader_data_ext;
_Static_assert(sizeof(shader_data_ext) == 0x18, "NVNshaderDataExt stride");
NVN_API(nvnProgramSetShadersExt) {
    NVN_BLOCKING();
    prog_t *o = arg_p(c, 0);
    int n = (int)arg_x(c, 1);
    const shader_data_ext *sd = arg_p(c, 2);
    if (n < 0 || n > 6 || (n && !sd)) {
        rt_log("nvn: ProgramSetShadersExt with %d stages at %p", n, (const void *)sd);
        ret_x(c, 0);
        return;
    }
    NVNshaderData plain[6];
    for (int i = 0; i < n; i++) {
        if (sd[i].reserved)
            rt_fatal("nvn: ProgramSetShadersExt: unknown non-zero field %#llx in stage %d", (unsigned long long)sd[i].reserved, i);
        plain[i] = (NVNshaderData){sd[i].data, sd[i].control};
    }
    ret_x(c, prog_set_shaders(o, n, plain));
}

// ---------- State objects: packed in place (nvn_obj.h)
#define ST(T, c) ((T *)arg_p(c, 0))
NVN_API(nvnBlendStateSetDefaults) {
    *ST(blend_st, c) = (blend_st){0, NVN_BLEND_FUNC_ONE, NVN_BLEND_FUNC_ZERO, NVN_BLEND_FUNC_ONE, NVN_BLEND_FUNC_ZERO,
                                  NVN_BLEND_EQUATION_ADD, NVN_BLEND_EQUATION_ADD};
}
NVN_API(nvnBlendStateSetBlendTarget) { ST(blend_st, c)->target = (uint32_t)arg_x(c, 1); }
NVN_API(nvnBlendStateSetBlendFunc) {
    blend_st *o = ST(blend_st, c);
    o->src_rgb = (uint32_t)arg_x(c, 1);
    o->dst_rgb = (uint32_t)arg_x(c, 2);
    o->src_a = (uint32_t)arg_x(c, 3);
    o->dst_a = (uint32_t)arg_x(c, 4);
}
NVN_API(nvnBlendStateSetBlendEquation) {
    blend_st *o = ST(blend_st, c);
    o->eq_rgb = (uint32_t)arg_x(c, 1);
    o->eq_a = (uint32_t)arg_x(c, 2);
}
NVN_API(nvnColorStateSetDefaults) { *ST(color_st, c) = (color_st){0, NVN_LOGIC_OP_COPY, NVN_ALPHA_FUNC_ALWAYS}; }
// void nvnColorStateSetBlendEnable(NVNcolorState *s, int index, NVNboolean enable)
NVN_API(nvnColorStateSetBlendEnable) {
    color_st *o = ST(color_st, c);
    int i = (int)arg_x(c, 1);
    if (i < 0 || i > 7) return;
    o->blend_en = nvn_arg_bool(c, 2) ? (o->blend_en | 1u << i) : (o->blend_en & ~(1u << i));
}
NVN_API(nvnChannelMaskStateSetDefaults) { ST(chmask_st, c)->mask = 0xffffffffu; }
// void nvnChannelMaskStateSetChannelMask(NVNchannelMaskState *s, int index, NVNboolean r, g, b, a)
NVN_API(nvnChannelMaskStateSetChannelMask) {
    int i = (int)arg_x(c, 1);
    if (i < 0 || i > 7) return;
    uint32_t m = (nvn_arg_bool(c, 2) ? 1u : 0) | (nvn_arg_bool(c, 3) ? 2u : 0) | (nvn_arg_bool(c, 4) ? 4u : 0) |
                 (nvn_arg_bool(c, 5) ? 8u : 0);
    chmask_st *o = ST(chmask_st, c);
    o->mask = (o->mask & ~(0xfu << (4 * i))) | m << (4 * i);
}
NVN_API(nvnMultisampleStateSetDefaults) {
    memset(arg_p(c, 0), 0, sizeof(ms_st));
    ST(ms_st, c)->enable = 1;
}
NVN_API(nvnMultisampleStateSetMultisampleEnable) { ST(ms_st, c)->enable = nvn_arg_bool(c, 1) != 0; }
NVN_API(nvnMultisampleStateSetSamples) { ST(ms_st, c)->samples = (uint8_t)arg_x(c, 1); }
NVN_API(nvnMultisampleStateSetAlphaToCoverageEnable) { ST(ms_st, c)->a2c = nvn_arg_bool(c, 1) != 0; }
NVN_API(nvnMultisampleStateSetSampleLocationsEnable) { ST(ms_st, c)->sl_en = nvn_arg_bool(c, 1) != 0; }
// void nvnMultisampleStateSetSampleLocations(NVNmultisampleState *s, int start, int n, const float *v): programmable
// sample positions are not replayed
NVN_API(nvnMultisampleStateSetSampleLocations) { (void)c; }
NVN_API(nvnPolygonStateSetDefaults) {
    *ST(poly_st, c) = (poly_st){NVN_FACE_NONE, NVN_FRONT_FACE_CCW, NVN_POLYGON_MODE_FILL, 0};
}
NVN_API(nvnPolygonStateSetCullFace) { ST(poly_st, c)->cull = (uint32_t)arg_x(c, 1); }
NVN_API(nvnPolygonStateSetFrontFace) { ST(poly_st, c)->front = (uint32_t)arg_x(c, 1); }
NVN_API(nvnPolygonStateSetPolygonMode) { ST(poly_st, c)->mode = (uint32_t)arg_x(c, 1); }
NVN_API(nvnPolygonStateSetPolygonOffsetEnables) { ST(poly_st, c)->offset_en = (uint32_t)arg_x(c, 1); }
NVN_API(nvnDepthStencilStateSetDefaults) {
    *ST(ds_st, c) = (ds_st){0, 1, NVN_DEPTH_FUNC_LESS, 0, NVN_STENCIL_FUNC_ALWAYS, NVN_STENCIL_FUNC_ALWAYS,
                            NVN_STENCIL_OP_KEEP, NVN_STENCIL_OP_KEEP, NVN_STENCIL_OP_KEEP,
                            NVN_STENCIL_OP_KEEP, NVN_STENCIL_OP_KEEP, NVN_STENCIL_OP_KEEP};
}
NVN_API(nvnDepthStencilStateSetDepthTestEnable) { ST(ds_st, c)->dt = nvn_arg_bool(c, 1) != 0; }
NVN_API(nvnDepthStencilStateSetDepthWriteEnable) { ST(ds_st, c)->dw = nvn_arg_bool(c, 1) != 0; }
NVN_API(nvnDepthStencilStateSetDepthFunc) { ST(ds_st, c)->df = (uint32_t)arg_x(c, 1); }
NVN_API(nvnDepthStencilStateSetStencilTestEnable) { ST(ds_st, c)->st = nvn_arg_bool(c, 1) != 0; }
// void nvnDepthStencilStateSetStencilFunc(NVNdepthStencilState *s, NVNface face, NVNstencilFunc func)
NVN_API(nvnDepthStencilStateSetStencilFunc) {
    ds_st *o = ST(ds_st, c);
    uint32_t face = (uint32_t)arg_x(c, 1), fn = (uint32_t)arg_x(c, 2);
    if (face & NVN_FACE_FRONT) o->sf_f = fn;
    if (face & NVN_FACE_BACK) o->sf_b = fn;
}
// void nvnDepthStencilStateSetStencilOp(NVNdepthStencilState *s, NVNface face, NVNstencilOp fail, zfail, zpass)
NVN_API(nvnDepthStencilStateSetStencilOp) {
    ds_st *o = ST(ds_st, c);
    uint32_t face = (uint32_t)arg_x(c, 1), fail = (uint32_t)arg_x(c, 2), zfail = (uint32_t)arg_x(c, 3),
             zpass = (uint32_t)arg_x(c, 4);
    if (face & NVN_FACE_FRONT) { o->fail_f = fail; o->zfail_f = zfail; o->zpass_f = zpass; }
    if (face & NVN_FACE_BACK) { o->fail_b = fail; o->zfail_b = zfail; o->zpass_b = zpass; }
}
NVN_API(nvnVertexAttribStateSetDefaults) { *ST(va_st, c) = (va_st){0, 0, 0}; }
// void nvnVertexAttribStateSetFormat(NVNvertexAttribState *s, NVNformat format, ptrdiff_t offset)
NVN_API(nvnVertexAttribStateSetFormat) {
    int64_t off = (int64_t)arg_x(c, 2);
    if (off < 0 || off >= (1 << 19)) rt_fatal("nvn: vertex attribute offset %lld outside the packed range", (long long)off);
    va_st *o = ST(va_st, c);
    o->fmt = (uint32_t)arg_x(c, 1);
    o->offset = (uint32_t)off;
}
NVN_API(nvnVertexAttribStateSetStreamIndex) { ST(va_st, c)->stream = (uint32_t)arg_x(c, 1); }
NVN_API(nvnVertexStreamStateSetDefaults) { *ST(vs_st, c) = (vs_st){0, 0}; }
NVN_API(nvnVertexStreamStateSetStride) { ST(vs_st, c)->stride = (uint32_t)arg_x(c, 1); }
NVN_API(nvnVertexStreamStateSetDivisor) { ST(vs_st, c)->divisor = (uint32_t)arg_x(c, 1); }

// ---------- Windows
#define WB(c) ((win_builder_t *)arg_p(c, 0))
#define WN(c) ((win_t *)arg_p(c, 0))
NVN_API(nvnWindowBuilderSetDefaults) {
    win_builder_t *b = WB(c);
    NVNdevice *dev = b->dev;
    memset(b, 0, sizeof *b);
    b->dev = dev;
    b->interval = 1;
}
NVN_API(nvnWindowBuilderSetDevice) { WB(c)->dev = arg_p(c, 1); }
NVN_API(nvnWindowBuilderSetNativeWindow) { WB(c)->native = arg_p(c, 1); }
// void nvnWindowBuilderSetTextures(NVNwindowBuilder *b, int n, NVNtexture *const *textures)
NVN_API(nvnWindowBuilderSetTextures) {
    win_builder_t *b = WB(c);
    int n = (int)arg_x(c, 1);
    NVNtexture *const *t = arg_p(c, 2);
    if (n < 0 || n > 4 || (n && !t)) rt_fatal("nvn: WindowBuilderSetTextures with %d textures at %p", n, (const void *)t);
    b->ntex = n;
    for (int i = 0; i < n; i++) b->tex[i] = t[i];
}
// TOTK sets two active images; the limit bounds what WindowAcquireTexture hands out. No prototype in nvn.h.
NVN_API(nvnWindowBuilderSetNumActiveTextures) {
    int n = (int)arg_x(c, 1);
    if (n < 2 || n > 4) rt_fatal("nvn: unsupported active texture count %d", n);
    WB(c)->active = n;
}
NVN_API(nvnWindowBuilderGetNumActiveTextures) {
    const win_builder_t *b = WB(c);
    ret_x(c, (uint32_t)(b->active ? b->active : b->ntex));
}
NVN_API(nvnWindowSetNumActiveTextures) {
    win_t *w = WN(c);
    int n = (int)arg_x(c, 1);
    if (n < 2 || n > w->ntex) rt_fatal("nvn: invalid active window texture count %d", n);
    w->active = n;
}
NVN_API(nvnWindowGetNumActiveTextures) {
    const win_t *w = WN(c);
    ret_x(c, (uint32_t)(w->active ? w->active : w->ntex));
}
NVN_API(nvnWindowBuilderSetPresentInterval) { WB(c)->interval = (int)arg_x(c, 1); }
// NVNboolean nvnWindowInitialize(NVNwindow *w, const NVNwindowBuilder *b)
NVN_API(nvnWindowInitialize) {
    win_t *o = arg_p(c, 0);
    const win_builder_t *s = arg_p(c, 1);
    memset(o, 0, sizeof *o);
    o->magic = NVN_WIN_MAGIC;
    o->native = s->native;
    o->ntex = s->ntex;
    o->interval = s->interval;
    o->active = s->active ? s->active : s->ntex;
    if (o->ntex < 2 || o->ntex > 4 || o->active < 2 || o->active > o->ntex) {
        rt_log("nvn: WindowInitialize with %d textures, %d active", o->ntex, o->active);
        ret_x(c, 0);
        return;
    }
    memcpy(o->tex, s->tex, sizeof o->tex);
    stereo_window_textures(o->ntex, (const void *const *)o->tex);
    const tex_t *t0 = (const tex_t *)o->tex[0];
    NVN_LOG("WindowInitialize %d textures, interval %d, first %ux%u format %#x", o->ntex, o->interval,
            t0 ? t0->d.width : 0, t0 ? t0->d.height : 0, t0 ? t0->d.format : 0);
    if (t0) res_record_game_surface(t0->d.width, t0->d.height, 0, 0, (int)t0->d.width, (int)t0->d.height);
    ret_x(c, 1);
}
// void nvnWindowFinalize(NVNwindow *w): nothing to release (MNG lists it in g_nops)
NVN_API(nvnWindowFinalize) { (void)c; }
NVN_API(nvnWindowSetPresentInterval) {
    win_t *o = WN(c);
    int v = (int)arg_x(c, 1);
    if (o->interval != v) NVN_LOG("present interval %d -> %d", o->interval, v);
    o->interval = v;
}
static void mtf_clamp_crop(const tex_t *t, int crop[4]) {
    const RtGameProfile *gp = game_profile();
    if (!gp || !gp->short_name || strcmp(gp->short_name, "mtf") != 0 || !t) return;
    uint32_t tw = 0, th = 0;
    res_mtf_target(&tw, &th);
    if (tw > 0 && th > 0 && tw <= t->d.width && th <= t->d.height) {
        crop[0] = 0;
        crop[1] = 0;
        crop[2] = (int)tw;
        crop[3] = (int)th;
    }
}

// void nvnWindowSetCrop(NVNwindow *w, int x, int y, int w, int h)
NVN_API(nvnWindowSetCrop) {
    win_t *o = WN(c);
    int v[4] = {(int)arg_x(c, 1), (int)arg_x(c, 2), (int)arg_x(c, 3), (int)arg_x(c, 4)};
    const tex_t *t0 = (const tex_t *)o->tex[0];
    if (game_profile_has(GAME_QUIRK_TOTK_PATCH_RES) && t0 && t0->d.width > 0 && t0->d.height > 0) {
        unsigned want[2] = {0};
        res_wanted(want);
        if (want[0] > 1920 && v[2] <= 1920 && v[3] <= 1080 && t0->d.width >= want[0] && v[0] == 0 && v[1] == 0) {
            v[2] = (int)t0->d.width;
            v[3] = (int)t0->d.height;
        }
    }
    mtf_clamp_crop(t0, v);
    if (memcmp(o->crop, v, sizeof v)) NVN_LOG("WindowCrop %d,%d %dx%d", v[0], v[1], v[2], v[3]);
    memcpy(o->crop, v, sizeof v);
    res_record_game_surface(t0 ? t0->d.width : 0, t0 ? t0->d.height : 0, v[0], v[1], v[2], v[3]);
}

// ---------- Present pacing
// The vsync thread ticks at a fixed 60 Hz whatever the monitor does, so one game frame lasts `interval` ticks. With
// the real-time frame step (frame_rate.c) game speed does not depend on the interval, so a frame is shown when it is
// ready, at most at the frame limit (TOTK_FPS_LIMIT: 30 to 360 per second or the monitor's rate): holding it to the
// 2nd or 3rd tick would only add latency and 50 ms frames.
#define VSYNC_HZ 60ull
static uint64_t present_period(const win_t *o) {
    if (frame_step_realtime()) return frame_step_cap_ns();
    return (o->interval > 0 ? (uint64_t)o->interval : 1ull) * 1000000000ull / VSYNC_HZ;
}

// MacNativeGames nvn_pace.h: the present slot is the previous slot plus one period. Early: wait for the slot. Late by
// less than a period: present at once and keep the phase. Behind by a period or more: restart from now, no catch-up
// burst. Returns the ns to wait.
static uint64_t pace(uint64_t *target, uint64_t now, uint64_t period) {
    if (!period || !*target) { *target = now; return 0; }
    uint64_t next = *target + period;
    if (now <= next) { *target = next; return next - now; }
    *target = now - next < period ? next : now;
    return 0;
}

static void sleep_until(uint64_t deadline) {
    uint64_t now = kern_now_ns();
    if (now >= deadline) return;
    // High-resolution waitable timer to 1 ms before deadline, then brief yield/pause spin to avoid Windows Sleep()
    // 1-2 ms overshoot that produces 18-20 ms (~55 fps) frame-time dips on 60 fps titles.
    if (deadline > now + 1500000ull) plat_wait_ns(deadline - now - 1000000ull);
    for (;;) {
        now = kern_now_ns();
        if (now >= deadline) return;
        if (deadline - now > 200000ull) plat_yield();
        else plat_pause();
    }
}

// NVNwindowAcquireTextureResult nvnWindowAcquireTexture(NVNwindow *w, NVNsync *s, int *index): blocks here, not in the
// present, until the image's previous present plus one period has passed (the game often presents with a lock held).
// That is the time the next frame goes to the display, so the image is free as soon as that time is reached.
NVN_API(nvnWindowAcquireTexture) {
    win_t *o = arg_p(c, 0);
    sync_t *s = arg_p(c, 1);
    int *out = arg_p(c, 2);
    NVN_BLOCKING();
    int idx = o->active ? o->next++ % o->active : 0;
    *out = idx;
    uint64_t at = idx < 4 ? o->avail[idx] : 0;
    if (at) {
        uint64_t p0 = perf_begin();
        sleep_until(at);
        perf_end(PERF_PACE, p0);
    }
    gfx_frame_start();
    // The sync means "the display no longer reads this image". Presents are copies queued in submit order, so it is
    // already satisfied: fenced = 3 with fence 0.
    if (s) {
        s->fenced = 3;
        s->fence = 0;
    }
    ret_x(c, NVN_WINDOW_ACQUIRE_TEXTURE_RESULT_SUCCESS);
}

// void nvnQueuePresentTexture(NVNqueue *q, NVNwindow *w, int index): queues the copy and returns at once. The display
// time comes from the pacer: the back end's present thread holds the host present until then (back-edge pacing, as the
// Switch's display flips at vblank), so the present cadence does not follow the replay time; one period later the
// image is free for the next acquire. Added latency: the slack of the frame (period minus its work), as on the Switch.
NVN_API(nvnQueuePresentTexture) {
    win_t *o = arg_p(c, 1);
    int idx = (int)arg_x(c, 2);
    movie_tick(c);   // ov_movie.c: hand over decoded movie frames that are due; needs the core, so before the wait
    NVN_BLOCKING();
    if (o->magic != NVN_WIN_MAGIC || idx < 0 || idx >= o->ntex || idx >= 4 || !o->tex[idx])
        rt_fatal("nvn: QueuePresentTexture of image %d on window %p", idx, (void *)o);
    o->presents++;
    const tex_t *t = (const tex_t *)o->tex[idx];
    int crop[4];
    memcpy(crop, o->crop, sizeof crop);
    mtf_clamp_crop(t, crop);
    if (crop[2] > 0 && crop[3] > 0)
        res_record_game_surface(t->d.width, t->d.height, crop[0], crop[1], crop[2], crop[3]);
    uint64_t period = present_period(o), now = kern_now_ns();
    uint64_t slot = now + pace(&o->pace, now, period);
    gfx_frame_end_sim();
    gfx_backend()->present(t, crop, slot);
    o->ticket[idx] = o->presents;
    // Anchor image availability to the phase-locked pacer grid (o->pace + period) rather than (slot + period):
    // when a single frame arrives slightly late (now > next, so slot == now while o->pace keeps phase at next),
    // using slot ratchets every subsequent acquire deadline forward by the overshoot, drifting 60 Hz down to ~59.8 Hz.
    o->avail[idx] = (o->pace ? o->pace : slot) + period;
    frame_step_present(slot, o->interval);   // frame_rate.c: the real-time step follows the display times
    rt_frame_presented(t, crop, o->presents);
}

// ---------- Native images (nn::gs::NativeImageHandle -> linear NVNtexture for decode-to-texture video)
__attribute__((weak)) int codec_native_image_query(uint32_t handle, uint32_t *w, uint32_t *h, uint8_t **guest_buf,
                                                     size_t *guest_size) {
    (void)handle, (void)w, (void)h, (void)guest_buf, (void)guest_size;
    return 0;
}
__attribute__((weak)) void codec_native_image_attach(uint32_t handle, uint8_t *mem, size_t size, uint32_t w,
                                                     uint32_t h, uint32_t stride, int format) {
    (void)handle, (void)mem, (void)size, (void)w, (void)h, (void)stride, (void)format;
}
__attribute__((weak)) void codec_native_image_detach(uint32_t handle, const uint8_t *mem) {
    (void)handle, (void)mem;
}

#define NVN_NATIVE_IMG_MAGIC MAGIC('N', 'I', 'M', 'G')
typedef struct {
    NVNdevice *dev;    // +0x00
    uint32_t handle;   // +0x08
    uint32_t perm;     // +0x0c
    uint32_t format;   // +0x10
} native_img_builder_t;

typedef struct {
    uint32_t magic, handle, perm, format;
    NVNdevice *dev;
    uint32_t width, height, stride, pad;
    uint8_t *buf;
    size_t buf_size;
    int owns_buf, pool_init;
    pool_t pool;
} native_img_t;
_Static_assert(sizeof(native_img_t) <= 0x1a0, "native_img_t must fit SDK NVNnativeImage (0x1a0 bytes)");

static void native_img_release(native_img_t *ni) {
    if (!ni || ni->magic != NVN_NATIVE_IMG_MAGIC) return;
    codec_native_image_detach(ni->handle, ni->buf);
    if (ni->pool_init) nvn_pool_fini_host(&ni->pool);
    if (ni->owns_buf && ni->buf) mem_kernel_free(ni->buf, ni->buf_size);
    memset(ni, 0, sizeof *ni);
}

static void ov_nib_set_device(Cpu *c) { ((native_img_builder_t *)arg_p(c, 0))->dev = arg_p(c, 1); }
static void ov_nib_set_defaults(Cpu *c) {
    native_img_builder_t *b = arg_p(c, 0);
    b->handle = 0;
    b->perm = 0;
    b->format = 0;
}
static void ov_nib_set_handle(Cpu *c) { ((native_img_builder_t *)arg_p(c, 0))->handle = (uint32_t)arg_x(c, 1); }
static void ov_nib_set_perm(Cpu *c) { ((native_img_builder_t *)arg_p(c, 0))->perm = (uint32_t)arg_x(c, 1); }
static void ov_nib_set_format(Cpu *c) { ((native_img_builder_t *)arg_p(c, 0))->format = (uint32_t)arg_x(c, 1); }
static void ov_nib_get_device(Cpu *c) { ret_x(c, (uintptr_t)((const native_img_builder_t *)arg_p(c, 0))->dev); }
static void ov_nib_get_handle(Cpu *c) { ret_x(c, ((const native_img_builder_t *)arg_p(c, 0))->handle); }
static void ov_nib_get_perm(Cpu *c) { ret_x(c, ((const native_img_builder_t *)arg_p(c, 0))->perm); }
static void ov_nib_get_format(Cpu *c) { ret_x(c, ((const native_img_builder_t *)arg_p(c, 0))->format); }

static void ov_ni_init(Cpu *c) {
    native_img_t *ni = arg_p(c, 0);
    const native_img_builder_t *b = arg_p(c, 1);
    if (!ni || !b) { ret_x(c, 0); return; }
    if (ni->magic == NVN_NATIVE_IMG_MAGIC && ni->pool_init) native_img_release(ni);
    uint32_t w = 0, h = 0;
    uint8_t *guest_buf = NULL;
    size_t guest_size = 0;
    if (!codec_native_image_query(b->handle, &w, &h, &guest_buf, &guest_size) || !w || !h) {
        static volatile int32_t n_miss;
        if (plat_inc32(&n_miss) <= 8) rt_log("nvn: NativeImageInitialize unknown handle %#x", b->handle);
        memset(ni, 0, sizeof *ni);
        ret_x(c, 0);
        return;
    }
    uint32_t format = b->format ? b->format : NVN_FORMAT_RGBA8;
    int bw = 1, bh = 1;
    int bpb = nvn_fmt_bpb((int)format, &bw, &bh);
    if (bpb <= 0) bpb = 4;
    uint32_t stride = (w * (uint32_t)bpb + 31u) & ~31u;
    size_t need = ((size_t)stride * h + 0xfffu) & ~0xfffu;
    uint8_t *buf = NULL;
    int owns_buf = 0;
    if (guest_buf && (((uintptr_t)guest_buf & 0xfffu) == 0) && (uintptr_t)guest_buf < RT_ADDRESS_LIMIT &&
        guest_size >= need && !nvn_pool_find((uintptr_t)guest_buf, need)) {
        buf = guest_buf;
        mem_thaw((uintptr_t)buf, need);
    } else {
        buf = mem_kernel_alloc(need, 0x1000);
        owns_buf = 1;
    }
    memset(ni, 0, sizeof *ni);
    if (!nvn_pool_init_host(&ni->pool, buf, need, NVN_MEMORY_POOL_FLAGS_CPU_CACHED | NVN_MEMORY_POOL_FLAGS_GPU_CACHED)) {
        if (owns_buf && buf) mem_kernel_free(buf, need);
        ret_x(c, 0);
        return;
    }
    ni->magic = NVN_NATIVE_IMG_MAGIC;
    ni->handle = b->handle;
    ni->perm = b->perm;
    ni->format = format;
    ni->dev = b->dev ? b->dev : nvn_default_device();
    ni->width = w;
    ni->height = h;
    ni->stride = stride;
    ni->buf = buf;
    ni->buf_size = need;
    ni->owns_buf = owns_buf;
    ni->pool_init = 1;
    static volatile int32_t n_inits;
    if (plat_inc32(&n_inits) <= 16)
        rt_log("nvn: NativeImageInitialize handle=%#x %ux%u fmt=%#x perm=%#x stride=%u (%s)", b->handle, w, h, format,
               b->perm, stride, owns_buf ? "kernel" : "guest");
    ret_x(c, 1);
}

static void ov_ni_fini(Cpu *c) { native_img_release(arg_p(c, 0)); }

static void ov_tex_from_ni(Cpu *c) {
    tex_t *tex = arg_p(c, 0);
    const native_img_t *ni = arg_p(c, 1);
    if (!tex || !ni || ni->magic != NVN_NATIVE_IMG_MAGIC || !ni->pool_init) {
        ret_x(c, 0);
        return;
    }
    tex_builder_t tb = {0};
    tb.dev = ni->dev;
    tb.d.target = NVN_TEXTURE_TARGET_2D;
    tb.d.format = (int)ni->format;
    tb.d.flags = NVN_TEXTURE_FLAGS_LINEAR;
    tb.d.width = ni->width;
    tb.d.height = ni->height;
    tb.d.depth = 1;
    tb.d.levels = 1;
    tb.d.stride = ni->stride;
    tb.d.swizzle_r = NVN_TEXTURE_SWIZZLE_R;
    tb.d.swizzle_g = NVN_TEXTURE_SWIZZLE_G;
    tb.d.swizzle_b = NVN_TEXTURE_SWIZZLE_B;
    tb.d.swizzle_a = NVN_TEXTURE_SWIZZLE_A;
    tb.pool = (pool_t *)&ni->pool;
    int ok = nvn_tex_init_host(tex, &tb);
    if (ok) codec_native_image_attach(ni->handle, ni->buf, ni->buf_size, ni->width, ni->height, ni->stride, (int)ni->format);
    ret_x(c, (uint64_t)ok);
}

HOST_OVERRIDE("_Z30nvnNativeImageBuilderSetDeviceP21NVNnativeImageBuilderP9NVNdevice", ov_nib_set_device);
HOST_OVERRIDE("_Z32nvnNativeImageBuilderSetDefaultsP21NVNnativeImageBuilder", ov_nib_set_defaults);
HOST_OVERRIDE("_Z41nvnNativeImageBuilderSetNativeImageHandleP21NVNnativeImageBuilderN2nn2gs17NativeImageHandleE",
              ov_nib_set_handle);
HOST_OVERRIDE("_Z40nvnNativeImageBuilderSetMemoryPermissionP21NVNnativeImageBuilder30NVNnativeImageMemoryPermission",
              ov_nib_set_perm);
HOST_OVERRIDE("_Z30nvnNativeImageBuilderSetFormatP21NVNnativeImageBuilder9NVNformat", ov_nib_set_format);
HOST_OVERRIDE("_Z30nvnNativeImageBuilderGetDevicePK21NVNnativeImageBuilder", ov_nib_get_device);
HOST_OVERRIDE("_Z41nvnNativeImageBuilderGetNativeImageHandlePK21NVNnativeImageBuilder", ov_nib_get_handle);
HOST_OVERRIDE("_Z40nvnNativeImageBuilderGetMemoryPermissionPK21NVNnativeImageBuilder", ov_nib_get_perm);
HOST_OVERRIDE("_Z30nvnNativeImageBuilderGetFormatPK21NVNnativeImageBuilder", ov_nib_get_format);
HOST_OVERRIDE("_Z24nvnNativeImageInitializeP14NVNnativeImagePK21NVNnativeImageBuilder", ov_ni_init);
HOST_OVERRIDE("_Z22nvnNativeImageFinalizeP14NVNnativeImage", ov_ni_fini);
HOST_OVERRIDE("_Z35nvnTextureInitializeFromNativeImageP10NVNtextureP14NVNnativeImage", ov_tex_from_ni);
