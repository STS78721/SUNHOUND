// Internal header of the NVN front end, shared by nvn_api_core.c and the other
// slices (textures, samplers, programs, windows, state objects, command buffers). Adapted from MacNativeGames games/totk/third_party/d2r_gfx/gfx/nvn/hle_nvn.c and nvn_impl.h @ b75be8cf
// (MIT, Copyright (c) 2026 jhaizhou; origin d2r-mobile).
#pragma once
#include <stdint.h>

#include "gfx.h"
#include "host.h"
#include "nvn_obj.h"

// NVN_API(nvnX) { body }: the strong nvnp_nvnX(Cpu *c); counts the call in gfx_counters, TOTK_TRACE=gfx logs the first.
#define NVN_API(n)                                                                                                   \
    static void nvn_impl_##n(Cpu *c);                                                                                \
    void nvnp_##n(Cpu *c) {                                                                                          \
        static uint8_t seen;                                                                                         \
        nvn_called(&seen, #n);                                                                                       \
        nvn_impl_##n(c);                                                                                             \
    }                                                                                                                \
    static void nvn_impl_##n(Cpu *c)
void nvn_called(uint8_t *seen, const char *name);          // the counting prologue of NVN_API
#define NVN_LOG(...) do { if (rt_trace & RT_TRACE_GFX) rt_log("nvn: " __VA_ARGS__); } while (0)   // TOTK_TRACE=gfx
// A wait for the GPU, the display or another thread gives the virtual core up until the end of the enclosing scope.
#define NVN_BLOCKING() __attribute__((cleanup(kern_core_back))) int nvn_away_ = kern_core_away()
static inline int nvn_arg_bool(const Cpu *c, int i) { return (int)(arg_x(c, i) & 0xff); }   // NVNboolean: low 8 bits only

#define NVN_POOL_MAGIC MAGIC('P', 'O', 'O', 'L')           // pool_t.magic of an initialized pool
#define NVN_VPOOL_PAGE 0x10000ull                          // NVN virtual mapping granularity (64 KiB)
static inline int nvn_gpu_only(uint64_t a) { return a - RT_GPU_VA_BASE < RT_GPU_VA_SIZE; }   // address in the GPU window
// A CPU-invisible physical or virtual pool lives in the GPU window: mem is its GPU address (never mapped on the host),
// game_mem the game's storage (never touched), span the reserved window bytes, host NULL. Every other pool: mem is the
// game's storage, the GPU address equals the guest address.

// NVN 55 fastpath layout (sdk+0x5c2c70..0x5c2df0): +0x08 dev, +0x10 pool, +0x18 off, +0x20 size.
// Middleware using nvn_fastpath (e.g. agl dynamic uniform rings) reads and patches NVNbuffer +0x18 directly.
typedef struct { uint64_t pad; NVNdevice *dev; pool_t *pool; int64_t off; uint64_t size; } buf_builder_t;
typedef struct { uint32_t magic, pad; NVNdevice *dev; pool_t *pool; int64_t off; uint64_t size; } buf_t;
FITS(buf_builder_t, NVNbufferBuilder);
FITS(buf_t, NVNbuffer);
_Static_assert(__builtin_offsetof(buf_builder_t, dev) == 0x08 && __builtin_offsetof(buf_builder_t, pool) == 0x10 &&
               __builtin_offsetof(buf_builder_t, off) == 0x18 && __builtin_offsetof(buf_builder_t, size) == 0x20,
               "NVN 55 NVNbufferBuilder fastpath layout");
_Static_assert(__builtin_offsetof(buf_t, dev) == 0x08 && __builtin_offsetof(buf_t, pool) == 0x10 &&
               __builtin_offsetof(buf_t, off) == 0x18 && __builtin_offsetof(buf_t, size) == 0x20,
               "NVN 55 NVNbuffer fastpath layout");
typedef struct {                                           // NVNmappingRequest as main passes it (0x28 bytes)
    const NVNmemoryPool *physical_pool;                    // NULL unmaps
    int64_t physical_offset, virtual_offset;
    uint64_t size;
    int32_t storage_class;
    uint32_t padding;
} nvn_mapping_t;
_Static_assert(sizeof(nvn_mapping_t) == 0x28, "NVNmappingRequest stride");

const pool_t *nvn_pool_find(uint64_t addr, uint64_t len);  // GPU-visible pool holding [addr, addr+len], NULL if none
uint64_t nvn_new_serial(void);                             // next tex_t / prog_t serial, from 1
uint64_t nvn_fence_last(void);                             // fence value of the newest submit (0 before the first)
int nvn_depth_minus_w(void);                               // 1 after DeviceSetDepthMode(NEAR_IS_MINUS_W), else 0
int nvn_window_origin_upper(void);                         // 1 after SetWindowOriginMode(UPPER_LEFT)
int nvn_viewport_y_negate(void);                           // 1 when viewport 0 swizzle Y is NEGATIVE_Y
void nvn_set_viewport_y_negate(int v);                     // SetViewportSwizzles updates viewport 0
void nvn_guest_written(uint64_t addr, uint64_t size);      // the host or the game wrote pool storage: back end re-reads
NVNdevice *nvn_default_device(void);                       // most recently initialized NVNdevice (for NVX compatibility procs)
int nvn_pool_init_host(pool_t *o, void *mem, uint64_t size, uint32_t flags);
void nvn_pool_fini_host(pool_t *o);
int nvn_tex_init_host(tex_t *o, const tex_builder_t *s);
int codec_native_image_query(uint32_t handle, uint32_t *w, uint32_t *h, uint8_t **guest_buf, size_t *guest_size);
void codec_native_image_attach(uint32_t handle, uint8_t *mem, size_t size, uint32_t w, uint32_t h, uint32_t stride,
                               int format);
void codec_native_image_detach(uint32_t handle, const uint8_t *mem);
// TOTK_TRACE=perf: MemoryPoolFlushMappedRange [0] and BufferFlushMappedRange [1] calls [0] and bytes [1] by the pool's
// CPU class (0 CPU_CACHED, 1 CPU_UNCACHED, 2 other) since the previous call.
void nvn_flush_stats(uint64_t out[2][3][2]);
void nvn_submit_prepare(const uint64_t *handles, int n);   // weak no-op; the command-buffer slice reads deferred binds
// Asynchronous replay: as nvn_submit_prepare, writing the handles to replay to out (a clone where a still queued
// submission uses the same recording with other deferred binds)
void nvn_submit_prepare_async(const uint64_t *handles, uint64_t *out, int n);
int gfx_replay_async(void);                                // 1: the back end replays submissions on its own thread
uint64_t gfx_replayed_submits(void);                       // newest submit number (nvn_submit_count) replayed
#define NVN_HANDLE_TEX(h) ((int)((h) & 0xfffff))           // combined texture handle = texture id | sampler id << 20
#define NVN_HANDLE_SAMP(h) ((int)(((h) >> 20) & 0xfff))
extern GfxStats gfx_counters;                              // behind gfx_stats(); add with __atomic_fetch_add. frames:
                                                           // the back end's present; nvn_calls/nvn_distinct: NVN_API

// ---- nvn_api_obj.c: textures, samplers, programs, windows
#define NVN_TEX_MAGIC MAGIC('T', 'E', 'X', 0)              // tex_t.magic of an initialized texture
#define NVN_SAMP_MAGIC MAGIC('S', 'M', 'P', 0)             // samp_t.magic
#define NVN_PROG_MAGIC MAGIC('P', 'R', 'O', 'G')           // prog_t.magic
#define NVN_WIN_MAGIC MAGIC('W', 'I', 'N', 'D')            // win_t.magic
// The live texture whose storage starts at mem, copied into *out; 0 if none. The game re-initializes transient textures
// at the same pool memory without registering them again, so a registered serial that was finalized since resolves here.
int nvn_tex_live_at(const void *mem, tex_t *out);
// Byte offset of a view's first level and layer inside the texture storage (nvnTextureGetViewOffset); v may be NULL.
uint64_t nvn_tex_view_offset(const tex_t *t, const view_t *v);

// ---- nvn_api_cmd.c, nvn_ext.c: command buffers and their replay contract
// A command handle (what QueueSubmitCommands receives) points at a host copy of one recording: a flat sequence of
// 8-byte-aligned records {op_hdr, payload}, OP_BEGIN first and OP_END last. Called recordings are inlined, so a copy
// holds no OP_CALL or OP_JUMP. Texture pointers in payloads (p_set_rt, p_copy_b2t, p_copy_t2t, p_clear_tex) are
// immutable host copies that live for the run, one per tex_t.serial. Deferred binds and pushes (payload src != 0)
// hold the source data read at submit (nvn_submit_prepare). Payloads of the ops nvn_obj.h does not define:
typedef struct { volatile uint32_t *val; uint32_t mode, value; } p_signal_event;   // OP_SIGNAL_EVENT; mode: NVNeventSignalMode
typedef struct { uint64_t type, addr; } p_report_counter;  // OP_REPORT_COUNTER: NVNcounterType, NVNcounterData address
typedef struct { uint64_t type; } p_reset_counter;         // OP_RESET_COUNTER
typedef struct { uint64_t src, dst, size; } p_copy_b2b;    // OP_COPY_B2B: GPU addresses
typedef struct { uint64_t dst, size; uint8_t data[]; } p_update_ub;   // OP_UPDATE_UB: size bytes written at dst
typedef struct { int32_t bits, pad; } p_barrier;           // OP_BARRIER: NVNbarrierBits
// OP_WAIT_SYNC retains the source until submit preparation, as the SDK's control record does. The caller keeps
// the sync alive through each submit; the backend never dereferences it after preparation returns.
typedef struct { const sync_t *sync; } p_wait_sync;
typedef struct { sync_t *sync; } p_fence_sync;
typedef struct { uint64_t target; } p_jump;                // OP_JUMP / OP_CALL: next record / called recording
// OP_DRAW_IDX_IND: DrawElementsIndirect; ind = GPU address of {count, instances, first index, base vertex, base
// instance} (VkDrawIndexedIndirectCommand's layout), read by the GPU when the draw runs
typedef struct { int32_t prim, itype; uint64_t ibuf, ind; } p_draw_idx_ind;
// OP_DRAW_IDX_IND_COUNT: MultiDrawElementsIndirectCount (nxnative hle_nvn.c). ind holds max_count
// VkDrawIndexedIndirectCommand records of stride bytes; count is a GPU uint32 draw count.
typedef struct {
    int32_t prim, itype, max_count, stride;
    uint64_t ibuf, ind, count;
} p_draw_idx_ind_count;
typedef struct { uint64_t ind, caller; } p_dispatch_ind;   // OP_DISPATCH_IND: ind = GPU address of the 3 group counts
// OP_CLEAR_BUF: size bytes at addr filled with the 32-bit value in GPU order (ClearBuffer; ReportValue is a 4-byte one)
typedef struct { uint64_t addr, size; uint32_t value, pad; } p_clear_buf;
// OP_PUSH_CONST: NVN 2 Push{Graphics,Compute}Constants; bytes at byte offset into root table `table` of the graphics
// (compute 0) or compute (compute 1) pipeline. Shaders read the root table as constant bank 24 (nvn_api_nvn2.c).
// src: direct data pointer for *Deferred, read into w at submit; 0 for immediate pushes copied at record time.
typedef struct { int32_t compute, table, offset, bytes; uint64_t src; uint32_t w[64]; } p_push_const;
_Static_assert(sizeof(p_signal_event) == 16 && sizeof(p_report_counter) == 16 && sizeof(p_copy_b2b) == 24 &&
               sizeof(p_update_ub) == 16, "op payload layouts of hle_nvn.c");
static inline const op_hdr *nvn_op_first(uint64_t handle) { return (const op_hdr *)(uintptr_t)handle; }   // OP_BEGIN
static inline const op_hdr *nvn_op_next(const op_hdr *h) { return (const op_hdr *)(const void *)((const uint8_t *)h + h->size); }
static inline const void *nvn_op_payload(const op_hdr *h) { return h + 1; }
int nvn_handle_live(uint64_t handle);                      // 1 while the handle's copy exists (its control memory was
                                                           // not added again)
uint64_t nvn_handle_bytes(uint64_t handle);                // bytes of the copy, OP_BEGIN to OP_END; 0 if not live
uint64_t nvn_submit_count(void);                           // QueueSubmitCommands calls so far
void nvn_submit_fence_syncs(const uint64_t *handles, int n, uint64_t fence);
const char *nvn_op_name(uint32_t op);                      // "DRAW_IDX", ...; "?" past OP_COUNT_
// MemoryPoolInvalidateMappedRange: the CPU is about to read pool storage the GPU wrote. Weak no-op in nvn_ext.c; a back
// end that renders into host-side copies defines it and writes them back.
void nvn_pool_invalidate(const pool_t *p, uint64_t off, uint64_t size);
// MemoryPoolFlushMappedRange: the CPU wrote [mem + off, mem + off + size). Weak no-op in nvn_ext.c; a back end that keeps
// device-side copies of pool memory (vk_memory.c's VRAM mirror) defines it and copies the range again.
void nvn_pool_flushed(const pool_t *p, uint64_t off, uint64_t size);
// OP_EVAL_DLSS: Switch 2 NVN2 nvnCommandBufferEvaluateDlss -> native NVIDIA Streamline DLSS (with blit fallback).
typedef struct p_eval_dlss_s {
    const tex_t *in_color, *out_color, *depth, *mv, *exposure, *bias;
    view_t in_v, out_v;
    uint8_t has_in_v, has_out_v, history_reset, pad;
    uint32_t in_x, in_y, in_w, in_h;
    uint32_t depth_x, depth_y, mv_x, mv_y;     // where the same rectangle starts in depth and in mv
    uint32_t out_x, out_y, out_w, out_h;
    uint32_t flags;
    float jitter_x, jitter_y, mv_scale_x, mv_scale_y, pre_exposure;
} p_eval_dlss;
// Which of a frame's views an evaluation is for. In 3D both eyes share the input textures: the left eye's rectangle
// starts at the origin, the right eye's beside or below it. An upscaler keeps one history for each.
static inline int eval_dlss_view(const p_eval_dlss *p) { return (p->in_x | p->in_y) != 0; }
// Records a linear-filtered texture copy/blit for NVN2 passthrough paths.
void nvn_cmd_copy_tex_blit(NVNcommandBuffer *cmd, const NVNtexture *src, const NVNtextureView *sv,
                           int sx, int sy, int sw, int sh,
                           const NVNtexture *dst, const NVNtextureView *dv,
                           int dx, int dy, int dw, int dh);
// Records OP_EVAL_DLSS (engine-native HDR color + depth + motion vectors + jitter -> Streamline DLSS or blit fallback).
void nvn_cmd_eval_dlss(NVNcommandBuffer *cmd, const NVNtexture *in_color, const NVNtextureView *in_v,
                       const NVNtexture *out_color, const NVNtextureView *out_v,
                       const NVNtexture *depth, const NVNtexture *mv,
                       const NVNtexture *exposure, const NVNtexture *bias,
                       uint32_t in_x, uint32_t in_y, uint32_t in_w, uint32_t in_h,
                       uint32_t depth_x, uint32_t depth_y, uint32_t mv_x, uint32_t mv_y,
                       uint32_t out_x, uint32_t out_y, uint32_t out_w, uint32_t out_h,
                       uint32_t flags, float jx, float jy, float mvx, float mvy, float pre_exp, uint8_t reset);
