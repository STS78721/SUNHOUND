// Uniform blocks as of the submit call. NVN starts the GPU when nvnQueueSubmitCommands returns and the GPU reads the
// constants soon after; here the replay records for several milliseconds, and the GPU reads a pool's bytes when it
// runs the part that uses them (the VRAM mirror's sync copies run then, vk_memory.c "VRAM mirror"). Meanwhile the game,
// having handed the frame over, rewrites per-object uniform blocks on other threads with no fence: late draws read
// another object's matrix (phantom rocks, a flat far field; TotK 1.2.1's producer f_70008c6460, 14-24 ms after the
// submit). So at the start of a submission's recording every uniform range it binds is copied into an arena of its own,
// and the uniform bindings of the replay use the copy.
// - Only ranges of imported pools (memory the CPU writes) are copied, aligned out to 256 bytes (the largest
//   minUniformBufferOffsetAlignment) and at most 64 KiB from the bound address, overlapping ones merged.
// - A range the GPU wrote in a submission that has not completed is left out: its bytes reach guest memory only with
//   that submission's write-back, the mirror holds them until then.
// - A GPU write within the submission (UpdateUniformBuffer, a storage buffer a shader writes, a buffer copy or fill,
//   an image-to-buffer copy: vk_usnap_drop) drops the copies it touches from then on, so later draws read the result.
// - The arena goes back to a free list once the submission's fence is done (completion thread).
// The design follows MacNativeGames' TOTK_UBO_SNAPSHOT (games/totk/third_party/d2r_gfx/gfx/nvn/nvn_mtl.m usnap_take,
// usnap_drop; MIT, Copyright (c) 2026 jhaizhou); the code is ours.
// The copy is taken at the submit call: in vk_exec_record when the replay runs on the submitting thread, or in
// vk_usnap_take (vk_be_submit) when TOTK_REPLAY_ASYNC=1 so worker threads rewriting uniform blocks after
// nvnQueueSubmitCommands returns cannot race a queued submission. TOTK_UBO_SNAPSHOT=0 binds live memory as before;
// =ab alternates (TOTK_AB).
#include <stdlib.h>
#include <string.h>

#include "host.h"
#include "nvn_api.h"
#include "vk.h"
#include "platform/platform.h"

#define ALIGN 256u
#define MAX_RANGE (64u << 10)
#define ARENA_MIN (4u << 20)
#define CALL_DEPTH 16

typedef struct Arena {
    struct Arena *next;
    VkBuffer buf;
    VmaAllocation alloc;
    uint8_t *map;
    uint8_t *cpu;   // cached host RAM shadow of map so vk_usnap_bytes never does uncached PCIe BAR reads
    uint64_t size;
} Arena;

typedef struct { uint64_t lo, hi; } Rng;
typedef struct { uint64_t lo, hi, off; int dropped; } Reg;
typedef struct { uint64_t lo, hi, fence; } Wrote;

struct VkUsnap {
    int off;
    Arena *arena;
    Reg *reg;
    int nreg;
    uint64_t done_at_take;
    uint64_t total, copy_ns, refused;
};

static int mode_raw;   // atomic: rt_knob + 1 (0 is "not read yet")

static int usnap_mode(void) {
    int m = __atomic_load_n(&mode_raw, __ATOMIC_ACQUIRE);
    if (!m) {
        m = rt_knob("UBO_SNAPSHOT", "1") + 1;
        __atomic_store_n(&mode_raw, m, __ATOMIC_RELEASE);
    }
    return m - 1;
}

typedef struct { uint64_t addr, size; } BoundUbo;

static struct {
    int on;                     // this submission has a snapshot
    uint64_t fence, gen;
    Arena *arena;
    Rng *col, *tmp;             // collected ranges and radix scratch (replay thread)
    int ncol, ccol, ctmp;
    Reg *reg;                   // merged, sorted by lo, disjoint
    int nreg, creg;
    Wrote *wr;                  // GPU writes of submissions not known to be complete
    int nwr, cwr;
    VkUsnap *pending;           // pre-taken snapshot handed to the next handle replay
    BoundUbo last_ubo[6][18];   // inherited uniform bindings across submissions (sync path)
    // since the last summary
    uint64_t subs, regions, bytes, copy_ns, hits, drops, inflight, refused, off_subs;
} U;

static struct {
    PlatMutex lock;
    Rng *col, *tmp;
    int ncol, ccol, ctmp;
    BoundUbo last_ubo[6][18];   // inherited uniform bindings across submissions (async take path)
} T = {.lock = PLAT_MUTEX_INIT};

static Arena *free_arenas;
static PlatMutex free_lock = PLAT_MUTEX_INIT;

static void *grow(void *p, int *cap, size_t elem) {
    int n = *cap ? *cap * 2 : 1024;
    void *q = realloc(p, (size_t)n * elem);
    if (!q) rt_fatal("vk_usnap: out of memory");
    *cap = n;
    return q;
}

static Arena *arena_get(uint64_t need) {
    plat_mutex_lock(&free_lock);
    Arena **pp = &free_arenas, *a = NULL;
    for (; *pp; pp = &(*pp)->next)
        if ((*pp)->size >= need) {
            a = *pp, *pp = a->next;
            break;
        }
    plat_mutex_unlock(&free_lock);
    if (a) return a;
    a = calloc(1, sizeof *a);
    if (!a) rt_fatal("vk_usnap: out of memory");
    a->size = need < ARENA_MIN ? ARENA_MIN : (need + (1u << 20) - 1) & ~(uint64_t)((1u << 20) - 1);
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = a->size,
                             .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
    // Device-local through the BAR only when the GPU exposes full ReBAR (>= 512 MiB) or is UMA;
    // on 214-256 MiB non-ReBAR PCIe apertures (e.g. Pascal / RTX 20/30 without ReBAR), prefer host
    // memory so uniform snapshot arenas never saturate heap 2.
    VkCtx *vc = vk_ctx();
    uint64_t rebar_mib = 0;
    for (uint32_t ti = 0; ti < vc->mem_props.memoryTypeCount; ti++) {
        VkMemoryPropertyFlags pf = vc->mem_props.memoryTypes[ti].propertyFlags;
        if ((pf & (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) ==
            (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
            uint64_t mib = vc->mem_props.memoryHeaps[vc->mem_props.memoryTypes[ti].heapIndex].size >> 20;
            if (mib > rebar_mib) rebar_mib = mib;
        }
    }
    VmaAllocationCreateInfo ai = {
        .usage = rebar_mib >= 512 ? VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE : VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                 VMA_ALLOCATION_CREATE_MAPPED_BIT};
    VmaAllocationInfo info;
    VkResult res = vmaCreateBuffer(vc->vma, &bi, &ai, &a->buf, &a->alloc, &info);
    if (res != VK_SUCCESS) {
        rt_log("vk_usnap: arena of %llu bytes failed (%d): this submission binds live memory",
               (unsigned long long)a->size, (int)res);
        free(a);
        return NULL;
    }
    a->map = info.pMappedData;
    a->cpu = malloc(a->size);
    if (!a->cpu) rt_fatal("vk_usnap: out of memory");
    rt_log("vk_usnap: new arena of %.1f MiB", a->size / 1048576.0);
    return a;
}

static void arena_done(void *arg) {   // completion thread: the GPU has read it
    Arena *a = arg;
    plat_mutex_lock(&free_lock);
    a->next = free_arenas, free_arenas = a;
    plat_mutex_unlock(&free_lock);
}

static void col_push(Rng **col, int *ncol, int *ccol, uint64_t addr, uint64_t size) {
    if (!addr || !size) return;
    if (*ncol == *ccol) *col = grow(*col, ccol, sizeof **col);
    uint64_t n = size < MAX_RANGE ? size : MAX_RANGE;
    (*col)[(*ncol)++] = (Rng){addr & ~(uint64_t)(ALIGN - 1), addr + n};
}

static void collect(Rng **col, int *ncol, int *ccol, BoundUbo last_ubo[6][18], const op_hdr *h, int depth) {
    for (;;) {
        if (h->size < sizeof *h || (h->size & 7) || h->op >= OP_COUNT_)
            rt_fatal("vk_usnap: corrupt command record at %p: op %u size %u", (const void *)h, h->op, h->size);
        const void *a = nvn_op_payload(h);
        if (h->op == OP_END) return;
        if (h->op == OP_JUMP) {
            h = (const op_hdr *)(uintptr_t)((const p_jump *)a)->target;
            continue;
        }
        if (h->op == OP_CALL && depth < CALL_DEPTH)
            collect(col, ncol, ccol, last_ubo, nvn_op_first(((const p_jump *)a)->target), depth + 1);
        if (h->op == OP_BIND_UBO) {
            const p_bind_buf *b = a;
            if (b->stage >= 0 && b->stage < 6 && b->index >= 0 && b->index < 18)
                last_ubo[b->stage][b->index] = (BoundUbo){b->addr, b->size};
            col_push(col, ncol, ccol, b->addr, b->size);
        }
        h = nvn_op_next(h);
    }
}

static void seed_inherited(Rng **col, int *ncol, int *ccol, BoundUbo last_ubo[6][18]) {
    for (int st = 0; st < 6; st++)
        for (int sl = 0; sl < 18; sl++) {
            uint64_t addr = last_ubo[st][sl].addr, size = last_ubo[st][sl].size;
            if (!addr || !size) continue;
            uint64_t lo = addr & ~(uint64_t)(ALIGN - 1);
            uint64_t n = size < MAX_RANGE ? size : MAX_RANGE;
            uint64_t hi = addr + n;
            VkMemSpan sp;
            if (!vk_mem_resolve(lo, hi - lo, &sp) || sp.alloc || !sp.pool || sp.avail < hi - lo ||
                (sp.cls != VK_MCLS_HOST_CACHED && sp.cls != VK_MCLS_HOST_UNC)) {
                last_ubo[st][sl] = (BoundUbo){0, 0};
                continue;
            }
            col_push(col, ncol, ccol, addr, size);
        }
}

static int by_lo(const void *a, const void *b) {
    uint64_t x = ((const Rng *)a)->lo, y = ((const Rng *)b)->lo;
    return x < y ? -1 : x > y;
}
static int wr_by_lo(const void *a, const void *b) {
    uint64_t x = ((const Wrote *)a)->lo, y = ((const Wrote *)b)->lo;
    return x < y ? -1 : x > y;
}

// Sorts the collected ranges by lo. A town frame binds about 10,000 uniform ranges and qsort took half a millisecond
// of the copy's 0.96 ms on the game thread, so they go through an LSD radix sort on (lo - lowest) / ALIGN, three
// passes of 11 bits; qsort is left for a span that does not fit in 33 bits (2 TiB).
#define RADIX_BITS 11
static void sort_col(Rng *col, int n, int ccol, Rng **ptmp, int *pctmp) {
    if (n < 2) return;
    uint64_t lo = UINT64_MAX, hi = 0;
    for (int i = 0; i < n; i++) {
        if (col[i].lo < lo) lo = col[i].lo;
        if (col[i].lo > hi) hi = col[i].lo;
    }
    if ((hi - lo) / ALIGN >> (3 * RADIX_BITS)) {
        qsort(col, (size_t)n, sizeof *col, by_lo);
        return;
    }
    if (*pctmp < n) {
        free(*ptmp);
        *pctmp = ccol;
        if (!(*ptmp = malloc((size_t)*pctmp * sizeof **ptmp))) rt_fatal("vk_usnap: out of memory");
    }
    Rng *src = col, *dst = *ptmp;
    for (int pass = 0; pass < 3; pass++) {
        int shift = pass * RADIX_BITS, count[1 << RADIX_BITS] = {0};
        for (int i = 0; i < n; i++) count[(src[i].lo - lo) / ALIGN >> shift & ((1 << RADIX_BITS) - 1)]++;
        for (int k = 0, sum = 0; k < 1 << RADIX_BITS; k++) {
            int c = count[k];
            count[k] = sum, sum += c;
        }
        for (int i = 0; i < n; i++) dst[count[(src[i].lo - lo) / ALIGN >> shift & ((1 << RADIX_BITS) - 1)]++] = src[i];
        Rng *t = src;
        src = dst, dst = t;
    }
    if (src != col) memcpy(col, src, (size_t)n * sizeof *src);   // three passes end in tmp
}

// Keeps the GPU writes of submissions not yet completed by `done`, merged into disjoint ranges sorted by lo (the
// terrain rewrites one block before every draw: hundreds of equal entries), each with the newest fence among its parts.
// For asynchronous pre-taken snapshots, `done` is the completed fence when vk_usnap_take copied guest memory: a GPU
// write that finished after the copy is still newer than the snapshot's bytes and must drop the stale range.
static void wr_prune(uint64_t done) {
    int n = 0;
    for (int i = 0; i < U.nwr; i++)
        if (U.wr[i].fence > done) U.wr[n++] = U.wr[i];
    qsort(U.wr, (size_t)n, sizeof *U.wr, wr_by_lo);
    int m = 0;
    for (int i = 0; i < n; i++) {
        if (m && U.wr[i].lo <= U.wr[m - 1].hi) {
            if (U.wr[i].hi > U.wr[m - 1].hi) U.wr[m - 1].hi = U.wr[i].hi;
            if (U.wr[i].fence > U.wr[m - 1].fence) U.wr[m - 1].fence = U.wr[i].fence;
        } else {
            U.wr[m++] = U.wr[i];
        }
    }
    U.nwr = m;
}
static int wr_hits(uint64_t lo, uint64_t hi) {   // wr_prune ran: disjoint, sorted
    int a = 0, b = U.nwr;
    while (a < b) {
        int k = (a + b) / 2;
        if (U.wr[k].hi <= lo) a = k + 1;
        else b = k;
    }
    return a < U.nwr && U.wr[a].lo < hi;
}

static void summary(void) {
    if (U.subs + U.off_subs < 3600) return;
    double s = U.subs ? (double)U.subs : 1.0;
    rt_log("vk_usnap: %llu submissions with a snapshot, %llu without; per submission %.0f ranges, %.1f KiB copied in "
           "%.3f ms, %.0f uniform bindings from the copy, %.1f dropped by GPU writes, %.1f left out (GPU writes in "
           "flight), %.1f refused (not an imported pool)",
           (unsigned long long)U.subs, (unsigned long long)U.off_subs, U.regions / s, U.bytes / s / 1024.0,
           U.copy_ns / s / 1e6, U.hits / s, U.drops / s, U.inflight / s, U.refused / s);
    U.subs = U.off_subs = U.regions = U.bytes = U.copy_ns = U.hits = U.drops = U.inflight = U.refused = 0;
}

VkUsnap *vk_usnap_take(const uint64_t *handles, int n) {
    if (n <= 0 || !handles) return NULL;
    VkUsnap *s = calloc(1, sizeof *s);
    if (!s) rt_fatal("vk_usnap: out of memory");
    if (!RT_KNOB_ON(usnap_mode())) {
        s->off = 1;
        return s;
    }
    uint64_t t0 = kern_now_ns();
    plat_mutex_lock(&T.lock);
    T.ncol = 0;
    seed_inherited(&T.col, &T.ncol, &T.ccol, T.last_ubo);
    for (int i = 0; i < n; i++)
        if (handles[i]) collect(&T.col, &T.ncol, &T.ccol, T.last_ubo, nvn_op_first(handles[i]), 0);
    sort_col(T.col, T.ncol, T.ccol, &T.tmp, &T.ctmp);
    int creg = 0;
    uint64_t total = 0;
    for (int i = 0; i < T.ncol;) {
        uint64_t lo = T.col[i].lo, hi = T.col[i].hi;
        for (i++; i < T.ncol && T.col[i].lo <= hi; i++)
            if (T.col[i].hi > hi) hi = T.col[i].hi;
        VkMemSpan sp;
        if (!vk_mem_resolve(lo, hi - lo, &sp) || sp.alloc || !sp.pool || sp.avail < hi - lo ||
            (sp.cls != VK_MCLS_HOST_CACHED && sp.cls != VK_MCLS_HOST_UNC)) {
            s->refused++;
            continue;
        }
        if (s->nreg == creg) s->reg = grow(s->reg, &creg, sizeof *s->reg);
        s->reg[s->nreg++] = (Reg){lo, hi, total, 0};
        total += (hi - lo + ALIGN - 1) & ~(uint64_t)(ALIGN - 1);
    }
    s->done_at_take = vk_sync_fence_done();
    plat_mutex_unlock(&T.lock);
    if (s->nreg && (s->arena = arena_get(total))) {
        for (int i = 0; i < s->nreg; i++) {
            size_t len = (size_t)(s->reg[i].hi - s->reg[i].lo);
            if (!plat_mem_readable(s->reg[i].lo, len)) {
                s->reg[i].dropped = 1;
                s->refused++;
                continue;
            }
            uint8_t *cpu = s->arena->cpu + s->reg[i].off;
            memcpy(cpu, (const void *)(uintptr_t)s->reg[i].lo, len);
            memcpy(s->arena->map + s->reg[i].off, cpu, len);
        }
        vmaFlushAllocation(vk_ctx()->vma, s->arena->alloc, 0, total);
        s->total = total;
        s->copy_ns = kern_now_ns() - t0;
    } else {
        free(s->reg);
        s->reg = NULL, s->nreg = 0;
    }
    return s;
}

void vk_usnap_discard(VkUsnap *s) {
    if (!s) return;
    if (s->arena) arena_done(s->arena);
    free(s->reg);
    free(s);
}

void vk_usnap_install(VkUsnap *s) {
    if (U.pending) vk_usnap_discard(U.pending);
    U.pending = s;
}

void vk_usnap_begin(const uint64_t *handles, int n, uint64_t fence) {
    int mode = usnap_mode();
    U.on = 0, U.fence = fence, U.gen++;
    summary();
    if (U.pending && handles && n > 0) {
        VkUsnap *s = U.pending;
        U.pending = NULL;
        U.refused += s->refused;
        if (s->off) {
            U.off_subs++;
            free(s);
            return;
        }
        if (!s->nreg || !s->arena) {
            vk_usnap_discard(s);
            return;
        }
        wr_prune(s->done_at_take);
        while (U.creg < s->nreg) U.reg = grow(U.reg, &U.creg, sizeof *U.reg);
        memcpy(U.reg, s->reg, (size_t)s->nreg * sizeof *U.reg);
        U.nreg = s->nreg;
        for (int i = 0; i < U.nreg; i++)
            if (wr_hits(U.reg[i].lo, U.reg[i].hi)) U.reg[i].dropped = 1, U.inflight++;
        U.arena = s->arena;
        U.on = 1;
        U.subs++, U.regions += (uint64_t)U.nreg, U.bytes += s->total, U.copy_ns += s->copy_ns;
        free(s->reg);
        free(s);
        return;
    }
    if (!RT_KNOB_ON(mode)) {
        U.off_subs++;
        return;
    }
    uint64_t t0 = kern_now_ns();
    U.ncol = 0;
    plat_mutex_lock(&T.lock);
    seed_inherited(&U.col, &U.ncol, &U.ccol, U.last_ubo);
    for (int i = 0; i < n; i++)
        if (handles[i]) collect(&U.col, &U.ncol, &U.ccol, U.last_ubo, nvn_op_first(handles[i]), 0);
    plat_mutex_unlock(&T.lock);
    sort_col(U.col, U.ncol, U.ccol, &U.tmp, &U.ctmp);
    wr_prune(vk_sync_fence_done());
    // merge, keeping only what lies wholly in one imported pool and no GPU write in flight touches
    U.nreg = 0;
    uint64_t total = 0;
    for (int i = 0; i < U.ncol;) {
        uint64_t lo = U.col[i].lo, hi = U.col[i].hi;
        for (i++; i < U.ncol && U.col[i].lo <= hi; i++)
            if (U.col[i].hi > hi) hi = U.col[i].hi;
        VkMemSpan sp;
        if (!vk_mem_resolve(lo, hi - lo, &sp) || sp.alloc || !sp.pool || sp.avail < hi - lo ||
            (sp.cls != VK_MCLS_HOST_CACHED && sp.cls != VK_MCLS_HOST_UNC)) {
            U.refused++;
            continue;
        }
        if (wr_hits(lo, hi)) {
            U.inflight++;
            continue;
        }
        if (U.nreg == U.creg) U.reg = grow(U.reg, &U.creg, sizeof *U.reg);
        U.reg[U.nreg++] = (Reg){lo, hi, total, 0};
        total += (hi - lo + ALIGN - 1) & ~(uint64_t)(ALIGN - 1);
    }
    if (!U.nreg) return;
    if (!(U.arena = arena_get(total))) return;
    for (int i = 0; i < U.nreg; i++) {
        size_t len = (size_t)(U.reg[i].hi - U.reg[i].lo);
        if (!plat_mem_readable(U.reg[i].lo, len)) {
            static volatile int32_t logged;
            if (plat_inc32(&logged) <= 8)
                rt_log("vk_usnap: skipped unreadable UBO range %#llx+%#zx (pool unmapped)",
                       (unsigned long long)U.reg[i].lo, len);
            U.reg[i].dropped = 1;
            U.refused++;
            continue;
        }
        uint8_t *cpu = U.arena->cpu + U.reg[i].off;
        memcpy(cpu, (const void *)(uintptr_t)U.reg[i].lo, len);
        memcpy(U.arena->map + U.reg[i].off, cpu, len);
    }
    vmaFlushAllocation(vk_ctx()->vma, U.arena->alloc, 0, total);   // a no-op on coherent memory
    U.on = 1;
    U.subs++, U.regions += (uint64_t)U.nreg, U.bytes += total, U.copy_ns += kern_now_ns() - t0;
}

void vk_usnap_end(uint64_t fence) {
    if (U.arena) vk_completion_add(fence, arena_done, U.arena), U.arena = NULL;
    U.on = 0, U.gen++;
}

static void clear_last_ubo_range(BoundUbo tbl[6][18], uint64_t lo, uint64_t hi) {
    for (int st = 0; st < 6; st++) {
        for (int sl = 0; sl < 18; sl++) {
            uint64_t a = tbl[st][sl].addr, sz = tbl[st][sl].size;
            if (sz && a < hi && a + sz > lo) tbl[st][sl] = (BoundUbo){0, 0};
        }
    }
}

void vk_usnap_pool_fini(uint64_t addr, uint64_t n) {
    if (!n) return;
    uint64_t lo = addr, hi = addr + n;
    clear_last_ubo_range(U.last_ubo, lo, hi);
    plat_mutex_lock(&T.lock);
    clear_last_ubo_range(T.last_ubo, lo, hi);
    plat_mutex_unlock(&T.lock);
}

// First region whose end is above a.
static int first_above(uint64_t a) {
    int lo = 0, hi = U.nreg;
    while (lo < hi) {
        int m = (lo + hi) / 2;
        if (U.reg[m].hi <= a) lo = m + 1;
        else hi = m;
    }
    return lo;
}

int vk_usnap_find(uint64_t addr, uint64_t n, uint64_t align, VkDescriptorBufferInfo *out) {
    if (!U.on || !n) return 0;
    int i = first_above(addr);
    if (i >= U.nreg) return 0;
    const Reg *r = &U.reg[i];
    if (r->dropped || addr < r->lo || addr + n > r->hi) return 0;
    uint64_t off = r->off + (addr - r->lo);
    if (off % align) return 0;
    *out = (VkDescriptorBufferInfo){U.arena->buf, off, n};
    U.hits++;
    return 1;
}

const uint8_t *vk_usnap_bytes(uint64_t addr, uint64_t n) {
    if (!U.on || !n || !U.arena) return NULL;
    int i = first_above(addr);
    if (i >= U.nreg) return NULL;
    const Reg *r = &U.reg[i];
    if (r->dropped || addr < r->lo || addr + n > r->hi) return NULL;
    return (U.arena->cpu ? U.arena->cpu : U.arena->map) + r->off + (addr - r->lo);
}

void vk_usnap_drop(uint64_t addr, uint64_t n) {
    if (!n) return;
    (void)usnap_mode();
    if (U.nwr == U.cwr) U.wr = grow(U.wr, &U.cwr, sizeof *U.wr);
    U.wr[U.nwr++] = (Wrote){addr, addr + n, U.fence};
    if (!U.on) return;
    for (int i = first_above(addr); i < U.nreg && U.reg[i].lo < addr + n; i++)
        if (!U.reg[i].dropped) U.reg[i].dropped = 1, U.drops++, U.gen++;
}

uint64_t vk_usnap_gen(void) { return U.gen; }

// The arenas back on the free list (vk_exec_draw_shutdown: the device is idle, every completion ran).
void vk_usnap_shutdown(void) {
    if (U.pending) vk_usnap_discard(U.pending), U.pending = NULL;
    memset(U.last_ubo, 0, sizeof U.last_ubo);
    plat_mutex_lock(&T.lock);
    memset(T.last_ubo, 0, sizeof T.last_ubo);
    plat_mutex_unlock(&T.lock);
    plat_mutex_lock(&free_lock);
    for (Arena *a = free_arenas, *next; a; a = next) next = a->next, vmaDestroyBuffer(vk_ctx()->vma, a->buf, a->alloc), free(a->cpu), free(a);
    free_arenas = NULL;
    plat_mutex_unlock(&free_lock);
}
