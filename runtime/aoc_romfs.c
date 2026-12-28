// Adapted from MacNativeGames games/totk/runtime/romfs.c @ b75be8cf (MIT, Copyright (c) 2026 MacNativeGames
// contributors).
// Multi-mount add-on content RomFS: supports concurrent mounts (e.g. Expansion Pass `aoc:` + Switch 2 Edition
// Upgrade Pack `aocup:`) discovered as `<exe folder>/aoc-<index>/` (romfs.bin + aoc-index.bin).
//
// Locking: `lock` guards the mount table (mounts[], handles[]). Readers hold it shared across the index lookup
// and the positional read, and mount/unmount take it exclusively so an unmount waits for reads in flight.
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aoc_romfs.h"
#include "fs.h"
#include "host.h"
#include "platform/platform.h"
#include "romfs_path.h"
#include "sha256.h"

#include <zstd.h>

typedef struct { uint64_t offset, size; uint32_t name, len; } RowV1;   // TOTKRFS1 row
typedef struct {
    uint64_t offset, size, stored_size;
    uint32_t name;
    uint16_t len;
    uint8_t codec, pad;
} RowV2;   // TOTKRFS2 direct-NUP row
_Static_assert(sizeof(RowV2) == 32, "aoc v2 row layout");
typedef struct { uint64_t offset, size, stored_size; uint32_t name, len; uint8_t codec; } Row;

enum { AOC_SLOTS = 256, AOC_MAX_MOUNTS = 8 };

typedef struct {
    char mount_name[32];
    uint32_t mount_index;
    int is_v2;
    uint8_t *idx;
    size_t idx_size;
    uint64_t rows, strings_off;
    PlatFile *image;
    uint64_t handles[AOC_SLOTS];          // index row + 1; 0: free
    uint8_t *handle_buf[AOC_SLOTS];       // decompressed buffer for TOTKRFS2 CODEC_ZSTD entries
    uint64_t handle_buf_size[AOC_SLOTS];
} AocMount;

static char aoc_root[1800];             // the exe's folder: where aoc-<index> directories are looked for
static uint32_t aoc_ids[AOC_MAX];
static int aoc_n;                       // written once, by scan_once, before scan() returns to anyone
static PlatMutex lock = PLAT_MUTEX_INIT;
static AocMount mounts[AOC_MAX_MOUNTS];

static Row row_at(const AocMount *m, uint64_t i) {
    if (m->is_v2) {
        RowV2 v2;
        memcpy(&v2, m->idx + 72 + i * 32, sizeof v2);
        return (Row){v2.offset, v2.size, v2.stored_size, v2.name, v2.len, v2.codec};
    }
    RowV1 v1;
    memcpy(&v1, m->idx + 24 + i * 24, sizeof v1);
    return (Row){v1.offset, v1.size, v1.size, v1.name, v1.len, 0};
}

static const char *row_name(const AocMount *m, Row r) { return (const char *)m->idx + m->strings_off + r.name; }

// The first row whose path is not below prefix, and whether that row starts with it. The caller holds the lock.
static uint64_t lower_bound(const AocMount *m, const char *prefix, size_t n, int *matches) {
    uint64_t lo = 0, hi = m->rows;
    while (lo < hi) {
        uint64_t mid = lo + (hi - lo) / 2;
        if (strncmp(row_name(m, row_at(m, mid)), prefix, n) < 0) lo = mid + 1;
        else hi = mid;
    }
    *matches = lo < m->rows && !strncmp(row_name(m, row_at(m, lo)), prefix, n) && row_at(m, lo).len > n;
    return lo;
}

// The caller holds the lock.
static uint64_t find_row(const AocMount *m, const char *path) {
    uint64_t lo = 0, hi = m->rows;
    while (lo < hi) {
        uint64_t mid = lo + (hi - lo) / 2;
        int c = strcmp(row_name(m, row_at(m, mid)), path);
        if (c == 0) return mid;
        if (c < 0) lo = mid + 1;
        else hi = mid;
    }
    return UINT64_MAX;
}

static void scan_once(void *unused) {
    (void)unused;
    char exe[1600];
    if (!plat_exe_path(exe, sizeof exe)) {
        rt_log("aoc: no executable path; add-on content unavailable");
        return;
    }
    char *cut = strrchr(exe, '/');
    char *back = strrchr(exe, '\\');
    if (back && (!cut || back > cut)) cut = back;
    if (!cut) return;
    *cut = 0;
    snprintf(aoc_root, sizeof aoc_root, "%s", exe);
    char path[1900];
    for (uint32_t i = 0; i < AOC_MAX && aoc_n < AOC_MAX; i++) {
        snprintf(path, sizeof path, "%s/aoc-%u/aoc-index.bin", aoc_root, i);
        if (!plat_file_exists(path)) continue;
        // Accept both TOTKRFS2 direct-NUP (self-contained aoc-index.bin pointing into the .nup)
        // and TOTKRFS1 packed (aoc-index.bin + romfs.bin).
        int ok = 0;
        PlatFile *ix = plat_file_open(path);
        if (ix) {
            uint8_t magic[8] = {0};
            if (plat_file_pread(ix, magic, 8, 0) == 8 && !memcmp(magic, "TOTKRFS2", 8)) ok = 1;
            plat_file_close(ix);
        }
        if (!ok) {
            snprintf(path, sizeof path, "%s/aoc-%u/romfs.bin", aoc_root, i);
            if (!plat_file_exists(path)) continue;
        }
        aoc_ids[aoc_n++] = i;
    }
    rt_log("aoc: %d add-on content%s next to the executable", aoc_n, aoc_n == 1 ? "" : "s");
}

static void scan(void) {
    static PlatOnce once = PLAT_ONCE_INIT;
    plat_once(&once, scan_once, NULL);
}

uint32_t aoc_count(void) {
    scan();
    return (uint32_t)aoc_n;
}

uint32_t aoc_list(uint32_t *out, int offset, int count) {
    scan();
    if (!out || offset < 0 || count < 0) return 0;
    int n = 0;
    for (int i = offset; i < aoc_n && n < count; i++) out[n++] = aoc_ids[i];
    return (uint32_t)n;
}

const char *aoc_image_path(uint32_t index) {
    static char path[1900];
    scan();
    for (int i = 0; i < aoc_n; i++)
        if (aoc_ids[i] == index) {
            snprintf(path, sizeof path, "%s/aoc-%u/romfs.bin", aoc_root, index);
            return path;
        }
    return NULL;
}

// Find the mount owning `path` (e.g. "aoc:/..." or "aocup://..."). Caller holds `lock`.
static AocMount *find_mount_for_path_locked(const char *path) {
    if (!path) return NULL;
    for (int k = 0; k < AOC_MAX_MOUNTS; k++) {
        if (!mounts[k].mount_name[0]) continue;
        size_t n = strlen(mounts[k].mount_name);
        if (!strncmp(path, mounts[k].mount_name, n) && path[n] == ':') return &mounts[k];
    }
    return NULL;
}

static AocMount *find_mount_by_name_locked(const char *name) {
    if (!name || !*name) return NULL;
    for (int k = 0; k < AOC_MAX_MOUNTS; k++)
        if (mounts[k].mount_name[0] && !strcmp(mounts[k].mount_name, name)) return &mounts[k];
    return NULL;
}

int aoc_owns(const char *path) {
    plat_mutex_lock_shared(&lock);
    int r = find_mount_for_path_locked(path) != NULL;
    plat_mutex_unlock_shared(&lock);
    return r;
}

int aoc_handle(uint64_t h) {
    return h > AOC_HANDLE_BASE && h < AOC_HANDLE_BASE + (uint64_t)AOC_MAX_MOUNTS * AOC_SLOTS;
}

static void free_mount_locked(AocMount *m) {
    for (int j = 0; j < AOC_SLOTS; j++) free(m->handle_buf[j]);
    if (m->image) plat_file_close(m->image);
    free(m->idx);
    memset(m, 0, sizeof *m);
}

static void mount_fail(AocMount *m, const char *fmt, ...) __attribute__((noreturn, format(printf, 2, 3)));
static void mount_fail(AocMount *m, const char *fmt, ...) {
    char msg[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    free_mount_locked(m);
    plat_mutex_unlock(&lock);
    rt_fatal("aoc: %s", msg);
}
#define mneed(m, c, msg) do { if (!(c)) mount_fail((m), "%s", (msg)); } while (0)
#define mfatal(m, ...) mount_fail((m), __VA_ARGS__)

uint32_t aoc_mount(const char *name, uint32_t index) {
    if (!name || !*name || !romfs_path_valid_relative(name) || strlen(name) >= sizeof mounts[0].mount_name)
        return FS_R_INVALID;
    scan();
    int present = 0;
    for (int i = 0; i < aoc_n; i++)
        if (aoc_ids[i] == index) present = 1;
    if (!present) return FS_R_PATH_NOT_FOUND;
    plat_mutex_lock(&lock);
    AocMount *existing = find_mount_by_name_locked(name);
    if (existing) {
        int same = existing->mount_index == index;
        plat_mutex_unlock(&lock);
        return same ? 0 : FS_R_ALREADY_EXISTS;
    }
    AocMount *m = NULL;
    for (int k = 0; k < AOC_MAX_MOUNTS; k++)
        if (!mounts[k].mount_name[0]) { m = &mounts[k]; break; }
    if (!m) {
        plat_mutex_unlock(&lock);
        rt_fatal("aoc: mount table full (%d)", AOC_MAX_MOUNTS);
    }
    char path[1900];
    snprintf(path, sizeof path, "%s/aoc-%u/aoc-index.bin", aoc_root, index);
    uint64_t size = 0;
    m->idx = plat_file_read(path, &size);
    if (!m->idx) mfatal(m, "add-on content %u has no readable index %s", index, path);
    mneed(m, size >= 24 && size < (64 << 20), "index size");
    m->idx_size = (size_t)size;
    if (!memcmp(m->idx, "TOTKRFS2", 8)) {
        mneed(m, m->idx_size >= 72, "v2 index size");
        m->is_v2 = 1;
        uint64_t v2_nup_size = 0;
        uint32_t v2_nup_path_len = 0, v2_flags = 0;
        uint8_t v2_toc_sha[32];
        memcpy(&m->rows, m->idx + 8, 8);
        memcpy(&m->strings_off, m->idx + 16, 8);
        memcpy(&v2_nup_size, m->idx + 24, 8);
        memcpy(v2_toc_sha, m->idx + 32, 32);
        memcpy(&v2_nup_path_len, m->idx + 64, 4);
        memcpy(&v2_flags, m->idx + 68, 4);
        mneed(m, m->rows < 1000000 && m->strings_off == 72 + m->rows * 32 &&
                     m->strings_off <= m->idx_size && v2_nup_path_len > 1 &&
                     v2_nup_path_len <= m->idx_size - m->strings_off &&
                     m->idx[m->strings_off + v2_nup_path_len - 1] == 0 && v2_flags == 0,
              "v2 index layout");
        const char *emb = (const char *)(m->idx + m->strings_off);
        m->image = plat_file_open(emb);
        if (m->image) {
            snprintf(path, sizeof path, "%s", emb);
        } else {
            const char *base = plat_last_sep(emb);
            base = base ? base + 1 : emb;
            snprintf(path, sizeof path, "%s/%s", aoc_root, base);
            m->image = plat_file_open(path);
        }
        if (!m->image) mfatal(m, "add-on content %u direct-NUP target %s missing", index, emb);
        PlatFileId id;
        mneed(m, plat_file_id(m->image, &id) && id.size == v2_nup_size && id.size >= 0x80, "v2 nup size");
        uint8_t sb[0x80];
        mneed(m, plat_file_pread(m->image, sb, sizeof sb, 0) == (int64_t)sizeof sb, "v2 nup superblock");
        mneed(m, !memcmp(sb, "NUP\x01", 4) && !memcmp(sb + 24, v2_toc_sha, 32), "v2 nup toc sha");
        const char *previous = NULL;
        for (uint64_t i = 0; i < m->rows; i++) {
            Row r = row_at(m, i);
            mneed(m, r.codec <= 1 && (r.codec != 0 || r.stored_size == r.size) &&
                         r.offset <= id.size && r.stored_size <= id.size - r.offset &&
                         r.name < m->idx_size - m->strings_off && r.len > 1 &&
                         r.len <= m->idx_size - m->strings_off - r.name &&
                         row_name(m, r)[r.len - 1] == 0 && strlen(row_name(m, r)) == r.len - 1,
                  "v2 index row");
            mneed(m, !previous || strcmp(previous, row_name(m, r)) < 0, "sorted paths");
            previous = row_name(m, r);
        }
    } else {
        mneed(m, !memcmp(m->idx, "TOTKRFS1", 8), "index format");
        m->is_v2 = 0;
        memcpy(&m->rows, m->idx + 8, 8);
        memcpy(&m->strings_off, m->idx + 16, 8);
        mneed(m, m->rows < 1000000 && m->strings_off == 24 + m->rows * 24 && m->strings_off < m->idx_size, "index layout");
        snprintf(path, sizeof path, "%s/aoc-%u/romfs.bin", aoc_root, index);
        m->image = plat_file_open(path);
        if (!m->image) mfatal(m, "add-on content %u has no readable image %s", index, path);
        PlatFileId id;
        mneed(m, plat_file_id(m->image, &id), "image size");
        const char *previous = NULL;
        for (uint64_t i = 0; i < m->rows; i++) {
            Row r = row_at(m, i);
            mneed(m, r.offset <= id.size && r.size <= id.size - r.offset &&
                         r.name < m->idx_size - m->strings_off && r.len > 1 && r.len <= m->idx_size - m->strings_off - r.name &&
                         row_name(m, r)[r.len - 1] == 0 && strlen(row_name(m, r)) == r.len - 1,
                  "index row");
            mneed(m, !previous || strcmp(previous, row_name(m, r)) < 0, "sorted paths");
            previous = row_name(m, r);
        }
    }
    memset(m->handles, 0, sizeof m->handles);
    memset(m->handle_buf, 0, sizeof m->handle_buf);
    memset(m->handle_buf_size, 0, sizeof m->handle_buf_size);
    m->mount_index = index;
    snprintf(m->mount_name, sizeof m->mount_name, "%s", name);
    uint64_t nrows = m->rows;
    int is_v2 = m->is_v2;
    plat_mutex_unlock(&lock);
    rt_log("fs mount %s: -> add-on content %u (%s), %llu files, %s", name, index,
           is_v2 ? "TOTKRFS2 direct-NUP" : "TOTKRFS1", (unsigned long long)nrows, path);
    return 0;
}

uint32_t aoc_unmount(const char *name) {
    if (!name) return FS_R_INVALID;
    plat_mutex_lock(&lock);
    AocMount *m = find_mount_by_name_locked(name);
    if (!m) {
        plat_mutex_unlock(&lock);
        return FS_R_INVALID;
    }
    free_mount_locked(m);
    plat_mutex_unlock(&lock);
    rt_log("fs unmount %s: add-on content", name);
    return 0;
}

uint32_t aoc_open(uint64_t *out, const char *path, int mode) {
    if (!out) return FS_R_INVALID;
    plat_mutex_lock(&lock);
    AocMount *m = find_mount_for_path_locked(path);
    if (!m) {
        plat_mutex_unlock(&lock);
        return FS_R_INVALID;
    }
    if (mode != FS_OPEN_READ) {
        plat_mutex_unlock(&lock);
        return FS_R_UNSUPPORTED_OPEN;
    }
    char norm[4096];
    const char *p = romfs_path_norm(m->mount_name, path, norm, sizeof norm);
    uint64_t i = p ? find_row(m, p) : UINT64_MAX;
    if (i == UINT64_MAX) {
        plat_mutex_unlock(&lock);
        return FS_R_PATH_NOT_FOUND;
    }
    uint8_t *zbuf = NULL;
    uint64_t zsize = 0;
    if (m->is_v2) {
        Row r = row_at(m, i);
        if (r.codec == 1 && r.size > 0) {
            uint8_t *comp = malloc((size_t)r.stored_size);
            zbuf = malloc((size_t)r.size);
            if (!comp || !zbuf) {
                free(comp);
                free(zbuf);
                plat_mutex_unlock(&lock);
                rt_fatal("aoc: zstd out of memory (%llu bytes)", (unsigned long long)r.size);
            }
            uint64_t done = 0;
            while (done < r.stored_size) {
                uint32_t chunk = r.stored_size - done > (1u << 20) ? (1u << 20) : (uint32_t)(r.stored_size - done);
                int64_t got = plat_file_pread(m->image, comp + done, chunk, r.offset + done);
                if (got <= 0) {
                    free(comp);
                    free(zbuf);
                    plat_mutex_unlock(&lock);
                    rt_fatal("aoc: zstd read failure at %#llx", (unsigned long long)(r.offset + done));
                }
                done += (uint64_t)got;
            }
            size_t dec = ZSTD_decompress(zbuf, (size_t)r.size, comp, (size_t)r.stored_size);
            free(comp);
            if (ZSTD_isError(dec) || dec != (size_t)r.size) {
                free(zbuf);
                plat_mutex_unlock(&lock);
                rt_fatal("aoc: zstd decompress failed (%s)", ZSTD_getErrorName(dec));
            }
            zsize = r.size;
        }
    }
    uint64_t mi = (uint64_t)(m - mounts);
    for (int j = 1; j < AOC_SLOTS; j++)
        if (!m->handles[j]) {
            m->handles[j] = i + 1;
            m->handle_buf[j] = zbuf;
            m->handle_buf_size[j] = zsize;
            *out = AOC_HANDLE_BASE + mi * AOC_SLOTS + (uint64_t)j;
            plat_mutex_unlock(&lock);
            return 0;
        }
    free(zbuf);
    plat_mutex_unlock(&lock);
    rt_fatal("aoc: file handle table full (%d) on mount %s", AOC_SLOTS, m->mount_name);
    return FS_R_INVALID;
}

static AocMount *source_locked(uint64_t h, Row *r) {
    if (!aoc_handle(h)) return NULL;
    uint64_t rel = h - AOC_HANDLE_BASE;
    uint64_t mi = rel / AOC_SLOTS, slot = rel % AOC_SLOTS;
    if (mi >= AOC_MAX_MOUNTS || slot == 0 || slot >= AOC_SLOTS) return NULL;
    AocMount *m = &mounts[mi];
    uint64_t i = m->handles[slot];
    if (!i || !m->idx) return NULL;
    if (r) *r = row_at(m, i - 1);
    return m;
}

uint32_t aoc_read(uint64_t *out, uint64_t h, int64_t offset, void *buffer, uint64_t size) {
    Row r;
    if (!out || offset < 0) return FS_R_INVALID;
    plat_mutex_lock_shared(&lock);
    AocMount *m = source_locked(h, &r);
    if (!m || (uint64_t)offset > r.size || (!buffer && size)) {
        plat_mutex_unlock_shared(&lock);
        return FS_R_INVALID;
    }
    uint64_t slot = (h - AOC_HANDLE_BASE) % AOC_SLOTS;
    const uint8_t *zb = m->handle_buf[slot];
    uint64_t n = size < r.size - (uint64_t)offset ? size : r.size - (uint64_t)offset;
    if (zb) {
        if (n) {
            mem_thaw((uintptr_t)buffer, (size_t)n);
            memcpy(buffer, zb + (uint64_t)offset, (size_t)n);
        }
        plat_mutex_unlock_shared(&lock);
        *out = n;
        return 0;
    }
    uint64_t done = 0;
    while (done < n) {
        uint32_t chunk = n - done > (1u << 20) ? (1u << 20) : (uint32_t)(n - done);
        mem_thaw((uintptr_t)buffer + done, chunk);
        int64_t got = plat_file_pread(m->image, (uint8_t *)buffer + done, chunk, r.offset + (uint64_t)offset + done);
        if (got <= 0) rt_fatal("aoc: read failure at %#llx", (unsigned long long)(r.offset + offset + done));
        done += (uint64_t)got;
    }
    plat_mutex_unlock_shared(&lock);
    *out = done;
    return 0;
}

uint32_t aoc_size(int64_t *out, uint64_t h) {
    Row r;
    if (!out) return FS_R_INVALID;
    plat_mutex_lock_shared(&lock);
    int ok = source_locked(h, &r) != NULL;
    plat_mutex_unlock_shared(&lock);
    if (!ok) return FS_R_INVALID;
    *out = (int64_t)r.size;
    return 0;
}

void aoc_close(uint64_t h) {
    if (!aoc_handle(h)) rt_fatal("aoc: close of invalid file handle %#llx", (unsigned long long)h);
    uint64_t rel = h - AOC_HANDLE_BASE;
    uint64_t mi = rel / AOC_SLOTS, slot = rel % AOC_SLOTS;
    plat_mutex_lock(&lock);
    uint8_t *zb = NULL;
    if (mi < AOC_MAX_MOUNTS && slot < AOC_SLOTS) {
        mounts[mi].handles[slot] = 0;
        zb = mounts[mi].handle_buf[slot];
        mounts[mi].handle_buf[slot] = NULL;
        mounts[mi].handle_buf_size[slot] = 0;
    }
    plat_mutex_unlock(&lock);
    free(zb);
}

uint32_t aoc_entry_type(int *out, const char *path) {
    if (!out) return FS_R_INVALID;
    plat_mutex_lock_shared(&lock);
    uint32_t r = FS_R_INVALID;
    AocMount *m = find_mount_for_path_locked(path);
    if (m) {
        char norm[4096];
        const char *p = romfs_path_norm(m->mount_name, path, norm, sizeof norm);
        char dir[4200];
        int matches = 0;
        if (!p) {
            // Root directory of the AOC mount ("aoc:/", "aocup://")
            size_t mn = strlen(m->mount_name);
            const char *rest = path + mn + 1;
            while (*rest == '/') rest++;
            if (*rest == 0) {
                *out = FS_ENTRY_DIRECTORY;
                r = 0;
            } else {
                r = FS_R_PATH_NOT_FOUND;
            }
        } else if (find_row(m, p) != UINT64_MAX) {
            *out = FS_ENTRY_FILE;
            r = 0;
        } else if (snprintf(dir, sizeof dir, "%s/", p) < (int)sizeof dir) {
            lower_bound(m, dir, strlen(dir), &matches);
            r = matches ? 0 : FS_R_PATH_NOT_FOUND;
            if (matches) *out = FS_ENTRY_DIRECTORY;
        }
    }
    plat_mutex_unlock_shared(&lock);
    return r;
}

int aoc_list_dir(const char *path, int (*cb)(const char *name, int kind, uint64_t size, void *ctx), void *ctx) {
    plat_mutex_lock_shared(&lock);
    AocMount *m = find_mount_for_path_locked(path);
    if (!m) {
        plat_mutex_unlock_shared(&lock);
        return PLAT_FS_NOT_FOUND;
    }
    size_t mlen = strlen(m->mount_name);
    if (path[mlen] != ':' || path[mlen + 1] != '/') {
        plat_mutex_unlock_shared(&lock);
        return PLAT_FS_NOT_FOUND;
    }
    const char *rel = path + mlen + 2;
    while (*rel == '/') rel++;
    char prefix[4096];
    size_t plen = 0;
    size_t rlen = strlen(rel);
    while (rlen > 0 && rel[rlen - 1] == '/') rlen--;
    if (rlen > 0) {
        char rel_clean[4096];
        size_t cn = 0;
        for (size_t k = 0; k < rlen; k++) {
            if (rel[k] == '/' && k + 1 < rlen && rel[k + 1] == '/') continue;
            if (cn + 1 >= sizeof rel_clean) { plat_mutex_unlock_shared(&lock); return PLAT_FS_NOT_FOUND; }
            rel_clean[cn++] = rel[k];
        }
        rel_clean[cn] = 0;
        if (!romfs_path_valid_relative(rel_clean)) { plat_mutex_unlock_shared(&lock); return PLAT_FS_NOT_FOUND; }
        int n = snprintf(prefix, sizeof prefix, "%s/", rel_clean);
        if (n < 0 || n >= (int)sizeof prefix) { plat_mutex_unlock_shared(&lock); return PLAT_FS_NOT_FOUND; }
        plen = (size_t)n;
        int matches = 0;
        lower_bound(m, prefix, plen, &matches);
        if (!matches) { plat_mutex_unlock_shared(&lock); return PLAT_FS_NOT_FOUND; }
    } else {
        prefix[0] = 0;
    }
    char last_dir[769] = "";
    size_t last_dlen = 0;
    int dummy = 0;
    uint64_t i = plen ? lower_bound(m, prefix, plen, &dummy) : 0;
    for (; i < m->rows; i++) {
        Row r = row_at(m, i);
        const char *name = row_name(m, r);
        if (plen && strncmp(name, prefix, plen)) break;
        const char *rest = name + plen;
        const char *slash = strchr(rest, '/');
        if (slash) {
            size_t dlen = (size_t)(slash - rest);
            if (dlen > 0 && dlen < sizeof last_dir &&
                (dlen != last_dlen || memcmp(rest, last_dir, dlen))) {
                memcpy(last_dir, rest, dlen);
                last_dir[dlen] = 0;
                last_dlen = dlen;
                if (!cb(last_dir, PLAT_FS_DIR, 0, ctx)) break;
            }
        } else if (*rest) {
            if (!cb(rest, PLAT_FS_FILE, r.size, ctx)) break;
        }
    }
    plat_mutex_unlock_shared(&lock);
    return PLAT_FS_OK;
}
