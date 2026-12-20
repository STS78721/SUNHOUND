// H.264 decoding on Linux / SDL hosts via FFmpeg's libavcodec + libavutil (loaded at runtime with dlopen).
//
// When built with FFmpeg headers in the include path (e.g. our pinned Sniper LGPL FFmpeg 7.1 in runtime/deps/include,
// or system libavcodec-dev), the compiled struct layouts (AVFrame, AVPacket, AVCodecContext) match the exact major
// SONAMEs we dlopen (libavcodec.so.<LIBAVCODEC_VERSION_MAJOR>, libavutil.so.<LIBAVUTIL_VERSION_MAJOR>), eliminating
// cross-version ABI UB while keeping zero hard link-time dependency on FFmpeg.
//
// Search order: executable directory ($ORIGIN via /proc/self/exe) first, then default dynamic linker search paths.
// Packets go in as Annex B (length-prefixed MP4/avcC samples are converted to start codes, with SPS/PPS prepended
// after open or flush). Decoded pictures are converted to packed NV12 in display order.
#include <stdlib.h>
#include <string.h>

#include "h264.h"
#include "host.h"

#ifndef HAVE_FFMPEG_H264
#  if defined(__has_include)
#    if __has_include(<libavcodec/avcodec.h>) && __has_include(<libavutil/frame.h>)
#      define HAVE_FFMPEG_H264 1
#    endif
#  endif
#endif

#if defined(HAVE_FFMPEG_H264) && HAVE_FFMPEG_H264

#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <stddef.h>
#include <stdio.h>
#include <unistd.h>

#include <libavcodec/avcodec.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/pixfmt.h>

#include "platform/platform.h"

#define H264_STR2(x) #x
#define H264_STR(x) H264_STR2(x)

typedef struct {
    int ok;
    void *avutil;
    void *avcodec;
    const AVCodec *(*find_decoder)(enum AVCodecID id);
    AVCodecContext *(*alloc_context3)(const AVCodec *codec);
    int (*open2)(AVCodecContext *avctx, const AVCodec *codec, AVDictionary **options);
    int (*send_packet)(AVCodecContext *avctx, const AVPacket *avpkt);
    int (*receive_frame)(AVCodecContext *avctx, AVFrame *frame);
    void (*flush_buffers)(AVCodecContext *avctx);
    void (*free_context)(AVCodecContext **avctx);
    AVPacket *(*packet_alloc)(void);
    void (*packet_free)(AVPacket **pkt);
    void (*packet_unref)(AVPacket *pkt);
    AVFrame *(*frame_alloc)(void);
    void (*frame_free)(AVFrame **frame);
    void (*frame_unref)(AVFrame *frame);
} FFmpegApi;

static FFmpegApi g_ff;
static PlatOnce g_ff_once = PLAT_ONCE_INIT;

static void *dlopen_origin_or_sys(const char *soname, int flags) {
    char exe[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n > 0) {
        exe[n] = '\0';
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = '\0';
            char path[PATH_MAX + 128];
            int k = snprintf(path, sizeof path, "%s/%s", exe, soname);
            if (k > 0 && (size_t)k < sizeof path) {
                void *h = dlopen(path, flags);
                if (h) return h;
            }
        }
    }
    return dlopen(soname, flags);
}

static void ff_load(void *arg) {
    (void)arg;
    const char *util_so = "libavutil.so." H264_STR(LIBAVUTIL_VERSION_MAJOR);
    const char *codec_so = "libavcodec.so." H264_STR(LIBAVCODEC_VERSION_MAJOR);

    // Load libavutil with RTLD_GLOBAL first so bundled libavcodec resolves its symbols from the same directory.
    g_ff.avutil = dlopen_origin_or_sys(util_so, RTLD_LAZY | RTLD_GLOBAL);
    if (!g_ff.avutil) {
        rt_log("h264: could not load %s (%s)", util_so, dlerror() ? dlerror() : "unknown");
        return;
    }
    g_ff.avcodec = dlopen_origin_or_sys(codec_so, RTLD_LAZY | RTLD_LOCAL);
    if (!g_ff.avcodec) {
        rt_log("h264: could not load %s (%s)", codec_so, dlerror() ? dlerror() : "unknown");
        return;
    }

#define LOAD_SYM(lib, field, sym)                                                                                      \
    do {                                                                                                               \
        *(void **)(&g_ff.field) = dlsym(g_ff.lib, #sym);                                                               \
        if (!g_ff.field) {                                                                                             \
            rt_log("h264: missing symbol %s in %s", #sym, #lib);                                                       \
            return;                                                                                                    \
        }                                                                                                              \
    } while (0)

    LOAD_SYM(avcodec, find_decoder, avcodec_find_decoder);
    LOAD_SYM(avcodec, alloc_context3, avcodec_alloc_context3);
    LOAD_SYM(avcodec, open2, avcodec_open2);
    LOAD_SYM(avcodec, send_packet, avcodec_send_packet);
    LOAD_SYM(avcodec, receive_frame, avcodec_receive_frame);
    LOAD_SYM(avcodec, flush_buffers, avcodec_flush_buffers);
    LOAD_SYM(avcodec, free_context, avcodec_free_context);
    LOAD_SYM(avcodec, packet_alloc, av_packet_alloc);
    LOAD_SYM(avcodec, packet_free, av_packet_free);
    LOAD_SYM(avcodec, packet_unref, av_packet_unref);

    LOAD_SYM(avutil, frame_alloc, av_frame_alloc);
    LOAD_SYM(avutil, frame_free, av_frame_free);
    LOAD_SYM(avutil, frame_unref, av_frame_unref);

#undef LOAD_SYM

    g_ff.ok = 1;
}

static int ff_ensure(void) {
    plat_once(&g_ff_once, ff_load, NULL);
    return g_ff.ok;
}

struct H264Dec {
    AVCodecContext *ctx;
    AVPacket *pkt;
    AVFrame *frame;
    unsigned w, h;
    uint8_t *header;
    size_t header_size;
    int need_header, nal_len;
    uint8_t *scratch;
    size_t scratch_cap;
    unsigned failures;
    int64_t last_pts;
    int have_last;
};

const char *h264_backend(void) {
    return ff_ensure() ? "FFmpeg (libavcodec)" : "FFmpeg (libavcodec not found)";
}

static void grow_buf(uint8_t **o, size_t *cap, size_t need) {
    size_t padded = need + AV_INPUT_BUFFER_PADDING_SIZE;
    if (padded <= *cap) return;
    size_t ncap = padded * 2;
    uint8_t *p = realloc(*o, ncap);
    if (!p) rt_fatal("h264: out of memory");
    *o = p;
    *cap = ncap;
}

static void put_nal(uint8_t **o, size_t *n, size_t *cap, const uint8_t *p, size_t len) {
    grow_buf(o, cap, *n + len + 4);
    static const uint8_t sc[4] = {0, 0, 0, 1};
    memcpy(*o + *n, sc, 4);
    memcpy(*o + *n + 4, p, len);
    *n += len + 4;
}

// avcC (ISO 14496-15): 1, profile, compat, level, 0xfc | length size - 1, 0xe0 | SPS count, (u16 size, SPS)*, PPS
// count, (u16 size, PPS)*. Anything else is taken as Annex B already.
static void read_config(H264Dec *d, const uint8_t *p, size_t n) {
    d->nal_len = 4;
    if (!p || !n) return;
    if (n >= 7 && p[0] == 1) {
        d->nal_len = (p[4] & 3) + 1;
        size_t at = 5, cap = 0;
        for (int set = 0; set < 2 && at < n; set++) {
            unsigned count = set ? p[at] : p[at] & 31;
            at++;
            for (unsigned k = 0; k < count && at + 2 <= n; k++) {
                size_t len = (size_t)p[at] << 8 | p[at + 1];
                at += 2;
                if (at + len > n) break;
                put_nal(&d->header, &d->header_size, &cap, p + at, len);
                at += len;
            }
        }
    } else {
        d->header = malloc(n);
        if (!d->header) rt_fatal("h264: out of memory");
        memcpy(d->header, p, n);
        d->header_size = n;
    }
}

static int annexb(const uint8_t *p, size_t n) {
    return n >= 4 && p[0] == 0 && p[1] == 0 && (p[2] == 1 || (p[2] == 0 && p[3] == 1));
}

// The packet as Annex B in d->scratch (with SPS/PPS in front when owed, plus AV_INPUT_BUFFER_PADDING_SIZE trailing 0s).
static size_t prepare(H264Dec *d, const uint8_t *p, size_t n) {
    size_t out = 0;
    if (d->need_header && d->header_size) {
        grow_buf(&d->scratch, &d->scratch_cap, d->header_size);
        memcpy(d->scratch, d->header, d->header_size);
        out = d->header_size;
    }
    d->need_header = 0;
    if (annexb(p, n)) {
        grow_buf(&d->scratch, &d->scratch_cap, out + n);
        memcpy(d->scratch + out, p, n);
        out += n;
    } else {
        for (size_t at = 0; at + (size_t)d->nal_len <= n;) {
            size_t len = 0;
            for (int k = 0; k < d->nal_len; k++) len = len << 8 | p[at + k];
            at += (size_t)d->nal_len;
            if (len > n - at) len = n - at;
            put_nal(&d->scratch, &out, &d->scratch_cap, p + at, len);
            at += len;
        }
    }
    if (out) {
        grow_buf(&d->scratch, &d->scratch_cap, out);
        memset(d->scratch + out, 0, AV_INPUT_BUFFER_PADDING_SIZE);
    }
    return out;
}

H264Dec *h264_open(unsigned w, unsigned h, const uint8_t *config, size_t config_size) {
    if (!ff_ensure()) return NULL;
    const AVCodec *codec = g_ff.find_decoder(AV_CODEC_ID_H264);
    if (!codec) {
        rt_log("h264: libavcodec has no H.264 decoder");
        return NULL;
    }
    H264Dec *d = calloc(1, sizeof *d);
    if (!d) rt_fatal("h264: out of memory");
    d->w = w;
    d->h = h;
    d->need_header = 1;
    read_config(d, config, config_size);

    d->ctx = g_ff.alloc_context3(codec);
    d->pkt = g_ff.packet_alloc();
    d->frame = g_ff.frame_alloc();
    if (!d->ctx || !d->pkt || !d->frame) {
        h264_close(d);
        return NULL;
    }
    // Slice threading only: frame threading adds N frames of extra reorder delay that can exhaust the game's pool.
    d->ctx->thread_type = FF_THREAD_SLICE;
    d->ctx->thread_count = 2;
    if (w && h) {
        d->ctx->width = (int)w;
        d->ctx->height = (int)h;
    }
    int err = g_ff.open2(d->ctx, codec, NULL);
    if (err < 0) {
        rt_log("h264: avcodec_open2 failed for %ux%u (%d)", w, h, err);
        h264_close(d);
        return NULL;
    }
    return d;
}

static int take_frame(H264Dec *d, const AVFrame *f, H264Pic *pic) {
    if (!f || f->width <= 0 || f->height <= 0 || !f->data[0]) return 0;
    unsigned fw = (unsigned)f->width, fh = (unsigned)f->height;
    unsigned w = (d->w && d->w < fw) ? d->w : fw;
    unsigned h = (d->h && d->h < fh) ? d->h : fh;
    size_t cwid = (w + 1) / 2, chei = (h + 1) / 2;
    uint8_t *o = malloc((size_t)w * h + 2 * cwid * chei);
    if (!o) rt_fatal("h264: out of memory for a %ux%u picture", w, h);

    if (f->format == AV_PIX_FMT_NV12 && f->data[1]) {
        for (unsigned y = 0; y < h; y++)
            memcpy(o + (size_t)y * w, f->data[0] + (ptrdiff_t)y * f->linesize[0], w);
        uint8_t *uv = o + (size_t)w * h;
        for (size_t y = 0; y < chei; y++)
            memcpy(uv + y * 2 * cwid, f->data[1] + (ptrdiff_t)y * f->linesize[1], 2 * cwid);
    } else if ((f->format == AV_PIX_FMT_YUV420P || f->format == AV_PIX_FMT_YUVJ420P) && f->data[1] && f->data[2]) {
        for (unsigned y = 0; y < h; y++)
            memcpy(o + (size_t)y * w, f->data[0] + (ptrdiff_t)y * f->linesize[0], w);
        uint8_t *uv = o + (size_t)w * h;
        for (size_t y = 0; y < chei; y++) {
            const uint8_t *u = f->data[1] + (ptrdiff_t)y * f->linesize[1];
            const uint8_t *v = f->data[2] + (ptrdiff_t)y * f->linesize[2];
            uint8_t *dst = uv + y * 2 * cwid;
            for (size_t x = 0; x < cwid; x++) {
                dst[2 * x] = u[x];
                dst[2 * x + 1] = v[x];
            }
        }
    } else if (f->format == AV_PIX_FMT_YUV420P10LE && f->data[1] && f->data[2]) {
        for (unsigned y = 0; y < h; y++) {
            const uint16_t *src = (const uint16_t *)(f->data[0] + (ptrdiff_t)y * f->linesize[0]);
            uint8_t *dst = o + (size_t)y * w;
            for (unsigned x = 0; x < w; x++) dst[x] = (uint8_t)(src[x] >> 2);
        }
        uint8_t *uv = o + (size_t)w * h;
        for (size_t y = 0; y < chei; y++) {
            const uint16_t *u = (const uint16_t *)(f->data[1] + (ptrdiff_t)y * f->linesize[1]);
            const uint16_t *v = (const uint16_t *)(f->data[2] + (ptrdiff_t)y * f->linesize[2]);
            uint8_t *dst = uv + y * 2 * cwid;
            for (size_t x = 0; x < cwid; x++) {
                dst[2 * x] = (uint8_t)(u[x] >> 2);
                dst[2 * x + 1] = (uint8_t)(v[x] >> 2);
            }
        }
    } else {
        if (d->failures++ < 4) rt_log("h264: unsupported FFmpeg pixel format %d", f->format);
        for (unsigned y = 0; y < h; y++)
            memcpy(o + (size_t)y * w, f->data[0] + (ptrdiff_t)y * f->linesize[0], w);
        memset(o + (size_t)w * h, 128, 2 * cwid * chei);
    }

    int64_t pts = (f->pts != AV_NOPTS_VALUE) ? f->pts
                : (f->best_effort_timestamp != AV_NOPTS_VALUE ? f->best_effort_timestamp : d->last_pts);
    *pic = (H264Pic){o, (uint16_t)w, (uint16_t)h, pts};
    if (d->have_last && pic->pts < d->last_pts && d->failures++ < 4)
        rt_log("h264: picture at %lld us came out after one at %lld us (out of display order)",
               (long long)(pic->pts / 1000), (long long)(d->last_pts / 1000));
    d->last_pts = pic->pts;
    d->have_last = 1;
    return 1;
}

static void drain(H264Dec *d, H264Pic *out, int *n, int max) {
    for (;;) {
        int r = g_ff.receive_frame(d->ctx, d->frame);
        if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) return;
        if (r < 0) {
            if (d->failures++ < 4) rt_log("h264: avcodec_receive_frame failed (%d)", r);
            return;
        }
        H264Pic pic;
        if (take_frame(d, d->frame, &pic)) {
            if (*n < max) out[(*n)++] = pic;
            else free(pic.nv12), rt_log("h264: a picture past the caller's room was dropped");
        }
        g_ff.frame_unref(d->frame);
    }
}

int h264_decode(H264Dec *d, const uint8_t *data, size_t size, int64_t pts, int end, H264Pic *out, int max) {
    if (!d || !d->ctx) return 0;
    int n = 0;
    if (data && size) {
        size_t len = prepare(d, data, size);
        if (len && len <= (size_t)INT_MAX) {
            for (int tries = 0; tries < 64; tries++) {
                g_ff.packet_unref(d->pkt);
                d->pkt->data = d->scratch;
                d->pkt->size = (int)len;
                d->pkt->pts = pts;
                d->pkt->dts = pts;
                int r = g_ff.send_packet(d->ctx, d->pkt);
                d->pkt->data = NULL;
                d->pkt->size = 0;
                if (r != AVERROR(EAGAIN)) {
                    if (r < 0 && d->failures++ < 4) rt_log("h264: avcodec_send_packet failed (%d)", r);
                    break;
                }
                int before = n;
                drain(d, out, &n, max);
                if (n == before && tries) break;
            }
        }
    }
    drain(d, out, &n, max);
    if (end) {
        g_ff.send_packet(d->ctx, NULL);
        drain(d, out, &n, max);
        g_ff.flush_buffers(d->ctx);
        d->need_header = 1;
    }
    return n;
}

void h264_flush(H264Dec *d) {
    if (!d) return;
    if (d->ctx) g_ff.flush_buffers(d->ctx);
    d->need_header = 1;
    d->have_last = 0;
}

void h264_close(H264Dec *d) {
    if (!d) return;
    if (d->frame) g_ff.frame_free(&d->frame);
    if (d->pkt) g_ff.packet_free(&d->pkt);
    if (d->ctx) g_ff.free_context(&d->ctx);
    free(d->header);
    free(d->scratch);
    free(d);
}

#else

H264Dec *h264_open(unsigned w, unsigned h, const uint8_t *config, size_t config_size) {
    (void)w, (void)h, (void)config, (void)config_size;
    return NULL;
}
int h264_decode(H264Dec *d, const uint8_t *data, size_t size, int64_t pts, int end, H264Pic *out, int max) {
    (void)d, (void)data, (void)size, (void)pts, (void)end, (void)out, (void)max;
    return 0;
}
void h264_flush(H264Dec *d) { (void)d; }
void h264_close(H264Dec *d) { (void)d; }
const char *h264_backend(void) { return "none (built without libavcodec headers)"; }

#endif
