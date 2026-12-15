/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
 *
 * libtensixvideo host bridge (ABI v0.2.0): forwards coded packets, video
 * frames, and configuration structs to a Tensix Neo NPU runtime worker over
 * dedicated binary IPC descriptors without performing any host codec math.
 */

#define _POSIX_C_SOURCE 200809L

#include "tensix_video.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef TENSIX_VIDEO_DEFAULT_WORKER
#define TENSIX_VIDEO_DEFAULT_WORKER "/usr/local/share/tensixvideo/tensix_video_worker.py"
#endif

#define TXV_MAGIC        0x54585632u /* "TXV2" */
#define TXV_OP_DEC_OPEN  1u
#define TXV_OP_DEC_SEND  2u
#define TXV_OP_DEC_RECV  3u
#define TXV_OP_DEC_FLUSH 4u
#define TXV_OP_ENC_OPEN  11u
#define TXV_OP_ENC_SEND  12u
#define TXV_OP_ENC_RECV  13u
#define TXV_OP_ENC_FLUSH 14u
#define TXV_OP_CLOSE     99u

#define TXV_PKT_FLAG_EOF (1u << 31)
#define TXV_REQ_FD       3
#define TXV_RESP_FD      4
#define TXV_ERR_CAP      512

#define TXV_DEC_SEND_HDR_LEN 32u
#define TXV_DEC_RECV_HDR_LEN 72u
#define TXV_ENC_SEND_HDR_LEN 72u
#define TXV_ENC_RECV_HDR_LEN 40u

typedef struct TxvWorker {
    pid_t pid;
    int req_fd;  /* parent writes requests to worker */
    int resp_fd; /* parent reads responses from worker */
    char last_error[TXV_ERR_CAP];
} TxvWorker;

struct TensixDecoder {
    TxvWorker worker;
    TensixCodec codec;
    TensixPixelFormat output_pix_fmt;
};

struct TensixEncoder {
    TxvWorker worker;
    TensixCodec codec;
    TensixPixelFormat pix_fmt;
    int width;
    int height;
    uint8_t *extradata;
    size_t extradata_size;
};

static inline void put_le32(uint8_t *dst, uint32_t v)
{
    dst[0] = (uint8_t)(v & 0xffu);
    dst[1] = (uint8_t)((v >> 8) & 0xffu);
    dst[2] = (uint8_t)((v >> 16) & 0xffu);
    dst[3] = (uint8_t)((v >> 24) & 0xffu);
}

static inline void put_le64(uint8_t *dst, uint64_t v)
{
    put_le32(dst, (uint32_t)(v & 0xffffffffu));
    put_le32(dst + 4, (uint32_t)(v >> 32));
}

static inline uint32_t get_le32(const uint8_t *src)
{
    return (uint32_t)src[0]
         | ((uint32_t)src[1] << 8)
         | ((uint32_t)src[2] << 16)
         | ((uint32_t)src[3] << 24);
}

static inline uint64_t get_le64(const uint8_t *src)
{
    return (uint64_t)get_le32(src) | ((uint64_t)get_le32(src + 4) << 32);
}

static void set_error(TxvWorker *w, const char *msg)
{
    if (!w)
        return;
    if (!msg) {
        w->last_error[0] = '\0';
        return;
    }
    snprintf(w->last_error, sizeof(w->last_error), "%s", msg);
}

static int write_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;

    while (done < len) {
        ssize_t n = write(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            return TENSIX_EIO;
        }
        if (n == 0)
            return TENSIX_EIO;
        done += (size_t)n;
    }
    return TENSIX_OK;
}

static int read_all(int fd, void *buf, size_t len)
{
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;

    while (done < len) {
        ssize_t n = read(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            return TENSIX_EIO;
        }
        if (n == 0)
            return TENSIX_EIO;
        done += (size_t)n;
    }
    return TENSIX_OK;
}

static int set_cloexec(int fd)
{
    int flags = fcntl(fd, F_GETFD);
    if (flags < 0)
        return -1;
    return fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
}

static const char *resolve_worker_script(void)
{
    const char *env = getenv("TENSIX_VIDEO_WORKER");
    if (env && env[0] != '\0')
        return env;
    if (access(TENSIX_VIDEO_DEFAULT_WORKER, R_OK) == 0)
        return TENSIX_VIDEO_DEFAULT_WORKER;
    return "worker/tensix_video_worker.py";
}

static const char *resolve_python_bin(void)
{
    const char *env = getenv("TENSIX_VIDEO_PYTHON");
    if (env && env[0] != '\0')
        return env;
    return "python3";
}

static int worker_spawn(TxvWorker *w)
{
    int req_pipe[2]  = { -1, -1 };
    int resp_pipe[2] = { -1, -1 };
    pid_t pid;
    const char *py_bin;
    const char *worker_path;

    memset(w, 0, sizeof(*w));
    w->pid     = -1;
    w->req_fd  = -1;
    w->resp_fd = -1;

    if (pipe(req_pipe) != 0) {
        set_error(w, "failed to create request pipe");
        return TENSIX_EBACKEND;
    }
    if (pipe(resp_pipe) != 0) {
        close(req_pipe[0]);
        close(req_pipe[1]);
        set_error(w, "failed to create response pipe");
        return TENSIX_EBACKEND;
    }

    py_bin      = resolve_python_bin();
    worker_path = resolve_worker_script();

    pid = fork();
    if (pid < 0) {
        close(req_pipe[0]);
        close(req_pipe[1]);
        close(resp_pipe[0]);
        close(resp_pipe[1]);
        set_error(w, "fork() failed for Tensix Neo worker");
        return TENSIX_EBACKEND;
    }

    if (pid == 0) {
        int rfd = req_pipe[0];
        int wfd = resp_pipe[1];
        int devnull;

        close(req_pipe[1]);
        close(resp_pipe[0]);

        if (wfd == TXV_REQ_FD) {
            int tmp = dup(wfd);
            if (tmp < 0)
                _exit(127);
            close(wfd);
            wfd = tmp;
        }
        if (rfd != TXV_REQ_FD) {
            if (dup2(rfd, TXV_REQ_FD) < 0)
                _exit(127);
            close(rfd);
        }
        if (wfd != TXV_RESP_FD) {
            if (dup2(wfd, TXV_RESP_FD) < 0)
                _exit(127);
            close(wfd);
        }

        devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            dup2(devnull, STDIN_FILENO);
            if (devnull > 2)
                close(devnull);
        }
        dup2(STDERR_FILENO, STDOUT_FILENO);

        {
            char *argv[] = {
                (char *)py_bin,
                (char *)"-s",
                (char *)"-B",
                (char *)worker_path,
                (char *)"--req-fd",
                (char *)"3",
                (char *)"--resp-fd",
                (char *)"4",
                NULL
            };
            execvp(py_bin, argv);
        }
        _exit(127);
    }

    close(req_pipe[0]);
    close(resp_pipe[1]);
    set_cloexec(req_pipe[1]);
    set_cloexec(resp_pipe[0]);

    w->pid     = pid;
    w->req_fd  = req_pipe[1];
    w->resp_fd = resp_pipe[0];
    return TENSIX_OK;
}

static int worker_rpc(TxvWorker *w, uint32_t opcode,
                      const uint8_t *hdr_extra, size_t hdr_extra_len,
                      const uint8_t *body, size_t body_len,
                      uint8_t **out_payload, size_t *out_len)
{
    uint8_t req_hdr[16];
    uint8_t resp_hdr[16];
    uint64_t total_req = (uint64_t)hdr_extra_len + (uint64_t)body_len;
    uint32_t magic;
    int32_t status;
    uint64_t resp_len;
    uint8_t *resp_buf = NULL;
    int ret;

    if (out_payload)
        *out_payload = NULL;
    if (out_len)
        *out_len = 0;

    if (!w || w->req_fd < 0 || w->resp_fd < 0)
        return TENSIX_EIO;

    put_le32(req_hdr + 0, TXV_MAGIC);
    put_le32(req_hdr + 4, opcode);
    put_le64(req_hdr + 8, total_req);

    ret = write_all(w->req_fd, req_hdr, sizeof(req_hdr));
    if (ret != TENSIX_OK) {
        set_error(w, "failed to write request header to Tensix Neo worker");
        return ret;
    }
    if (hdr_extra_len > 0) {
        ret = write_all(w->req_fd, hdr_extra, hdr_extra_len);
        if (ret != TENSIX_OK) {
            set_error(w, "failed to write request metadata to Tensix Neo worker");
            return ret;
        }
    }
    if (body_len > 0) {
        ret = write_all(w->req_fd, body, body_len);
        if (ret != TENSIX_OK) {
            set_error(w, "failed to write request payload to Tensix Neo worker");
            return ret;
        }
    }

    ret = read_all(w->resp_fd, resp_hdr, sizeof(resp_hdr));
    if (ret != TENSIX_OK) {
        set_error(w, "Tensix Neo worker closed connection unexpectedly");
        return ret;
    }

    magic    = get_le32(resp_hdr + 0);
    status   = (int32_t)get_le32(resp_hdr + 4);
    resp_len = get_le64(resp_hdr + 8);

    if (magic != TXV_MAGIC) {
        set_error(w, "invalid protocol magic from Tensix Neo worker");
        return TENSIX_EIO;
    }

    if (resp_len > 0) {
        if (resp_len > (uint64_t)(256u * 1024u * 1024u)) {
            set_error(w, "response payload exceeds safety limit");
            return TENSIX_EIO;
        }
        resp_buf = (uint8_t *)malloc((size_t)resp_len + 1u);
        if (!resp_buf)
            return TENSIX_ENOMEM;
        ret = read_all(w->resp_fd, resp_buf, (size_t)resp_len);
        if (ret != TENSIX_OK) {
            free(resp_buf);
            set_error(w, "truncated response payload from Tensix Neo worker");
            return ret;
        }
        resp_buf[resp_len] = '\0';
    }

    if (status < 0) {
        if (resp_buf && resp_len > 0) {
            set_error(w, (const char *)resp_buf);
        } else {
            set_error(w, tensix_status_str(status));
        }
        free(resp_buf);
        return (int)status;
    }

    if (out_payload) {
        *out_payload = resp_buf;
        if (out_len)
            *out_len = (size_t)resp_len;
    } else {
        free(resp_buf);
    }

    return TENSIX_OK;
}

static void worker_shutdown(TxvWorker *w)
{
    if (!w)
        return;

    if (w->req_fd >= 0 && w->resp_fd >= 0) {
        (void)worker_rpc(w, TXV_OP_CLOSE, NULL, 0, NULL, 0, NULL, NULL);
    }
    if (w->req_fd >= 0) {
        close(w->req_fd);
        w->req_fd = -1;
    }
    if (w->resp_fd >= 0) {
        close(w->resp_fd);
        w->resp_fd = -1;
    }
    if (w->pid > 0) {
        int st = 0;
        while (waitpid(w->pid, &st, 0) < 0 && errno == EINTR) {
            /* retry */
        }
        w->pid = -1;
    }
}

static void json_escape(char *dst, size_t cap, const char *src)
{
    size_t out = 0;
    if (!src) {
        if (cap > 0)
            dst[0] = '\0';
        return;
    }
    for (; *src && out + 2 < cap; ++src) {
        if (*src == '"' || *src == '\\') {
            dst[out++] = '\\';
            dst[out++] = *src;
        } else if ((unsigned char)*src >= 0x20u) {
            dst[out++] = *src;
        }
    }
    dst[out] = '\0';
}

static int valid_pix_fmt(TensixPixelFormat fmt)
{
    return fmt == TENSIX_PIX_FMT_YUV420P || fmt == TENSIX_PIX_FMT_NV12;
}

static int valid_rc_mode(TensixRateControlMode mode)
{
    return mode >= TENSIX_RC_AUTO && mode <= TENSIX_RC_VBR;
}

static int valid_preset(const char *preset)
{
    static const char *const presets[] = {
        "ultrafast", "superfast", "veryfast", "faster",
        "fast", "medium", "slow"
    };
    size_t i;

    if (!preset || preset[0] == '\0')
        return 1;
    for (i = 0; i < sizeof(presets) / sizeof(presets[0]); ++i) {
        if (strcmp(preset, presets[i]) == 0)
            return 1;
    }
    return 0;
}

static int valid_tune(const char *tune)
{
    static const char *const tunes[] = {
        "none", "zerolatency", "psnr", "ssim"
    };
    size_t i;

    if (!tune || tune[0] == '\0')
        return 1;
    for (i = 0; i < sizeof(tunes) / sizeof(tunes[0]); ++i) {
        if (strcmp(tune, tunes[i]) == 0)
            return 1;
    }
    return 0;
}

const char *tensix_video_version(void)
{
    return "0.2.0";
}

unsigned int tensix_video_version_int(void)
{
    return TENSIX_VIDEO_VERSION_INT;
}

const char *tensix_status_str(int status)
{
    switch (status) {
    case TENSIX_OK:       return "ok";
    case TENSIX_EAGAIN:   return "resource temporarily unavailable";
    case TENSIX_EOF:      return "end of stream";
    case TENSIX_EINVAL:   return "invalid argument";
    case TENSIX_ENOMEM:   return "out of memory";
    case TENSIX_ENOSYS:   return "codec or operation not supported";
    case TENSIX_EBACKEND: return "Tensix Neo runtime backend failure";
    case TENSIX_EIO:      return "worker IPC error";
    case TENSIX_ECODEC:   return "codec kernel error";
    default:              return "unknown error";
    }
}

const char *tensix_codec_name(TensixCodec codec)
{
    switch (codec) {
    case TENSIX_CODEC_VP9:  return "vp9";
    case TENSIX_CODEC_H264: return "h264";
    case TENSIX_CODEC_HEVC: return "hevc";
    case TENSIX_CODEC_AV1:  return "av1";
    default:                return "none";
    }
}

const char *tensix_pix_fmt_name(TensixPixelFormat pix_fmt)
{
    switch (pix_fmt) {
    case TENSIX_PIX_FMT_YUV420P: return "yuv420p";
    case TENSIX_PIX_FMT_NV12:    return "nv12";
    default:                     return "unknown";
    }
}

const char *tensix_rc_mode_name(TensixRateControlMode rc_mode)
{
    switch (rc_mode) {
    case TENSIX_RC_AUTO: return "auto";
    case TENSIX_RC_CQP:  return "cqp";
    case TENSIX_RC_CRF:  return "crf";
    case TENSIX_RC_CBR:  return "cbr";
    case TENSIX_RC_VBR:  return "vbr";
    default:             return "unknown";
    }
}

size_t tensix_video_list_codecs(TensixCodecInfo *out, size_t max_entries)
{
    static const TensixCodecInfo table[] = {
        {
            TENSIX_CODEC_VP9,
            "vp9",
            "Tensix Neo VP9 video codec",
            TENSIX_CAP_DECODE | TENSIX_CAP_ENCODE | TENSIX_CAP_NV12,
            1920,
            1088
        },
        {
            TENSIX_CODEC_H264,
            "h264",
            "Tensix Neo H.264 / AVC video codec",
            TENSIX_CAP_DECODE | TENSIX_CAP_ENCODE | TENSIX_CAP_GLOBAL_HEADER | TENSIX_CAP_NV12,
            1920,
            1088
        },
        {
            TENSIX_CODEC_HEVC,
            "hevc",
            "Tensix Neo H.265 / HEVC video codec",
            TENSIX_CAP_DECODE | TENSIX_CAP_ENCODE | TENSIX_CAP_GLOBAL_HEADER | TENSIX_CAP_NV12,
            1920,
            1088
        },
        {
            TENSIX_CODEC_AV1,
            "av1",
            "Tensix Neo AV1 video codec",
            TENSIX_CAP_DECODE | TENSIX_CAP_ENCODE | TENSIX_CAP_GLOBAL_HEADER | TENSIX_CAP_NV12,
            1920,
            1088
        }
    };
    const size_t total = sizeof(table) / sizeof(table[0]);

    if (out && max_entries > 0) {
        size_t n = total < max_entries ? total : max_entries;
        memcpy(out, table, n * sizeof(table[0]));
    }
    return total;
}

void tensix_dec_options_init(TensixDecOptions *opts)
{
    if (!opts)
        return;
    memset(opts, 0, sizeof(*opts));
    opts->struct_size    = (uint32_t)sizeof(*opts);
    opts->device_id      = 0;
    opts->output_pix_fmt = TENSIX_PIX_FMT_YUV420P;
    opts->backend        = "auto";
}

void tensix_enc_options_init(TensixEncOptions *opts)
{
    if (!opts)
        return;
    memset(opts, 0, sizeof(*opts));
    opts->struct_size     = (uint32_t)sizeof(*opts);
    opts->pix_fmt         = TENSIX_PIX_FMT_YUV420P;
    opts->rc_mode         = TENSIX_RC_AUTO;
    opts->qp              = -1;
    opts->crf             = -1;
    opts->bitrate         = 0;
    opts->maxrate         = 0;
    opts->bufsize         = 0;
    opts->qmin            = -1;
    opts->qmax            = -1;
    opts->gop_size        = 0;
    opts->keyint_min      = 0;
    opts->bframes         = 0;
    opts->fps_num         = 30;
    opts->fps_den         = 1;
    opts->sar_num         = 0;
    opts->sar_den         = 1;
    opts->color_range     = 0;
    opts->color_primaries = 2;
    opts->color_trc       = 2;
    opts->colorspace      = 2;
    opts->global_header   = 0;
    opts->device_id       = 0;
    opts->return_recon    = 0;
    opts->preset          = "medium";
    opts->tune            = "none";
    opts->profile         = NULL;
    opts->level           = NULL;
    opts->backend         = "auto";
}

int tensix_dec_open(TensixDecoder **out, TensixCodec codec,
                    const TensixDecOptions *opts)
{
    TensixDecOptions local_opts;
    TensixDecoder *dec;
    char backend_esc[128];
    char json_buf[768];
    uint8_t meta_buf[4 + sizeof(json_buf)];
    int jlen;
    int ret;

    if (!out)
        return TENSIX_EINVAL;
    *out = NULL;

    if (codec == TENSIX_CODEC_NONE || strcmp(tensix_codec_name(codec), "none") == 0)
        return TENSIX_EINVAL;

    tensix_dec_options_init(&local_opts);
    if (opts) {
        if (opts->struct_size != sizeof(TensixDecOptions))
            return TENSIX_EINVAL;
        local_opts = *opts;
    }

    if (!valid_pix_fmt(local_opts.output_pix_fmt))
        return TENSIX_EINVAL;
    if (local_opts.device_id < 0 || local_opts.max_width < 0 ||
        local_opts.max_height < 0 || local_opts.max_input_bytes < 0)
        return TENSIX_EINVAL;

    dec = (TensixDecoder *)calloc(1, sizeof(*dec));
    if (!dec)
        return TENSIX_ENOMEM;
    dec->codec          = codec;
    dec->output_pix_fmt = local_opts.output_pix_fmt;

    ret = worker_spawn(&dec->worker);
    if (ret != TENSIX_OK) {
        free(dec);
        return ret;
    }

    json_escape(backend_esc, sizeof(backend_esc),
                local_opts.backend ? local_opts.backend : "auto");
    jlen = snprintf(json_buf, sizeof(json_buf),
                    "{\"codec\":\"%s\",\"device_id\":%d,\"max_width\":%d,"
                    "\"max_height\":%d,\"max_input_bytes\":%d,"
                    "\"output_pix_fmt\":\"%s\",\"backend\":\"%s\","
                    "\"extradata_size\":%zu}",
                    tensix_codec_name(codec),
                    local_opts.device_id,
                    local_opts.max_width,
                    local_opts.max_height,
                    local_opts.max_input_bytes,
                    tensix_pix_fmt_name(local_opts.output_pix_fmt),
                    backend_esc,
                    local_opts.extradata ? local_opts.extradata_size : (size_t)0);
    if (jlen < 0 || (size_t)jlen >= sizeof(json_buf)) {
        worker_shutdown(&dec->worker);
        free(dec);
        return TENSIX_EINVAL;
    }

    put_le32(meta_buf, (uint32_t)jlen);
    memcpy(meta_buf + 4, json_buf, (size_t)jlen);

    ret = worker_rpc(&dec->worker, TXV_OP_DEC_OPEN,
                     meta_buf, (size_t)jlen + 4u,
                     local_opts.extradata,
                     local_opts.extradata ? local_opts.extradata_size : 0u,
                     NULL, NULL);
    if (ret != TENSIX_OK) {
        if (dec->worker.last_error[0])
            fprintf(stderr, "libtensixvideo: dec_open(%s) failed: %s\n",
                    tensix_codec_name(codec), dec->worker.last_error);
        worker_shutdown(&dec->worker);
        free(dec);
        return ret;
    }

    *out = dec;
    return TENSIX_OK;
}

int tensix_dec_send_packet(TensixDecoder *dec, const TensixPacket *pkt)
{
    uint8_t hdr[TXV_DEC_SEND_HDR_LEN];
    int64_t pts      = TENSIX_NOPTS_VALUE;
    int64_t dts      = TENSIX_NOPTS_VALUE;
    int64_t duration = 0;
    uint32_t flags   = TXV_PKT_FLAG_EOF;
    const uint8_t *data = NULL;
    size_t size = 0;

    if (!dec)
        return TENSIX_EINVAL;

    if (pkt && pkt->data && pkt->size > 0) {
        pts      = pkt->pts;
        dts      = pkt->dts;
        duration = pkt->duration;
        flags    = pkt->flags & ~TXV_PKT_FLAG_EOF;
        data     = pkt->data;
        size     = pkt->size;
    }

    put_le64(hdr + 0,  (uint64_t)pts);
    put_le64(hdr + 8,  (uint64_t)dts);
    put_le64(hdr + 16, (uint64_t)duration);
    put_le32(hdr + 24, flags);
    put_le32(hdr + 28, (uint32_t)size);

    return worker_rpc(&dec->worker, TXV_OP_DEC_SEND,
                      hdr, sizeof(hdr), data, size, NULL, NULL);
}

int tensix_dec_receive_frame(TensixDecoder *dec, TensixFrame *frame)
{
    uint8_t *payload = NULL;
    size_t payload_len = 0;
    int width, height, poc, identity;
    int64_t pts, dts, duration;
    uint32_t pict_type, flags;
    int color_range, color_primaries, color_trc, colorspace, sar_num, sar_den;
    size_t y_size, uv_w, uv_h, uv_size, expected;
    int ret;

    if (!dec || !frame)
        return TENSIX_EINVAL;
    memset(frame, 0, sizeof(*frame));

    ret = worker_rpc(&dec->worker, TXV_OP_DEC_RECV,
                     NULL, 0, NULL, 0, &payload, &payload_len);
    if (ret != TENSIX_OK)
        return ret;

    if (payload_len < TXV_DEC_RECV_HDR_LEN) {
        free(payload);
        set_error(&dec->worker, "short frame header from Tensix Neo worker");
        return TENSIX_EIO;
    }

    width           = (int32_t)get_le32(payload + 0);
    height          = (int32_t)get_le32(payload + 4);
    poc             = (int32_t)get_le32(payload + 8);
    identity        = (int32_t)get_le32(payload + 12);
    pts             = (int64_t)get_le64(payload + 16);
    dts             = (int64_t)get_le64(payload + 24);
    duration        = (int64_t)get_le64(payload + 32);
    pict_type       = get_le32(payload + 40);
    flags           = get_le32(payload + 44);
    color_range     = (int32_t)get_le32(payload + 48);
    color_primaries = (int32_t)get_le32(payload + 52);
    color_trc       = (int32_t)get_le32(payload + 56);
    colorspace      = (int32_t)get_le32(payload + 60);
    sar_num         = (int32_t)get_le32(payload + 64);
    sar_den         = (int32_t)get_le32(payload + 68);

    if (width <= 0 || height <= 0) {
        free(payload);
        set_error(&dec->worker, "invalid frame dimensions from Tensix Neo worker");
        return TENSIX_ECODEC;
    }

    y_size   = (size_t)width * (size_t)height;
    uv_w     = ((size_t)width + 1u) / 2u;
    uv_h     = ((size_t)height + 1u) / 2u;
    uv_size  = uv_w * uv_h;
    expected = TXV_DEC_RECV_HDR_LEN + y_size + 2u * uv_size;

    if (payload_len < expected) {
        free(payload);
        set_error(&dec->worker, "truncated I420 frame payload from Tensix Neo worker");
        return TENSIX_EIO;
    }

    frame->width           = width;
    frame->height          = height;
    frame->pix_fmt         = dec->output_pix_fmt;
    frame->pts             = pts;
    frame->dts             = dts;
    frame->duration        = duration;
    frame->poc             = poc;
    frame->identity        = identity;
    frame->pict_type       = (TensixPictureType)pict_type;
    frame->flags           = flags;
    frame->color_range     = color_range;
    frame->color_primaries = color_primaries;
    frame->color_trc       = color_trc;
    frame->colorspace      = colorspace;
    frame->sar_num         = sar_num;
    frame->sar_den         = sar_den;

    if (dec->output_pix_fmt == TENSIX_PIX_FMT_NV12) {
        uint8_t *nv12 = (uint8_t *)malloc(y_size + 2u * uv_size);
        const uint8_t *src_y = payload + TXV_DEC_RECV_HDR_LEN;
        const uint8_t *src_u = src_y + y_size;
        const uint8_t *src_v = src_u + uv_size;
        uint8_t *dst_uv;
        size_t i;

        if (!nv12) {
            free(payload);
            return TENSIX_ENOMEM;
        }
        memcpy(nv12, src_y, y_size);
        dst_uv = nv12 + y_size;
        for (i = 0; i < uv_size; ++i) {
            dst_uv[2u * i + 0u] = src_u[i];
            dst_uv[2u * i + 1u] = src_v[i];
        }
        free(payload);

        frame->data[0]     = nv12;
        frame->data[1]     = dst_uv;
        frame->data[2]     = NULL;
        frame->linesize[0] = width;
        frame->linesize[1] = (int)(uv_w * 2u);
        frame->linesize[2] = 0;
        frame->priv        = nv12;
    } else {
        frame->data[0]     = payload + TXV_DEC_RECV_HDR_LEN;
        frame->data[1]     = payload + TXV_DEC_RECV_HDR_LEN + y_size;
        frame->data[2]     = payload + TXV_DEC_RECV_HDR_LEN + y_size + uv_size;
        frame->linesize[0] = width;
        frame->linesize[1] = (int)uv_w;
        frame->linesize[2] = (int)uv_w;
        frame->priv        = payload;
    }

    return TENSIX_OK;
}

void tensix_frame_unref(TensixFrame *frame)
{
    if (!frame)
        return;
    free(frame->priv);
    memset(frame, 0, sizeof(*frame));
}

int tensix_dec_flush(TensixDecoder *dec)
{
    if (!dec)
        return TENSIX_EINVAL;
    return worker_rpc(&dec->worker, TXV_OP_DEC_FLUSH,
                      NULL, 0, NULL, 0, NULL, NULL);
}

const char *tensix_dec_last_error(const TensixDecoder *dec)
{
    return dec ? dec->worker.last_error : "";
}

void tensix_dec_close(TensixDecoder *dec)
{
    if (!dec)
        return;
    worker_shutdown(&dec->worker);
    free(dec);
}

static int validate_enc_options(TensixCodec codec, const TensixEncOptions *o)
{
    int max_qp  = (codec == TENSIX_CODEC_H264 || codec == TENSIX_CODEC_HEVC) ? 51 : 255;
    int max_crf = (codec == TENSIX_CODEC_H264 || codec == TENSIX_CODEC_HEVC) ? 51 : 63;

    if (o->struct_size != sizeof(TensixEncOptions))
        return TENSIX_EINVAL;
    if (o->width < 2 || o->height < 2 || (o->width & 1) || (o->height & 1))
        return TENSIX_EINVAL;
    if (!valid_pix_fmt(o->pix_fmt) || !valid_rc_mode(o->rc_mode))
        return TENSIX_EINVAL;
    if (o->device_id < 0)
        return TENSIX_EINVAL;
    if (o->bframes != 0)
        return TENSIX_EINVAL;
    if (o->qp != -1 && (o->qp < 0 || o->qp > max_qp))
        return TENSIX_EINVAL;
    if (o->crf != -1 && (o->crf < 0 || o->crf > max_crf))
        return TENSIX_EINVAL;
    if (o->bitrate < 0 || o->maxrate < 0 || o->bufsize < 0)
        return TENSIX_EINVAL;
    if (o->qmin != -1 && (o->qmin < 0 || o->qmin > max_qp))
        return TENSIX_EINVAL;
    if (o->qmax != -1 && (o->qmax < 0 || o->qmax > max_qp))
        return TENSIX_EINVAL;
    if (o->qmin >= 0 && o->qmax >= 0 && o->qmin > o->qmax)
        return TENSIX_EINVAL;
    if (o->gop_size < 0 || o->keyint_min < 0)
        return TENSIX_EINVAL;
    if (!valid_preset(o->preset) || !valid_tune(o->tune))
        return TENSIX_EINVAL;

    return TENSIX_OK;
}

int tensix_enc_open(TensixEncoder **out, TensixCodec codec,
                    const TensixEncOptions *opts)
{
    TensixEncOptions local_opts;
    TensixEncoder *enc;
    char backend_esc[128];
    char preset_esc[64];
    char tune_esc[64];
    char profile_esc[64];
    char level_esc[32];
    char json_buf[1536];
    uint8_t meta_buf[4 + sizeof(json_buf)];
    uint8_t *ed_buf = NULL;
    size_t ed_len = 0;
    int jlen;
    int ret;

    if (!out || !opts)
        return TENSIX_EINVAL;
    *out = NULL;

    if (codec == TENSIX_CODEC_NONE || strcmp(tensix_codec_name(codec), "none") == 0)
        return TENSIX_EINVAL;

    ret = validate_enc_options(codec, opts);
    if (ret != TENSIX_OK)
        return ret;

    local_opts = *opts;
    if (local_opts.fps_num <= 0)
        local_opts.fps_num = 30;
    if (local_opts.fps_den <= 0)
        local_opts.fps_den = 1;
    if (local_opts.sar_den <= 0)
        local_opts.sar_den = 1;

    enc = (TensixEncoder *)calloc(1, sizeof(*enc));
    if (!enc)
        return TENSIX_ENOMEM;
    enc->codec   = codec;
    enc->pix_fmt = local_opts.pix_fmt;
    enc->width   = local_opts.width;
    enc->height  = local_opts.height;

    ret = worker_spawn(&enc->worker);
    if (ret != TENSIX_OK) {
        free(enc);
        return ret;
    }

    json_escape(backend_esc, sizeof(backend_esc),
                local_opts.backend ? local_opts.backend : "auto");
    json_escape(preset_esc, sizeof(preset_esc),
                (local_opts.preset && local_opts.preset[0]) ? local_opts.preset : "medium");
    json_escape(tune_esc, sizeof(tune_esc),
                (local_opts.tune && local_opts.tune[0]) ? local_opts.tune : "none");
    json_escape(profile_esc, sizeof(profile_esc),
                local_opts.profile ? local_opts.profile : "");
    json_escape(level_esc, sizeof(level_esc),
                local_opts.level ? local_opts.level : "");

    jlen = snprintf(json_buf, sizeof(json_buf),
                    "{\"codec\":\"%s\",\"width\":%d,\"height\":%d,"
                    "\"pix_fmt\":\"%s\",\"rc_mode\":\"%s\","
                    "\"qp\":%d,\"crf\":%d,\"bitrate\":%lld,"
                    "\"maxrate\":%lld,\"bufsize\":%lld,"
                    "\"qmin\":%d,\"qmax\":%d,"
                    "\"gop_size\":%d,\"keyint_min\":%d,\"bframes\":%d,"
                    "\"fps_num\":%d,\"fps_den\":%d,"
                    "\"sar_num\":%d,\"sar_den\":%d,"
                    "\"color_range\":%d,\"color_primaries\":%d,"
                    "\"color_trc\":%d,\"colorspace\":%d,"
                    "\"global_header\":%d,\"device_id\":%d,"
                    "\"return_recon\":%d,"
                    "\"preset\":\"%s\",\"tune\":\"%s\","
                    "\"profile\":\"%s\",\"level\":\"%s\","
                    "\"backend\":\"%s\"}",
                    tensix_codec_name(codec),
                    local_opts.width,
                    local_opts.height,
                    tensix_pix_fmt_name(local_opts.pix_fmt),
                    tensix_rc_mode_name(local_opts.rc_mode),
                    local_opts.qp,
                    local_opts.crf,
                    (long long)local_opts.bitrate,
                    (long long)local_opts.maxrate,
                    (long long)local_opts.bufsize,
                    local_opts.qmin,
                    local_opts.qmax,
                    local_opts.gop_size,
                    local_opts.keyint_min,
                    local_opts.bframes,
                    local_opts.fps_num,
                    local_opts.fps_den,
                    local_opts.sar_num,
                    local_opts.sar_den,
                    local_opts.color_range,
                    local_opts.color_primaries,
                    local_opts.color_trc,
                    local_opts.colorspace,
                    local_opts.global_header ? 1 : 0,
                    local_opts.device_id,
                    local_opts.return_recon ? 1 : 0,
                    preset_esc,
                    tune_esc,
                    profile_esc,
                    level_esc,
                    backend_esc);
    if (jlen < 0 || (size_t)jlen >= sizeof(json_buf)) {
        worker_shutdown(&enc->worker);
        free(enc);
        return TENSIX_EINVAL;
    }

    put_le32(meta_buf, (uint32_t)jlen);
    memcpy(meta_buf + 4, json_buf, (size_t)jlen);

    ret = worker_rpc(&enc->worker, TXV_OP_ENC_OPEN,
                     meta_buf, (size_t)jlen + 4u, NULL, 0, &ed_buf, &ed_len);
    if (ret != TENSIX_OK) {
        free(ed_buf);
        if (enc->worker.last_error[0])
            fprintf(stderr, "libtensixvideo: enc_open(%s) failed: %s\n",
                    tensix_codec_name(codec), enc->worker.last_error);
        worker_shutdown(&enc->worker);
        free(enc);
        return ret;
    }

    if (ed_buf && ed_len > 0) {
        enc->extradata      = ed_buf;
        enc->extradata_size = ed_len;
    } else {
        free(ed_buf);
    }

    *out = enc;
    return TENSIX_OK;
}

int tensix_enc_get_extradata(const TensixEncoder *enc,
                             const uint8_t **out_data, size_t *out_size)
{
    if (!enc || !out_data || !out_size)
        return TENSIX_EINVAL;
    *out_data = enc->extradata;
    *out_size = enc->extradata_size;
    return TENSIX_OK;
}

int tensix_enc_send_frame(TensixEncoder *enc, const TensixFrame *frame)
{
    uint8_t hdr[TXV_ENC_SEND_HDR_LEN];
    uint8_t *packed = NULL;
    size_t packed_len = 0;
    int64_t pts      = TENSIX_NOPTS_VALUE;
    int64_t dts      = TENSIX_NOPTS_VALUE;
    int64_t duration = 0;
    int w = 0, h = 0;
    uint32_t pict_type = TENSIX_PICT_TYPE_NONE;
    uint32_t flags = TXV_PKT_FLAG_EOF;
    int color_range = 0, color_primaries = 2, color_trc = 2, colorspace = 2;
    int sar_num = 0, sar_den = 1;
    int ret;

    if (!enc)
        return TENSIX_EINVAL;

    if (frame) {
        TensixPixelFormat fmt = frame->pix_fmt;
        size_t uv_w, uv_h, y_size, uv_size, off = 0;
        int row;

        if (!valid_pix_fmt(fmt))
            return TENSIX_EINVAL;
        if (frame->width != enc->width || frame->height != enc->height)
            return TENSIX_EINVAL;
        if (!frame->data[0] || !frame->data[1])
            return TENSIX_EINVAL;
        if (fmt == TENSIX_PIX_FMT_YUV420P && !frame->data[2])
            return TENSIX_EINVAL;

        w               = frame->width;
        h               = frame->height;
        pts             = frame->pts;
        dts             = frame->dts;
        duration        = frame->duration;
        pict_type       = (uint32_t)frame->pict_type;
        flags           = frame->flags & ~TXV_PKT_FLAG_EOF;
        color_range     = frame->color_range;
        color_primaries = frame->color_primaries;
        color_trc       = frame->color_trc;
        colorspace      = frame->colorspace;
        sar_num         = frame->sar_num;
        sar_den         = frame->sar_den;

        uv_w       = (size_t)w / 2u;
        uv_h       = (size_t)h / 2u;
        y_size     = (size_t)w * (size_t)h;
        uv_size    = uv_w * uv_h;
        packed_len = y_size + 2u * uv_size;

        packed = (uint8_t *)malloc(packed_len);
        if (!packed)
            return TENSIX_ENOMEM;

        for (row = 0; row < h; ++row) {
            memcpy(packed + off,
                   frame->data[0] + (size_t)row * (size_t)frame->linesize[0],
                   (size_t)w);
            off += (size_t)w;
        }

        if (fmt == TENSIX_PIX_FMT_NV12) {
            uint8_t *dst_u = packed + y_size;
            uint8_t *dst_v = dst_u + uv_size;
            size_t x;
            for (row = 0; row < (int)uv_h; ++row) {
                const uint8_t *src_uv = frame->data[1] + (size_t)row * (size_t)frame->linesize[1];
                uint8_t *ru = dst_u + (size_t)row * uv_w;
                uint8_t *rv = dst_v + (size_t)row * uv_w;
                for (x = 0; x < uv_w; ++x) {
                    ru[x] = src_uv[2u * x + 0u];
                    rv[x] = src_uv[2u * x + 1u];
                }
            }
        } else {
            for (row = 0; row < (int)uv_h; ++row) {
                memcpy(packed + off,
                       frame->data[1] + (size_t)row * (size_t)frame->linesize[1],
                       uv_w);
                off += uv_w;
            }
            for (row = 0; row < (int)uv_h; ++row) {
                memcpy(packed + off,
                       frame->data[2] + (size_t)row * (size_t)frame->linesize[2],
                       uv_w);
                off += uv_w;
            }
        }
    }

    put_le64(hdr + 0,  (uint64_t)pts);
    put_le64(hdr + 8,  (uint64_t)dts);
    put_le64(hdr + 16, (uint64_t)duration);
    put_le32(hdr + 24, (uint32_t)w);
    put_le32(hdr + 28, (uint32_t)h);
    put_le32(hdr + 32, pict_type);
    put_le32(hdr + 36, flags);
    put_le32(hdr + 40, (uint32_t)color_range);
    put_le32(hdr + 44, (uint32_t)color_primaries);
    put_le32(hdr + 48, (uint32_t)color_trc);
    put_le32(hdr + 52, (uint32_t)colorspace);
    put_le32(hdr + 56, (uint32_t)sar_num);
    put_le32(hdr + 60, (uint32_t)sar_den);
    put_le32(hdr + 64, (uint32_t)packed_len);
    put_le32(hdr + 68, 0u);

    ret = worker_rpc(&enc->worker, TXV_OP_ENC_SEND,
                     hdr, sizeof(hdr), packed, packed_len, NULL, NULL);
    free(packed);
    return ret;
}

int tensix_enc_receive_packet(TensixEncoder *enc, TensixEncodedPacket *pkt)
{
    uint8_t *payload = NULL;
    size_t payload_len = 0;
    int ret;

    if (!enc || !pkt)
        return TENSIX_EINVAL;
    memset(pkt, 0, sizeof(*pkt));

    ret = worker_rpc(&enc->worker, TXV_OP_ENC_RECV,
                     NULL, 0, NULL, 0, &payload, &payload_len);
    if (ret != TENSIX_OK)
        return ret;

    if (payload_len < TXV_ENC_RECV_HDR_LEN) {
        free(payload);
        set_error(&enc->worker, "short encoded packet header from Tensix Neo worker");
        return TENSIX_EIO;
    }

    pkt->pts       = (int64_t)get_le64(payload + 0);
    pkt->dts       = (int64_t)get_le64(payload + 8);
    pkt->duration  = (int64_t)get_le64(payload + 16);
    pkt->flags     = get_le32(payload + 24);
    pkt->pict_type = (TensixPictureType)get_le32(payload + 28);
    pkt->qp        = (int32_t)get_le32(payload + 32);
    pkt->level_idc = (int32_t)get_le32(payload + 36);
    pkt->data      = payload + TXV_ENC_RECV_HDR_LEN;
    pkt->size      = payload_len - TXV_ENC_RECV_HDR_LEN;
    pkt->priv      = payload;
    return TENSIX_OK;
}

void tensix_packet_unref(TensixEncodedPacket *pkt)
{
    if (!pkt)
        return;
    free(pkt->priv);
    memset(pkt, 0, sizeof(*pkt));
}

int tensix_enc_flush(TensixEncoder *enc)
{
    if (!enc)
        return TENSIX_EINVAL;
    return worker_rpc(&enc->worker, TXV_OP_ENC_FLUSH,
                      NULL, 0, NULL, 0, NULL, NULL);
}

const char *tensix_enc_last_error(const TensixEncoder *enc)
{
    return enc ? enc->worker.last_error : "";
}

void tensix_enc_close(TensixEncoder *enc)
{
    if (!enc)
        return;
    worker_shutdown(&enc->worker);
    free(enc->extradata);
    enc->extradata = NULL;
    enc->extradata_size = 0;
    free(enc);
}
