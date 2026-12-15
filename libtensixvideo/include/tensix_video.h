/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
 *
 * Public C11 API for libtensixvideo: Tensix Neo NPU video decode/encode bridge
 * for FFmpeg libavcodec and standalone C/C++ applications.
 */

#ifndef TENSIX_VIDEO_H
#define TENSIX_VIDEO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TENSIX_VIDEO_VERSION_MAJOR 0
#define TENSIX_VIDEO_VERSION_MINOR 2
#define TENSIX_VIDEO_VERSION_PATCH 0

#define TENSIX_VIDEO_VERSION_INT \
    ((TENSIX_VIDEO_VERSION_MAJOR << 16) | \
     (TENSIX_VIDEO_VERSION_MINOR << 8)  | \
     (TENSIX_VIDEO_VERSION_PATCH))

#define TENSIX_NOPTS_VALUE INT64_MIN

/* Encoded / coded packet flags */
#define TENSIX_PKT_FLAG_KEY     (1u << 0)
#define TENSIX_PKT_FLAG_CORRUPT (1u << 1)

/* Frame flags */
#define TENSIX_FRAME_FLAG_KEY       (1u << 0)
#define TENSIX_FRAME_FLAG_FORCE_KEY (1u << 1)

/* Codec capability flags */
#define TENSIX_CAP_DECODE        (1u << 0)
#define TENSIX_CAP_ENCODE        (1u << 1)
#define TENSIX_CAP_GLOBAL_HEADER (1u << 2)
#define TENSIX_CAP_NV12          (1u << 3)

typedef enum TensixCodec {
    TENSIX_CODEC_NONE = 0,
    TENSIX_CODEC_VP9  = 1,
    TENSIX_CODEC_H264 = 2,
    TENSIX_CODEC_HEVC = 3,
    TENSIX_CODEC_AV1  = 4,
} TensixCodec;

typedef enum TensixPixelFormat {
    TENSIX_PIX_FMT_YUV420P = 0, /* Planar 8-bit 4:2:0 (I420: Y, U, V) */
    TENSIX_PIX_FMT_NV12    = 1, /* Semi-planar 8-bit 4:2:0 (Y, interleaved UV) */
} TensixPixelFormat;

typedef enum TensixRateControlMode {
    TENSIX_RC_AUTO = 0, /* Infer from bitrate / qp / crf */
    TENSIX_RC_CQP  = 1, /* Constant quantizer parameter */
    TENSIX_RC_CRF  = 2, /* Constant rate factor */
    TENSIX_RC_CBR  = 3, /* Constant bitrate */
    TENSIX_RC_VBR  = 4, /* Variable bitrate */
} TensixRateControlMode;

typedef enum TensixPictureType {
    TENSIX_PICT_TYPE_NONE = 0,
    TENSIX_PICT_TYPE_I    = 1,
    TENSIX_PICT_TYPE_P    = 2,
    TENSIX_PICT_TYPE_B    = 3,
} TensixPictureType;

typedef enum TensixStatus {
    TENSIX_OK       =  0,
    TENSIX_EAGAIN   = -1, /* Need more input or no output ready yet */
    TENSIX_EOF      = -2, /* End of stream reached */
    TENSIX_EINVAL   = -3, /* Invalid argument or unsupported dimensions/options */
    TENSIX_ENOMEM   = -4, /* Host memory allocation failure */
    TENSIX_ENOSYS   = -5, /* Codec backend not installed or unsupported */
    TENSIX_EBACKEND = -6, /* Tensix Neo runtime / worker initialization failure */
    TENSIX_EIO      = -7, /* IPC framing or transport error */
    TENSIX_ECODEC   = -8, /* Bitstream or device kernel error */
} TensixStatus;

typedef struct TensixDecoder TensixDecoder;
typedef struct TensixEncoder TensixEncoder;

typedef struct TensixCodecInfo {
    TensixCodec codec;
    const char *name;
    const char *long_name;
    uint32_t capabilities;
    int max_width;
    int max_height;
} TensixCodecInfo;

typedef struct TensixDecOptions {
    uint32_t struct_size;             /* sizeof(TensixDecOptions); set by init() */
    int device_id;                    /* Tensix Neo device index (default: 0) */
    int max_width;                    /* Optional coded width hint (0 = default) */
    int max_height;                   /* Optional coded height hint (0 = default) */
    int max_input_bytes;              /* Optional max coded unit bytes (0 = default) */
    TensixPixelFormat output_pix_fmt; /* Output pixel format (YUV420P or NV12) */
    const char *backend;              /* NULL or "auto", "ttnn", "ttsim", or plugin spec */
    const uint8_t *extradata;         /* Optional codec extradata (Annex B / OBU / config) */
    size_t extradata_size;            /* Size of extradata in bytes */
} TensixDecOptions;

typedef struct TensixEncOptions {
    uint32_t struct_size;             /* sizeof(TensixEncOptions); set by init() */
    int width;                        /* Frame width in pixels (even, >= 2) */
    int height;                       /* Frame height in pixels (even, >= 2) */
    TensixPixelFormat pix_fmt;        /* Input pixel format (YUV420P or NV12) */
    TensixRateControlMode rc_mode;    /* Rate control mode (default: TENSIX_RC_AUTO) */
    int qp;                           /* Constant quantizer (-1 = codec default) */
    int crf;                          /* Constant rate factor (-1 = unset; 0..51 or 0..63) */
    int64_t bitrate;                  /* Target bitrate in bits/sec (0 = unset) */
    int64_t maxrate;                  /* Max bitrate in bits/sec (0 = unset) */
    int64_t bufsize;                  /* VBV/HRD buffer size in bits (0 = unset) */
    int qmin;                         /* Minimum quantizer (-1 = unset) */
    int qmax;                         /* Maximum quantizer (-1 = unset) */
    int gop_size;                     /* Keyframe interval in frames (0 = codec default) */
    int keyint_min;                   /* Minimum keyframe interval (0 = default) */
    int bframes;                      /* Max consecutive B-frames (must be 0) */
    int fps_num;                      /* Frame rate numerator (default: 30) */
    int fps_den;                      /* Frame rate denominator (default: 1) */
    int sar_num;                      /* Sample aspect ratio numerator (0 = unspecified) */
    int sar_den;                      /* Sample aspect ratio denominator (1 = unspecified) */
    int color_range;                  /* ISO/IEC 23091-4 / AVColorRange (0 = unspecified) */
    int color_primaries;              /* ISO/IEC 23091-4 / AVColorPrimaries (2 = unspec) */
    int color_trc;                    /* ISO/IEC 23091-4 / AVColorTransferCharacteristic */
    int colorspace;                   /* ISO/IEC 23091-4 / AVColorSpace */
    int global_header;                /* Non-zero to populate codec global headers */
    int device_id;                    /* Tensix Neo device index (default: 0) */
    int return_recon;                 /* Non-zero to capture device reconstruction */
    const char *preset;               /* NULL or ultrafast..slow */
    const char *tune;                 /* NULL or none/zerolatency/psnr/ssim */
    const char *profile;              /* NULL or codec profile name */
    const char *level;                /* NULL or codec level string (e.g. "3.1", "4.0") */
    const char *backend;              /* NULL or "auto", "ttnn", "ttsim", or plugin spec */
} TensixEncOptions;

typedef struct TensixPacket {
    const uint8_t *data;      /* Coded bitstream bytes (NULL on EOF drain) */
    size_t size;              /* Coded bitstream size in bytes */
    int64_t pts;              /* Presentation timestamp or TENSIX_NOPTS_VALUE */
    int64_t dts;              /* Decode timestamp or TENSIX_NOPTS_VALUE */
    int64_t duration;         /* Packet duration in stream time_base (0 = unknown) */
    uint32_t flags;           /* Bitmask of TENSIX_PKT_FLAG_* */
} TensixPacket;

typedef struct TensixFrame {
    int width;                      /* Visible luma width in pixels */
    int height;                     /* Visible luma height in pixels */
    TensixPixelFormat pix_fmt;      /* YUV420P (3 planes) or NV12 (2 planes) */
    int64_t pts;                    /* Presentation timestamp or TENSIX_NOPTS_VALUE */
    int64_t dts;                    /* Decode timestamp or TENSIX_NOPTS_VALUE */
    int64_t duration;               /* Frame duration in stream time_base (0 = unknown) */
    int poc;                        /* Picture order count (codec-specific) */
    int identity;                   /* 1-based coded picture identifier */
    TensixPictureType pict_type;    /* Picture coding type (I/P/B or NONE) */
    uint32_t flags;                 /* Bitmask of TENSIX_FRAME_FLAG_* */
    int color_range;                /* Color range metadata */
    int color_primaries;            /* Color primaries metadata */
    int color_trc;                  /* Transfer characteristics metadata */
    int colorspace;                 /* Matrix coefficients metadata */
    int sar_num;                    /* Sample aspect ratio numerator */
    int sar_den;                    /* Sample aspect ratio denominator */
    uint8_t *data[3];               /* Plane pointers: Y,U,V (YUV420P) or Y,UV,NULL (NV12) */
    int linesize[3];                /* Stride in bytes per plane */
    void *priv;                     /* Internal allocation handle (do not modify) */
} TensixFrame;

typedef struct TensixEncodedPacket {
    uint8_t *data;                  /* Encoded bitstream bytes */
    size_t size;                    /* Byte length of encoded bitstream */
    int64_t pts;                    /* Presentation timestamp */
    int64_t dts;                    /* Decode timestamp */
    int64_t duration;               /* Packet duration */
    uint32_t flags;                 /* Bitmask of TENSIX_PKT_FLAG_* */
    TensixPictureType pict_type;    /* Coded picture type (I/P/B) */
    int qp;                         /* Frame quantizer used (-1 if unavailable) */
    int level_idc;                  /* Coded level_idc (0 if not applicable) */
    void *priv;                     /* Internal allocation handle (do not modify) */
} TensixEncodedPacket;

/* Library metadata, capability query, and diagnostics */
const char *tensix_video_version(void);
unsigned int tensix_video_version_int(void);
const char *tensix_status_str(int status);
const char *tensix_codec_name(TensixCodec codec);
const char *tensix_pix_fmt_name(TensixPixelFormat pix_fmt);
const char *tensix_rc_mode_name(TensixRateControlMode rc_mode);
size_t tensix_video_list_codecs(TensixCodecInfo *out, size_t max_entries);

/* Option initializers */
void tensix_dec_options_init(TensixDecOptions *opts);
void tensix_enc_options_init(TensixEncOptions *opts);

/* Decoder lifecycle */
int tensix_dec_open(TensixDecoder **out, TensixCodec codec,
                    const TensixDecOptions *opts);
int tensix_dec_send_packet(TensixDecoder *dec, const TensixPacket *pkt);
int tensix_dec_receive_frame(TensixDecoder *dec, TensixFrame *frame);
void tensix_frame_unref(TensixFrame *frame);
int tensix_dec_flush(TensixDecoder *dec);
const char *tensix_dec_last_error(const TensixDecoder *dec);
void tensix_dec_close(TensixDecoder *dec);

/* Encoder lifecycle */
int tensix_enc_open(TensixEncoder **out, TensixCodec codec,
                    const TensixEncOptions *opts);
int tensix_enc_get_extradata(const TensixEncoder *enc,
                             const uint8_t **out_data, size_t *out_size);
int tensix_enc_send_frame(TensixEncoder *enc, const TensixFrame *frame);
int tensix_enc_receive_packet(TensixEncoder *enc, TensixEncodedPacket *pkt);
void tensix_packet_unref(TensixEncodedPacket *pkt);
int tensix_enc_flush(TensixEncoder *enc);
const char *tensix_enc_last_error(const TensixEncoder *enc);
void tensix_enc_close(TensixEncoder *enc);

#ifdef __cplusplus
}
#endif

#endif /* TENSIX_VIDEO_H */
