/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
 *
 * Comprehensive C11 unit test suite for libtensixvideo ABI v0.2.0:
 * metadata, capability queries, option validation, global headers, NV12/I420
 * plane repack, forced keyframes, flush, and mock IPC round-trips.
 */

#define _POSIX_C_SOURCE 200809L

#include "tensix_video.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_metadata_and_codecs(void)
{
    TensixCodecInfo infos[8];
    size_t total = tensix_video_list_codecs(NULL, 0);
    size_t got;
    size_t i;

    assert(strcmp(tensix_video_version(), "0.2.0") == 0);
    assert(tensix_video_version_int() == TENSIX_VIDEO_VERSION_INT);
    assert(strcmp(tensix_codec_name(TENSIX_CODEC_VP9), "vp9") == 0);
    assert(strcmp(tensix_codec_name(TENSIX_CODEC_H264), "h264") == 0);
    assert(strcmp(tensix_codec_name(TENSIX_CODEC_HEVC), "hevc") == 0);
    assert(strcmp(tensix_codec_name(TENSIX_CODEC_AV1), "av1") == 0);
    assert(strcmp(tensix_pix_fmt_name(TENSIX_PIX_FMT_YUV420P), "yuv420p") == 0);
    assert(strcmp(tensix_pix_fmt_name(TENSIX_PIX_FMT_NV12), "nv12") == 0);
    assert(strcmp(tensix_rc_mode_name(TENSIX_RC_CRF), "crf") == 0);

    assert(total == 4u);
    got = tensix_video_list_codecs(infos, 8);
    assert(got == 4u);
    for (i = 0; i < got; ++i) {
        assert(infos[i].codec != TENSIX_CODEC_NONE);
        assert((infos[i].capabilities & TENSIX_CAP_DECODE) != 0);
        assert((infos[i].capabilities & TENSIX_CAP_ENCODE) != 0);
        assert((infos[i].capabilities & TENSIX_CAP_NV12) != 0);
        assert(infos[i].max_width >= 1920 && infos[i].max_height >= 1088);
    }
}

static void test_option_validation(void)
{
    TensixDecOptions dopts;
    TensixEncOptions eopts;
    TensixDecoder *dec = NULL;
    TensixEncoder *enc = NULL;

    tensix_dec_options_init(&dopts);
    assert(dopts.struct_size == sizeof(TensixDecOptions));
    assert(dopts.output_pix_fmt == TENSIX_PIX_FMT_YUV420P);
    assert(strcmp(dopts.backend, "auto") == 0);

    tensix_enc_options_init(&eopts);
    assert(eopts.struct_size == sizeof(TensixEncOptions));
    assert(eopts.pix_fmt == TENSIX_PIX_FMT_YUV420P);
    assert(eopts.rc_mode == TENSIX_RC_AUTO);
    assert(eopts.qp == -1 && eopts.crf == -1);
    assert(eopts.bframes == 0);
    assert(eopts.fps_num == 30 && eopts.fps_den == 1);

    /* Bad struct_size rejected cleanly */
    dopts.struct_size = 4;
    assert(tensix_dec_open(&dec, TENSIX_CODEC_H264, &dopts) == TENSIX_EINVAL);
    tensix_dec_options_init(&dopts);
    assert(tensix_dec_open(&dec, TENSIX_CODEC_NONE, &dopts) == TENSIX_EINVAL);

    /* Encoder validation matrix */
    eopts.width = 64;
    eopts.height = 64;
    eopts.struct_size = 8;
    assert(tensix_enc_open(&enc, TENSIX_CODEC_H264, &eopts) == TENSIX_EINVAL);

    tensix_enc_options_init(&eopts);
    eopts.width = 351;
    eopts.height = 288;
    assert(tensix_enc_open(&enc, TENSIX_CODEC_H264, &eopts) == TENSIX_EINVAL);

    tensix_enc_options_init(&eopts);
    eopts.width = 64;
    eopts.height = 64;
    eopts.bframes = 2;
    assert(tensix_enc_open(&enc, TENSIX_CODEC_H264, &eopts) == TENSIX_EINVAL);

    tensix_enc_options_init(&eopts);
    eopts.width = 64;
    eopts.height = 64;
    eopts.crf = 52;
    assert(tensix_enc_open(&enc, TENSIX_CODEC_H264, &eopts) == TENSIX_EINVAL);
    eopts.crf = 64;
    assert(tensix_enc_open(&enc, TENSIX_CODEC_VP9, &eopts) == TENSIX_EINVAL);

    tensix_enc_options_init(&eopts);
    eopts.width = 64;
    eopts.height = 64;
    eopts.qp = 52;
    assert(tensix_enc_open(&enc, TENSIX_CODEC_HEVC, &eopts) == TENSIX_EINVAL);

    tensix_enc_options_init(&eopts);
    eopts.width = 64;
    eopts.height = 64;
    eopts.qmin = 35;
    eopts.qmax = 20;
    assert(tensix_enc_open(&enc, TENSIX_CODEC_H264, &eopts) == TENSIX_EINVAL);

    tensix_enc_options_init(&eopts);
    eopts.width = 64;
    eopts.height = 64;
    eopts.preset = "nonexistent";
    assert(tensix_enc_open(&enc, TENSIX_CODEC_H264, &eopts) == TENSIX_EINVAL);

    tensix_enc_options_init(&eopts);
    eopts.width = 64;
    eopts.height = 64;
    eopts.tune = "nonexistent";
    assert(tensix_enc_open(&enc, TENSIX_CODEC_H264, &eopts) == TENSIX_EINVAL);

    tensix_enc_options_init(&eopts);
    eopts.width = 64;
    eopts.height = 64;
    eopts.bitrate = -100;
    assert(tensix_enc_open(&enc, TENSIX_CODEC_H264, &eopts) == TENSIX_EINVAL);
}

static void test_global_headers(void)
{
    TensixEncOptions opts;
    TensixEncoder *enc = NULL;
    const uint8_t *ed = NULL;
    size_t ed_size = 0;
    int ret;

    /* H.264 Annex B SPS (0x67) + PPS (0x68) */
    tensix_enc_options_init(&opts);
    opts.width = 352;
    opts.height = 288;
    opts.crf = 23;
    opts.rc_mode = TENSIX_RC_CRF;
    opts.preset = "fast";
    opts.tune = "zerolatency";
    opts.profile = "main";
    opts.level = "3.0";
    opts.global_header = 1;
    opts.backend = "mock_plugin:MockEncoder";
    ret = tensix_enc_open(&enc, TENSIX_CODEC_H264, &opts);
    assert(ret == TENSIX_OK);
    assert(tensix_enc_get_extradata(enc, &ed, &ed_size) == TENSIX_OK);
    assert(ed != NULL && ed_size >= 16);
    assert(ed[0] == 0 && ed[1] == 0 && ed[2] == 0 && ed[3] == 1 && ed[4] == 0x67);
    tensix_enc_close(enc);

    /* HEVC Annex B VPS (0x40) + SPS (0x42) + PPS (0x44) */
    tensix_enc_options_init(&opts);
    opts.width = 352;
    opts.height = 288;
    opts.qp = 26;
    opts.global_header = 1;
    opts.backend = "mock_plugin:MockEncoder";
    ret = tensix_enc_open(&enc, TENSIX_CODEC_HEVC, &opts);
    assert(ret == TENSIX_OK);
    assert(tensix_enc_get_extradata(enc, &ed, &ed_size) == TENSIX_OK);
    assert(ed != NULL && ed_size >= 24);
    assert(ed[0] == 0 && ed[1] == 0 && ed[2] == 0 && ed[3] == 1 && ed[4] == 0x40);
    tensix_enc_close(enc);

    /* AV1 Sequence Header OBU (0x0a) */
    tensix_enc_options_init(&opts);
    opts.width = 352;
    opts.height = 288;
    opts.crf = 32;
    opts.global_header = 1;
    opts.backend = "mock_plugin:MockEncoder";
    ret = tensix_enc_open(&enc, TENSIX_CODEC_AV1, &opts);
    assert(ret == TENSIX_OK);
    assert(tensix_enc_get_extradata(enc, &ed, &ed_size) == TENSIX_OK);
    assert(ed != NULL && ed_size >= 10);
    assert(ed[0] == 0x0a);
    tensix_enc_close(enc);

    /* VP9: empty extradata */
    tensix_enc_options_init(&opts);
    opts.width = 352;
    opts.height = 288;
    opts.crf = 32;
    opts.global_header = 1;
    opts.backend = "mock_plugin:MockEncoder";
    ret = tensix_enc_open(&enc, TENSIX_CODEC_VP9, &opts);
    assert(ret == TENSIX_OK);
    assert(tensix_enc_get_extradata(enc, &ed, &ed_size) == TENSIX_OK);
    assert(ed == NULL && ed_size == 0);
    tensix_enc_close(enc);
}

static void test_nv12_force_key_and_flush_roundtrip(void)
{
    const int w = 64, h = 48;
    const size_t y_sz = (size_t)w * (size_t)h;
    const size_t uv_sz = ((size_t)w / 2u) * ((size_t)h / 2u);
    uint8_t *nv12_in = (uint8_t *)malloc(y_sz + 2u * uv_sz);
    TensixEncOptions eopts;
    TensixDecOptions dopts;
    TensixEncoder *enc = NULL;
    TensixDecoder *dec = NULL;
    TensixFrame in_fr;
    TensixEncodedPacket epkt;
    TensixPacket dpkt;
    TensixFrame out_fr;
    size_t i;
    int f;

    assert(nv12_in != NULL);
    for (i = 0; i < y_sz; ++i)
        nv12_in[i] = (uint8_t)((i * 7u + 13u) & 0xffu);
    for (i = 0; i < uv_sz; ++i) {
        nv12_in[y_sz + 2u * i + 0u] = (uint8_t)((i * 3u + 17u) & 0xffu);
        nv12_in[y_sz + 2u * i + 1u] = (uint8_t)((i * 5u + 91u) & 0xffu);
    }

    tensix_enc_options_init(&eopts);
    eopts.width = w;
    eopts.height = h;
    eopts.pix_fmt = TENSIX_PIX_FMT_NV12;
    eopts.gop_size = 10;
    eopts.crf = 24;
    eopts.global_header = 1;
    eopts.backend = "mock_plugin:MockEncoder";
    assert(tensix_enc_open(&enc, TENSIX_CODEC_H264, &eopts) == TENSIX_OK);

    tensix_dec_options_init(&dopts);
    dopts.output_pix_fmt = TENSIX_PIX_FMT_NV12;
    dopts.backend = "mock_plugin:MockDecoder";
    assert(tensix_dec_open(&dec, TENSIX_CODEC_H264, &dopts) == TENSIX_OK);

    for (f = 0; f < 3; ++f) {
        memset(&in_fr, 0, sizeof(in_fr));
        in_fr.width = w;
        in_fr.height = h;
        in_fr.pix_fmt = TENSIX_PIX_FMT_NV12;
        in_fr.pts = (int64_t)(f * 1000);
        in_fr.dts = (int64_t)(f * 1000);
        in_fr.duration = 1000;
        in_fr.flags = (f == 2) ? TENSIX_FRAME_FLAG_FORCE_KEY : 0u;
        in_fr.pict_type = (f == 2) ? TENSIX_PICT_TYPE_I : TENSIX_PICT_TYPE_NONE;
        in_fr.data[0] = nv12_in;
        in_fr.data[1] = nv12_in + y_sz;
        in_fr.linesize[0] = w;
        in_fr.linesize[1] = w;

        assert(tensix_enc_send_frame(enc, &in_fr) == TENSIX_OK);
        assert(tensix_enc_receive_packet(enc, &epkt) == TENSIX_OK);
        assert(epkt.pts == (int64_t)(f * 1000));
        assert(epkt.dts == (int64_t)(f * 1000));
        assert(epkt.duration == 1000);
        assert(epkt.qp == 24);
        if (f == 0 || f == 2) {
            assert((epkt.flags & TENSIX_PKT_FLAG_KEY) != 0);
            assert(epkt.pict_type == TENSIX_PICT_TYPE_I);
        } else {
            assert((epkt.flags & TENSIX_PKT_FLAG_KEY) == 0);
            assert(epkt.pict_type == TENSIX_PICT_TYPE_P);
        }

        dpkt.data = epkt.data;
        dpkt.size = epkt.size;
        dpkt.pts = epkt.pts;
        dpkt.dts = epkt.dts;
        dpkt.duration = epkt.duration;
        dpkt.flags = epkt.flags;

        assert(tensix_dec_send_packet(dec, &dpkt) == TENSIX_OK);
        assert(tensix_dec_receive_frame(dec, &out_fr) == TENSIX_OK);
        assert(out_fr.width == w && out_fr.height == h);
        assert(out_fr.pix_fmt == TENSIX_PIX_FMT_NV12);
        assert(out_fr.pts == epkt.pts && out_fr.dts == epkt.dts && out_fr.duration == 1000);
        assert(out_fr.linesize[0] == w && out_fr.linesize[1] == w && out_fr.data[2] == NULL);
        assert(memcmp(out_fr.data[0], nv12_in, y_sz) == 0);
        assert(memcmp(out_fr.data[1], nv12_in + y_sz, 2u * uv_sz) == 0);

        tensix_frame_unref(&out_fr);
        tensix_packet_unref(&epkt);
    }

    /* Flush both encoder and decoder, then verify fresh keyframe after flush */
    assert(tensix_enc_flush(enc) == TENSIX_OK);
    assert(tensix_dec_flush(dec) == TENSIX_OK);

    in_fr.pts = 9000;
    in_fr.dts = 9000;
    in_fr.flags = 0;
    in_fr.pict_type = TENSIX_PICT_TYPE_NONE;
    assert(tensix_enc_send_frame(enc, &in_fr) == TENSIX_OK);
    assert(tensix_enc_receive_packet(enc, &epkt) == TENSIX_OK);
    assert((epkt.flags & TENSIX_PKT_FLAG_KEY) != 0);
    assert(epkt.pts == 9000);
    tensix_packet_unref(&epkt);

    /* Drain EOF */
    assert(tensix_enc_send_frame(enc, NULL) == TENSIX_OK);
    assert(tensix_enc_receive_packet(enc, &epkt) == TENSIX_EOF);
    assert(tensix_dec_send_packet(dec, NULL) == TENSIX_OK);
    assert(tensix_dec_receive_frame(dec, &out_fr) == TENSIX_EOF);

    tensix_dec_close(dec);
    tensix_enc_close(enc);
    free(nv12_in);
}

int main(void)
{
    test_metadata_and_codecs();
    test_option_validation();
    test_global_headers();
    test_nv12_force_key_and_flush_roundtrip();
    printf("libtensixvideo C11 API v%s comprehensive test suite PASSED\n",
           tensix_video_version());
    return 0;
}
