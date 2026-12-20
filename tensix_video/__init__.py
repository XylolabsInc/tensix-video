# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Public Python API for VP9, H.264, HEVC, and AV1 codecs on Tenstorrent Tensix."""

from importlib import import_module

_EXPORTS = {
    "AV1Decoder": (".av1_decoder", "AV1Decoder"),
    "AV1DramDecoder": (".av1_dram_decoder", "AV1DramDecoder"),
    "AV1Encoder": (".av1_encoder", "AV1Encoder"),
    "EncodedFrame": (".encoder", "EncodedFrame"),
    "Frame": (".decoder", "Frame"),
    "H264Decoder": (".decoder", "H264Decoder"),
    "H264Encoder": (".encoder", "H264Encoder"),
    "H264MainEncoder": (".h264_encoder_e5", "H264Encoder"),
    "H264MultiCoreDecoder": (".h264_decoder_grid", "H264Decoder"),
    "HEVCDecoder": (".hevc_decoder", "HEVCDecoder"),
    "HEVCEncoder": (".hevc_encoder", "HEVCEncoder"),
    "MultiStreamEncoder": (".multi_stream", "MultiStreamEncoder"),
    "VP9Decoder": (".decoder", "VP9Decoder"),
    "VP9DecoderStreamed": (".vp9_decoder_streamed", "VP9DecoderStreamed"),
    "VP9Encoder": (".vp9_encoder", "VP9Encoder"),
    "open_decoder_device": (".decoder", "open_decoder_device"),
    "partition_grid": (".multi_stream", "partition_grid"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
