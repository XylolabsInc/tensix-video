# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs

from hashlib import md5, sha256
from itertools import zip_longest

from scripts.streams import FRAME_LIST_SHA256, H264, VP9
from tensix_video import H264Decoder, VP9Decoder
from tensix_video.containers import stream_units


def test_displayed_frames(stream, device, request):
    folder = request.config.getoption("--streams-dir")
    assert folder is not None, "supply --streams-dir or TENSIX_VIDEO_STREAMS"
    vp9 = stream in VP9
    coded = (folder / (stream + (".webm" if vp9 else ".264"))).read_bytes()
    source = VP9[stream][0] if vp9 else H264[stream][5]
    assert sha256(coded).hexdigest() == source
    _, units = stream_units(coded)
    units = list(units)
    reference = (folder / (stream+".frames")).read_bytes()
    assert sha256(reference).hexdigest() == FRAME_LIST_SHA256[stream]
    expected = [line.split() for line in reference.decode("ascii").splitlines()]
    assert expected
    stage = request.config.getoption("--stage")
    if stage in ("vp9-keys", "h264-idr", "h264-high-idr") or request.node.get_closest_marker("first_idr"):
        units, expected = units[:1], expected[:1]
    elif stage in ("h264-pb", "h264-pb-small"):
        # These prefixes end after the first group of reordered pictures.
        prefix = {"ba2-d": 2, "caba3-b": 3, "hcafr1-c": 4}[stream]
        units, expected = units[:prefix], expected[:prefix]
    width, height = max(int(f[1]) for f in expected), max(int(f[2]) for f in expected)
    if vp9:
        capacity = {"max_width": width, "max_height": height}
    else:
        limit = request.config.getoption("--h264-max-mbs")
        capacity = {"max_mbs": ((width+15)//16)*((height+15)//16) if limit is None else limit}
    checked = equal = 0
    mismatches = []
    try:
        with (VP9Decoder if vp9 else H264Decoder)(device=device, max_input=max(map(len, units)), **capacity) as decoder:
            for i, (frame, ref) in enumerate(zip_longest(decoder.decode(units), expected), 1):
                actual = None if frame is None else [str(i), str(frame.width), str(frame.height),
                                                      md5(frame.i420).hexdigest()]
                if actual is not None and ref is not None:
                    checked += 1
                    print(f"{stream} frame {i} {frame.width}x{frame.height} "
                          f"md5 {actual[3]} reference {ref[3]}", flush=True)
                if actual == ref:
                    equal += 1
                else:
                    mismatches.append((i, actual, ref))
    finally:
        print(f"{stream} {equal}/{checked} displayed frames matched, {len(expected)} expected")
    assert not mismatches, mismatches[:5]
