# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs

import os
from pathlib import Path

import pytest

from scripts.streams import DEFAULT, H264, STAGES, VP9

def pytest_configure(config):
    config.addinivalue_line("markers", "first_idr: compare the first IDR and drain the decoder")


def pytest_addoption(parser):
    parser.addoption("--streams-dir", type=Path, default=os.environ.get("TENSIX_VIDEO_STREAMS"))
    parser.addoption("--full", action="store_true")
    parser.addoption("--h264-max-mbs", type=int, help="exercise a fixed H.264 macroblock capacity")
    parser.addoption("--stream", action="append", choices=sorted(VP9.keys() | H264.keys()))
    parser.addoption("--stage", choices=list(STAGES))


def pytest_generate_tests(metafunc):
    if "stream" in metafunc.fixturenames:
        option = metafunc.config.getoption
        if sum(map(bool, (option("--stream"), option("--stage"), option("--full")))) > 1:
            raise pytest.UsageError("select one of --stream, --stage and --full")
        streams = option("--stream") or STAGES.get(option("--stage"))
        if streams is None:
            streams = [*VP9, *H264] if option("--full") else [
                pytest.param(name, id=name + "-first-idr", marks=pytest.mark.first_idr)
                if name == "ba1-d" else name for name in DEFAULT
            ]
        metafunc.parametrize("stream", streams)


@pytest.fixture(scope="session")
def device():
    import ttnn
    if not os.getenv("TT_METAL_SIMULATOR"):
        pytest.fail("TT_METAL_SIMULATOR must select a public ttsim library")
    from tensix_video import open_decoder_device
    dev = open_decoder_device()
    try:
        yield dev
    finally:
        ttnn.close_device(dev)
