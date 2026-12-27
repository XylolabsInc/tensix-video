# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import os
from pathlib import Path

import pytest

from scripts.streams import AV1, DEFAULT, H264, HEVC, STAGES, VP9

ALL_STREAMS = sorted(VP9.keys() | H264.keys() | HEVC.keys() | AV1.keys())


def pytest_configure(config):
    config.addinivalue_line("markers", "first_idr: compare the first IDR and drain the decoder")


def pytest_addoption(parser):
    parser.addoption("--streams-dir", type=Path, default=os.environ.get("TENSIX_VIDEO_STREAMS"))
    parser.addoption("--full", action="store_true")
    parser.addoption("--h264-max-mbs", type=int, help="exercise a fixed H.264 macroblock capacity")
    parser.addoption("--max-frames", type=int, default=None, help="cap compared displayed frames per stream")
    parser.addoption("--stream", action="append", choices=ALL_STREAMS)
    parser.addoption("--stage", choices=list(STAGES))


def pytest_terminal_summary(terminalreporter):
    lines = [
        value
        for outcome in ("passed", "failed")
        for report in terminalreporter.getreports(outcome)
        if report.when == "call"
        for name, value in report.user_properties
        if name == "frames"
    ]
    if lines:
        terminalreporter.section("frames compared with the reference")
        for line in lines:
            terminalreporter.write_line(line)


def pytest_generate_tests(metafunc):
    if "stream" in metafunc.fixturenames:
        option = metafunc.config.getoption
        if sum(map(bool, (option("--stream"), option("--stage"), option("--full")))) > 1:
            raise pytest.UsageError("select one of --stream, --stage and --full")
        streams = option("--stream") or STAGES.get(option("--stage"))
        if streams is None:
            streams = [*VP9, *H264, *HEVC, *AV1] if option("--full") else [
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
