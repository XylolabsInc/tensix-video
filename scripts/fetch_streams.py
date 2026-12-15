# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Download and authenticate canonical coded inputs and display-order I420 references."""

import argparse
import fnmatch
import hashlib
import io
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

if __package__:
    from .streams import (
        AV1,
        AV1_EXT,
        DEFAULT,
        FRAME_LIST_SHA256,
        H264,
        H264_MEMBERS,
        HEVC,
        HEVC_MEMBERS,
        STAGES,
        VP9,
        VP9_EXT,
    )
else:
    from streams import (
        AV1,
        AV1_EXT,
        DEFAULT,
        FRAME_LIST_SHA256,
        H264,
        H264_MEMBERS,
        HEVC,
        HEVC_MEMBERS,
        STAGES,
        VP9,
        VP9_EXT,
    )

WEBM = "http://downloads.webmproject.org/test_data/libvpx/"
JVT = "https://www.itu.int/wftp3/av-arch/jvt-site/draft_conformance/"
HEVC_BASE = "https://www.itu.int/wftp3/av-arch/jctvc-site/bitstream_exchange/draft_conformance/HEVC_v1/"
AOM = "https://storage.googleapis.com/aom-test-data/"

ALL_STREAMS = sorted(VP9.keys() | H264.keys() | HEVC.keys() | AV1.keys())


def verified(data, expected, label):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {label}")
    return data


def download(url, sha):
    with urlopen(url, timeout=60) as response:
        return verified(response.read(), sha, url)


def save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def upstream_md5(data):
    frames = []
    for i, line in enumerate(data.decode("ascii").splitlines(), 1):
        match = re.fullmatch(r"([0-9a-fA-F]{32})\s+\*?.+?-(\d+)x(\d+)-(\d+)\.i420", line)
        if not match or int(match[4]) != i or min(int(match[2]), int(match[3])) < 1:
            raise ValueError(f"invalid display reference at line {i}")
        frames.append((i, int(match[2]), int(match[3]), match[1].lower()))
    if not frames:
        raise ValueError("empty display reference")
    return frames


def ffmpeg_framemd5(coded, ext, fallback_w, fallback_h):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to derive display-order I420 frame MD5s")
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        tmp.write(coded)
    try:
        out = subprocess.check_output(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(tmp_path),
                "-f",
                "framemd5",
                "-pix_fmt",
                "yuv420p",
                "-",
            ],
            text=True,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
    w, h = fallback_w, fallback_h
    frames = []
    idx = 0
    for line in out.splitlines():
        if line.startswith("#dimensions "):
            m = re.search(r"(\d+)x(\d+)", line)
            if m:
                w, h = int(m[1]), int(m[2])
        elif not line.startswith("#") and line.strip():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6 and parts[0] == "0":
                idx += 1
                frames.append((idx, w, h, parts[5].lower()))
    if not frames:
        raise ValueError("ffmpeg produced no display frames")
    return frames


@lru_cache(maxsize=None)
def jvt_archives(directory):
    with urlopen(directory, timeout=45) as response:
        index = response.read().decode("utf-8")
    return re.findall(r'<a href="[^"]+">([\w.-]+\.zip)</a>', index, re.IGNORECASE)


def stream_extension(name):
    if name in VP9:
        return VP9_EXT.get(name, ".webm")
    if name in H264:
        return ".264"
    if name in HEVC:
        return ".265"
    if name in AV1:
        return AV1_EXT.get(name, ".ivf")
    raise KeyError(f"unknown stream: {name}")


def stream_coded_sha256(name):
    if name in VP9:
        return VP9[name][0]
    if name in H264:
        return H264[name][5]
    if name in HEVC:
        return HEVC[name][5]
    if name in AV1:
        return AV1[name][0]
    raise KeyError(f"unknown stream: {name}")


def _pick_member(archive, explicit, suffixes, label):
    if explicit is not None:
        return explicit
    candidates = [
        n for n in archive.namelist()
        if not n.endswith("/") and n.lower().endswith(suffixes)
    ]
    if len(candidates) != 1:
        raise ValueError(f"expected one coded member for {label}, found {candidates}")
    return candidates[0]


def fetch(name, dest):
    ext = stream_extension(name)
    coded_path = dest / (name + ext)
    frames_path = dest / (name + ".frames")
    if coded_path.is_file() and frames_path.is_file():
        if (
            hashlib.sha256(coded_path.read_bytes()).hexdigest() == stream_coded_sha256(name)
            and hashlib.sha256(frames_path.read_bytes()).hexdigest() == FRAME_LIST_SHA256[name]
        ):
            return

    if name in VP9:
        sha, md5_sha = VP9[name]
        coded = download(WEBM + name + ext, sha)
        if md5_sha is None:
            frames = ffmpeg_framemd5(coded, ext, 0, 0)
        else:
            frames = upstream_md5(download(WEBM + name + ext + ".md5", md5_sha))
    elif name in AV1:
        sha, md5_sha = AV1[name]
        coded = download(AOM + name + ext, sha)
        frames = upstream_md5(download(AOM + name + ext + ".md5", md5_sha))
    elif name in HEVC:
        archive_name, w, h, count, sha, coded_sha = HEVC[name]
        url = HEVC_BASE + archive_name
        with zipfile.ZipFile(io.BytesIO(download(url, sha))) as z:
            bit = _pick_member(z, HEVC_MEMBERS.get(name), (".bit", ".bin", ".265", ".hevc"), name)
            coded = verified(z.read(bit), coded_sha, name)
        frames = ffmpeg_framemd5(coded, ext, w, h)
        if len(frames) != count:
            raise ValueError(f"expected {count} frames for {name}, got {len(frames)}")
    else:
        pattern, w, h, count, sha, coded_sha, plane_sha = H264[name]
        suite, _, filename = pattern.rpartition("/")
        directory = JVT + (suite or "AVCv1") + "/"
        if "*" in filename or "?" in filename:
            matches = fnmatch.filter(jvt_archives(directory), filename)
            if len(matches) != 1:
                raise ValueError(f"expected one JVT archive for {pattern}, found {len(matches)}")
            url = directory + matches[0]
        else:
            url = directory + filename
        with zipfile.ZipFile(io.BytesIO(download(url, sha))) as z:
            bit = _pick_member(z, H264_MEMBERS.get(name), (".264", ".jsv", ".26l", ".avc", ".h264"), name)
            coded = verified(z.read(bit), coded_sha, name)
            if plane_sha is not None:
                yuv, = [n for n in z.namelist() if n.lower().endswith(".yuv")]
                planes = memoryview(verified(z.read(yuv), plane_sha, name + " I420"))
                size = w * h + 2 * ((w + 1) // 2) * ((h + 1) // 2)
                if len(planes) != count * size:
                    raise ValueError(f"reference size mismatch for {name}")
                frames = [
                    (i + 1, w, h, hashlib.md5(planes[i * size:(i + 1) * size]).hexdigest())
                    for i in range(count)
                ]
            else:
                frames = ffmpeg_framemd5(coded, ext, w, h)
                if len(frames) != count:
                    raise ValueError(f"expected {count} frames for {name}, got {len(frames)}")

    normalized = "".join(f"{i} {w} {h} {md5}\n" for i, w, h, md5 in frames).encode("ascii")
    verified(normalized, FRAME_LIST_SHA256[name], name + " reference list")
    save(coded_path, coded)
    save(frames_path, normalized)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=os.getenv("TENSIX_VIDEO_STREAMS"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--full", action="store_true")
    group.add_argument("--stage", choices=list(STAGES))
    group.add_argument("--stream", action="append", choices=ALL_STREAMS)
    args = parser.parse_args(argv)
    if args.dir is None:
        parser.error("supply --dir or TENSIX_VIDEO_STREAMS")
    args.dir.mkdir(parents=True, exist_ok=True)
    if args.stream:
        names = args.stream
    elif args.stage:
        names = STAGES[args.stage]
    elif args.full:
        names = [*VP9, *H264, *HEVC, *AV1]
    else:
        names = DEFAULT
    for name in names:
        fetch(name, args.dir)
        print(name, "verified")


if __name__ == "__main__":
    main()
