# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs

"""Download and authenticate canonical coded inputs and display-order I420 references."""

import argparse
import fnmatch
import hashlib
import io
import os
import re
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

if __package__:
    from .streams import DEFAULT, FRAME_LIST_SHA256, H264, VP9
else:
    from streams import DEFAULT, FRAME_LIST_SHA256, H264, VP9

WEBM = "http://downloads.webmproject.org/test_data/libvpx/"
JVT = "https://www.itu.int/wftp3/av-arch/jvt-site/draft_conformance/"


def verified(data, expected, label):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {label}")
    return data


def download(url, sha):
    with urlopen(url, timeout=45) as response:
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


@lru_cache(maxsize=None)
def jvt_archives(directory):
    with urlopen(directory, timeout=45) as response:
        index = response.read().decode("utf-8")
    return re.findall(r'<a href="[^"]+">([\w.-]+\.zip)</a>', index, re.IGNORECASE)


def fetch(name, dest):
    if name in VP9:
        ext = ".webm"
        sha, md5_sha = VP9[name]
        coded = download(WEBM + name + ext, sha)
        frames = upstream_md5(download(WEBM + name + ext + ".md5", md5_sha))
    else:
        ext = ".264"
        pattern, w, h, count, sha, coded_sha, plane_sha = H264[name]
        suite, _, filename = pattern.rpartition("/")
        directory = JVT + (suite or "AVCv1") + "/"
        matches = fnmatch.filter(jvt_archives(directory), filename)
        if len(matches) != 1:
            raise ValueError(f"expected one JVT archive for {pattern}, found {len(matches)}")
        url = directory + matches[0]
        with zipfile.ZipFile(io.BytesIO(download(url, sha))) as z:
            bit, = [n for n in z.namelist() if n.lower().endswith((".264", ".jsv"))]
            yuv, = [n for n in z.namelist() if n.lower().endswith(".yuv")]
            coded = verified(z.read(bit), coded_sha, name)
            planes = memoryview(verified(z.read(yuv), plane_sha, name + " I420"))
        size = w*h + 2*((w+1)//2)*((h+1)//2)
        if len(planes) != count*size:
            raise ValueError(f"reference size mismatch for {name}")
        frames = [(i+1, w, h, hashlib.md5(planes[i*size:(i+1)*size]).hexdigest())
                  for i in range(count)]
    normalized = "".join(f"{i} {w} {h} {md5}\n" for i,w,h,md5 in frames).encode()
    verified(normalized, FRAME_LIST_SHA256[name], name + " reference list")
    save(dest / (name + ext), coded)
    save(dest / (name + ".frames"), normalized)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=os.getenv("TENSIX_VIDEO_STREAMS"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--full", action="store_true")
    group.add_argument("--stream", action="append", choices=sorted(VP9.keys() | H264.keys()))
    args = parser.parse_args(argv)
    if args.dir is None:
        parser.error("supply --dir or TENSIX_VIDEO_STREAMS")
    args.dir.mkdir(parents=True, exist_ok=True)
    for name in args.stream or (list(VP9)+list(H264) if args.full else DEFAULT):
        fetch(name, args.dir)
        print(name, "verified")


if __name__ == "__main__":
    main()
