# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Build the freestanding RISC-V HEVC parser and prepare device kernel sources."""
from __future__ import annotations

from functools import cache
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ARCH = [
    "-mcpu=tt-bh", "-march=rv32im", "-mabi=ilp32", "-ffreestanding", "-fno-pic",
    "-ffunction-sections", "-fdata-sections", "-fno-tree-loop-distribute-patterns",
    "-fno-jump-tables", "-mcmodel=medany", "-msmall-data-limit=0", "-Os",
]
HEADERS = (
    "device", "tiles", "storage", "grid", "dpb", "intra_plan",
    "residual", "prediction", "inter", "loop_filter",
)


def sfpi_prefix() -> str:
    import importlib.util

    compiler = shutil.which("riscv-tt-elf-gcc")
    if compiler:
        return compiler.removesuffix("-gcc")
    roots: list[Path] = []
    for var in ("TT_METAL_RUNTIME_ROOT", "TT_METAL_HOME"):
        root = os.environ.get(var)
        if root:
            roots.append(Path(root))
    spec = importlib.util.find_spec("ttnn")
    if spec and spec.origin:
        roots.append(Path(spec.origin).resolve().parent)
    for root in roots:
        for tree in ("runtime/sfpi", "tt_metal/sfpi", "sfpi"):
            prefix = root / tree / "compiler/bin/riscv-tt-elf"
            if os.access(f"{prefix}-gcc", os.X_OK) and os.access(f"{prefix}-nm", os.X_OK):
                return str(prefix)
    raise RuntimeError("Cannot locate riscv-tt-elf-gcc and riscv-tt-elf-nm")


@cache
def build_sources() -> tuple[str, str, str, dict[str, int]]:
    sfpi = sfpi_prefix()
    with tempfile.TemporaryDirectory(prefix="hevc_build_") as tmp:
        work = Path(tmp)
        output = work / "parser.s"
        obj = work / "layout.o"
        subprocess.run(
            [sfpi + "-gcc", *ARCH, "-std=c99", "-S", str(HERE / "parser.c"), "-o", str(output)],
            check=True,
            timeout=60,
        )
        assembly = re.sub(r"(?m)^[ \t]*\.(?:file|attribute|ident)\b.*\n", "", output.read_text())
        assembly = re.sub(
            r"(?m)^([ \t]*\.section[ \t]+)(\.s?rodata[\w.]*)",
            r"\1.text.hevc_constants\2",
            assembly,
        )
        assembly = re.sub(r"\.L([\w.$]+)", r".Lhevc_\1", assembly)
        subprocess.run(
            [sfpi + "-g++", *ARCH, "-std=c++17", "-c", str(HERE / "layout.cpp"), "-o", str(obj)],
            check=True,
            timeout=60,
        )
        raw = subprocess.check_output([sfpi + "-nm", "-S", "--radix=d", str(obj)], text=True, timeout=10)
        sizes = {name: int(size) for _, size, _, name in (line.split() for line in raw.splitlines())}

    api = (HERE / "parser" / "hevc.h").read_text()
    wait_clock = (HERE.parent / "common" / "wait_clock.h").read_text()
    headers = [f'extern "C" {{\n{api}\n}}', wait_clock]
    headers += [
        (HERE / f"{name}.h")
        .read_text()
        .replace('#include "parser/hevc.h"', "")
        .replace("#pragma once", "")
        for name in HEADERS
    ]
    reader = (HERE / "reader.cpp").read_text().replace(
        "// HEVC_PARSER_SOURCE",
        f'asm(R"hevc_asm(\n.option push\n{assembly}\n.option pop\n.text\n)hevc_asm");\n'
        + "\n".join(headers),
    )
    worker = (HERE / "reconstruct.cpp").read_text().replace(
        "// HEVC_WORKER_SOURCE", "\n".join(headers)
    )
    compute = (HERE / "compute.cpp").read_text().replace(
        '#include "codec_state.h"', (HERE / "codec_state.h").read_text()
    )
    return reader, worker, compute, sizes
