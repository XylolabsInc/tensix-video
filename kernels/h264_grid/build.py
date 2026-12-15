# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Build and measure the freestanding H.264 parser using the active tt-metal SFPI toolchain."""
from __future__ import annotations

import importlib.util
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


def _sfpi_prefix() -> str:
    env_bin = os.environ.get("TENSIX_SFPI_PREFIX")
    if env_bin:
        return env_bin
    found = shutil.which("riscv-tt-elf-gcc")
    if found:
        return found[:-4]
    roots: list[Path] = []
    if os.environ.get("TT_METAL_RUNTIME_ROOT"):
        roots.append(Path(os.environ["TT_METAL_RUNTIME_ROOT"]))
    spec = importlib.util.find_spec("ttnn")
    if spec and spec.origin:
        roots.append(Path(spec.origin).resolve().parent)
    for root in roots:
        for cand in (
            root / "runtime" / "sfpi" / "compiler" / "bin" / "riscv-tt-elf-gcc",
            root / "sfpi" / "compiler" / "bin" / "riscv-tt-elf-gcc",
        ):
            if cand.is_file():
                return str(cand)[:-4]
    raise RuntimeError("Could not locate riscv-tt-elf-gcc in PATH or ttnn runtime")


def build_parser(unit: Path, layout: Path):
    sfpi = _sfpi_prefix()
    with tempfile.TemporaryDirectory(prefix="tensix_h264_parser_") as td:
        work = Path(td)
        assembly, obj = work / "parser.s", work / "layout.o"
        cxx = layout.suffix == ".cpp"
        subprocess.run([sfpi + "-gcc", *ARCH, "-std=c99", "-S", str(unit), "-o", str(assembly)],
                       timeout=45, check=True)
        subprocess.run([sfpi + ("-g++" if cxx else "-gcc"), *ARCH,
                        "-std=" + ("c++17" if cxx else "c99"), "-c", str(layout), "-o", str(obj)],
                       timeout=45, check=True)
        raw = subprocess.check_output([sfpi + "-nm", "-S", "--radix=d", str(obj)],
                                      text=True, timeout=5)
        sizes = {name: int(size) for _, size, _, name in (line.split() for line in raw.splitlines())}
        return assembly.read_text(), sizes


def embed_parser(assembly: str, header: str = "") -> str:
    def constant_section(match):
        name = match[2]
        if name.removeprefix(".rodata.").startswith(
            ("run_before", "total_zero", "chroma_zero", "coeff_token", "names", "str1")
        ):
            return match[0]
        return match[1] + ".text.h264_constants" + name

    asm = re.sub(r"(?m)^[ \t]*\.(?:file|attribute|ident)\b.*\n", "", assembly)
    asm = re.sub(r"(?m)^([ \t]*\.section[ \t]+)(\.s?rodata[\w.]*)", constant_section, asm)
    asm = re.sub(r"\.L([\w.$]+)", r".Lh264_\1", asm)
    api = (HERE / "parser" / "h264.h").read_text()
    return (f"extern \"C\" {{\n{api}\n{header}\n}}\n"
            f"asm(R\"h264_asm(\n.option push\n{asm}\n.option pop\n.text\n)h264_asm\");")
