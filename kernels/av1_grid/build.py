# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Assemble freestanding C99 AV1 sources into the three Tensix kernel stages."""
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"

PARSE_SOURCE = (
    "av1.h", "bits.h", "itx.h", "tables.h", "intra_records.h", "av1_multi.h", "tile.h", "loop_filter.h",
    "tile_internal.h", "inter_warp.h",
    "header.c", "parser.c", "entropy.c", "modes.c", "palette.c",
    "inter.c", "coefficients.c", "tile.c",
)

RECON_TYPES = ("av1.h", "bits.h", "tables.h", "intra_records.h", "av1_multi.h", "tile.h", "intra.h")

COMPUTE_SOURCE = (
    "av1.h", "bits.h", "itx.h", "tables.h", "intra_records.h", "av1_multi.h", "tile.h", "intra.h",
    "inter_tables.h", "inter_warp.h", "inter_pred.h",
    "itx.c", "intra.c", "inter_pred.c",
)

FILTER_TYPES = (
    "av1.h", "bits.h", "tables.h", "intra_records.h", "av1_multi.h", "tile.h", "loop_filter.h", "filter_samples.h",
)

FILTER_SOURCE = ("deblock.c", "cdef.c", "restoration.c", "grain_gaussian.h", "grain.c")


def source_bundle(files, optimize_entropy=False, compact_coefficients=False):
    pieces = []
    hot = ("bits.h", "entropy.c", "palette.c") if compact_coefficients else ("bits.h", "entropy.c", "palette.c", "coefficients.c")
    for name in files:
        text = (SRC / name).read_text()
        text = re.sub(r'^#include "[^"]*"\s*$', "", text, flags=re.M)
        if optimize_entropy and name in hot:
            text = (
                '#pragma GCC push_options\n#pragma GCC optimize ("O2", "no-inline-functions")\n'
                + text + "\n#pragma GCC pop_options\n"
            )
        pieces.append(text)
    return "\n".join(pieces)


def build_sources():
    wait_src = (HERE / "device_wait.h").read_text()
    mailbox_src = (HERE / "inter_mailbox.h").read_text()
    loop_job_src = (HERE / "loop_job.h").read_text()

    parse_src = (
        "#define AV1_COLLECT_FILTERS 1\n"
        + (HERE / "parse_inter_reader.cpp").read_text()
        .replace("// AV1_C99_SOURCE", source_bundle(PARSE_SOURCE, optimize_entropy=True, compact_coefficients=True))
        .replace("// AV1_DEVICE_WAIT", wait_src)
    )
    recon_reader_src = (
        (HERE / "recon_inter_reader.cpp").read_text()
        .replace("// AV1_TYPES_SOURCE", source_bundle(RECON_TYPES))
        .replace("// AV1_MAILBOX_SOURCE", mailbox_src)
        .replace("// AV1_DEVICE_WAIT", wait_src)
    )
    recon_compute_src = (
        (HERE / "inter_compute.cpp").read_text()
        .replace("// AV1_C99_SOURCE", source_bundle(COMPUTE_SOURCE))
        .replace("// AV1_MAILBOX_SOURCE", mailbox_src)
        .replace("// AV1_DEVICE_WAIT", wait_src)
    )
    filter_types_src = source_bundle(FILTER_TYPES)
    filter_code_src = source_bundle(FILTER_SOURCE)
    loop_reader_src = (
        (HERE / "inter_loop_reader.cpp").read_text()
        .replace("// AV1_FILTER_TYPES", filter_types_src)
        .replace("// AV1_FILTER_JOB", loop_job_src)
        .replace("// AV1_DEVICE_WAIT", wait_src)
        .replace("// AV1_FILTER_SOURCE", filter_code_src)
    )
    loop_compute_src = (
        (HERE / "loop_compute.cpp").read_text()
        .replace("// AV1_FILTER_TYPES", filter_types_src)
        .replace("// AV1_FILTER_JOB", loop_job_src)
        .replace("// AV1_DEVICE_WAIT", wait_src)
        .replace("// AV1_FILTER_SOURCE", filter_code_src)
    )
    return {
        "parse": parse_src,
        "recon_reader": recon_reader_src,
        "recon_compute": recon_compute_src,
        "loop_reader": loop_reader_src,
        "loop_compute": loop_compute_src,
    }
