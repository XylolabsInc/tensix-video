# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Assemble the four independent AV1 data-movement kernels."""
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
BASE = ("av1.h", "bits.h", "intra_records.h", "av1_multi.h")
TYPES = ("itx.h", "tables.h", "tile.h")
STAGES = {
    "header": ("header_reader.cpp", ("header.c", "parser.c")),
    "parse": ("parse_inter_reader.cpp", (*TYPES, "loop_filter.h", "tile_internal.h", "inter_warp.h",
              "entropy.c", "modes.c", "palette.c", "inter.c", "coefficients.c", "tile.c")),
    "recon": ("recon_inter_reader.cpp", (*TYPES, "intra.h", "inter_tables.h", "inter_warp.h",
              "inter_pred.h", "itx.c", "intra.c", "inter_pred.c")),
    "loop": ("inter_loop_reader.cpp", (*TYPES, "loop_filter.h", "filter_samples.h",
             "deblock.c", "cdef.c", "restoration.c", "grain_gaussian.h", "grain.c")),
}


def build_sources():
    result = {}
    for stage_id, (name, (kernel, files)) in enumerate(STAGES.items(), 1):
        parts = ['#include "api/dataflow/dataflow_api.h"', '#define AV1_COLLECT_FILTERS 1',
                 '#define AV1_NO_COEFF_CHECKSUM 1', '#pragma GCC optimize ("Os")',
                 f'constexpr unsigned stage_id = {stage_id};']
        for common in ("device_wait.h", "storage.h"):
            parts.append((HERE / common).read_text())
        for file in (*BASE, *files):
            source = (HERE / "src" / file).read_text()
            parts.append(re.sub(r'^#include "[^"]*"[^\n]*$', "", source, flags=re.M))
        parts.extend(((HERE / kernel).read_text(), (HERE / "entry.cpp").read_text()))
        result[name] = "\n".join(parts)
    return result
