// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

/* Build the freestanding parser in one translation unit for assembly embedding. */
#include "parser/bitstream.c"
#include "parser/cabac.c"
#include "parser/params.c"
#include "parser/residual.c"
#include "parser/slice_data.c"
#include "parser/slice_header.c"
#include "parser/motion.c"
