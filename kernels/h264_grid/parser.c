// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

/* Build the freestanding H.264 parser as a single RV32 translation unit. */
#include "parser/bitstream.c"
#include "parser/headers.c"
#include "parser/dpb.c"
#include "parser/entropy.c"
#include "parser/motion.c"
#include "parser/slice.c"
