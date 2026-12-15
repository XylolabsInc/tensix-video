// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "device.h"

ParserWork parser_work;
WorkerWork worker_work;
Stream stream;
H264Mb macroblock;
FilterMb filter_mb;
SyncPage sync_page;
MbJob mb_job;
SliceJob slice_job;
DeblockBorder deblock_border;
ReconBorder recon_border;
