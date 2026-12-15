// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "../common/transport.hpp"
#include "reconstruct.hpp"

extern "C" void video_dispatch() { video::dispatch<h264::Decoder,6,12,2>(); }
void kernel_main() { video_entry(12,2); }
