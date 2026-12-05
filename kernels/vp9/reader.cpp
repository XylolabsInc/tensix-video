// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

#include "../common/transport.hpp"
#include "reconstruct.hpp"

extern "C" void video_dispatch() { video::dispatch<vp9::Decoder,2,8>(); }
void kernel_main() { video_entry(8); }
