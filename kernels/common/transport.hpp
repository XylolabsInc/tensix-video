// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include "api/dataflow/dataflow_api.h"
#include "picture.hpp"

namespace video {
struct Transport {
    uint32_t input, storage, output, completion;
    uint32_t input_pages, state_pages, frame_pages;
    int32_t *operand;
    int32_t *second;
    uint8_t *syntax,*persistent;

    void transfer(bool writing, uint32_t base, unsigned page_id, void *local, unsigned count) {
        auto a = TensorAccessor(TensorAccessorArgs<0>(),base,page);
        uint32_t dst = reinterpret_cast<uintptr_t>(local);
        for (unsigned i=0; i<count; ++i) {
            if (writing) noc_async_write_page(page_id+i,a,dst+i*page);
            else noc_async_read_page(page_id+i,a,dst+i*page);
        }
        if (writing) noc_async_write_barrier();
        else noc_async_read_barrier();
    }
    void read(unsigned id, void *p, unsigned n) { transfer(false,storage,id,p,n); }
    void write(unsigned id, void *p, unsigned n) { transfer(true,storage,id,p,n); }
    void write_output(unsigned id, uint8_t *p) {
        unsigned slot=id/frame_pages;
        uint32_t base=slot?get_arg_val<uint32_t>(12+slot):output;
        transfer(true,base,id%frame_pages,p,1);
    }

    void begin(bool two=false) {
        cb_reserve_back(0,1);
        operand = reinterpret_cast<int32_t *>(get_write_ptr(0));
        second = nullptr;
        if (two) {
            cb_reserve_back(1,1);
            second = reinterpret_cast<int32_t *>(get_write_ptr(1));
        }
    }
    void control(uint32_t value) {
        cb_reserve_back(4,1);
        *reinterpret_cast<volatile uint32_t *>(get_write_ptr(4)) = value;
        cb_push_back(4,1);
    }
    const int32_t *run(unsigned op, unsigned out=16) {
        cb_push_back(0,1);
        if (second) cb_push_back(1,1);
        control(op | (out << 16) | (second ? 1u << 24 : 0));
        cb_wait_front(out,1);
        return reinterpret_cast<const int32_t *>(get_read_ptr(out));
    }
    void release(unsigned out=16) { cb_pop_front(out,1); }
};

template<class Decoder, unsigned ImageCB, unsigned StackPages, unsigned InputArenas=1>
__attribute__((noinline)) void dispatch() {
    unsigned image_pages = get_arg_val<uint32_t>(8);
    unsigned workspace_pages = get_arg_val<uint32_t>(9);
    Transport io{get_arg_val<uint32_t>(0),get_arg_val<uint32_t>(2),
                 get_arg_val<uint32_t>(3),get_arg_val<uint32_t>(4),
                 get_arg_val<uint32_t>(7),get_arg_val<uint32_t>(10),get_arg_val<uint32_t>(11)};
    io.persistent=reinterpret_cast<uint8_t *>(get_arg_val<uint32_t>(12));
    cb_reserve_back(ImageCB,image_pages);
    auto *image = reinterpret_cast<uint8_t *>(get_write_ptr(ImageCB));
    io.transfer(false,get_arg_val<uint32_t>(1),0,image,image_pages*4);
    cb_push_back(ImageCB,image_pages);
    uint32_t length = get_arg_val<uint32_t>(5);
    bool reset = get_arg_val<uint32_t>(6) != 0;
    auto *base = reinterpret_cast<uint8_t *>(get_write_ptr(5));
    if constexpr(InputArenas==2) io.syntax=base+io.input_pages*page;
    Arena arena{base+(InputArenas*io.input_pages+StackPages)*page,base+workspace_pages*page};
    auto *done=Decoder::completion(io,arena);
    bool fits=done && length<=io.input_pages*page;
    if(!done) done=reinterpret_cast<Completion *>(base);
    fill_bytes(done,page);
    if (!fits) {
        done->status = 3;
    } else {
        if (length) io.transfer(false,io.input,0,base,pages(length));
        Decoder::dispatch(io,arena,*done,base,length,reset);
    }
    io.control(0xffffffffu);
    io.transfer(true,io.completion,0,done,1);
}
}

// The parser and its callback share a caller-owned stack in L1.
// The assembly call below is invisible to link-time reachability analysis.
extern "C" __attribute__((used, noinline)) void video_dispatch();
inline void video_entry(unsigned stack_pages,unsigned input_arenas=1) {
    unsigned workspace_pages = get_arg_val<uint32_t>(9);
    cb_reserve_back(5,workspace_pages);
    uintptr_t top = get_write_ptr(5) + (input_arenas*get_arg_val<uint32_t>(7)+stack_pages)*1024u;
    asm volatile("mv s1, sp\n\tmv sp, %0\n\tcall video_dispatch\n\tmv sp, s1"
                 : : "r"(top) : "s1", "ra", "t0", "t1", "t2", "t3", "t4", "t5", "t6",
                                 "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "memory");
}
