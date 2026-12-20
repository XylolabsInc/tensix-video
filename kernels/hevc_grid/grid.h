// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

enum Signal { PictureReady, Arrivals, WaveReady, PictureDone, CtuReady, RowProgress, ParseDone };
constexpr unsigned GRID_WIDTH = get_compile_time_arg_val(8);
// Wall-clock tick allowances for a single wave and for a picture handoff.
constexpr uint64_t WAVE_WAIT_TICKS = 1ULL << 32;
constexpr uint64_t PICTURE_WAIT_TICKS = 1ULL << 35;

static volatile uint32_t* semaphore(Signal id) {
    return reinterpret_cast<volatile uint32_t*>(get_semaphore(id));
}

static void notify_val(unsigned rank, Signal id, unsigned value) {
    asm volatile("fence" ::: "memory");
    auto target = get_virtual_coord_from_worker_logical_coord(rank % GRID_WIDTH, rank / GRID_WIDTH);
    noc_semaphore_inc(get_noc_addr(target.x, target.y, get_semaphore(id)), value);
}

static void notify(unsigned rank, Signal id) {
    notify_val(rank, id, 1);
}

static bool wait_signal(Signal id, unsigned value, uint64_t ticks) {
    const auto* counter = semaphore(id);
    codec::WaitClock clock;
    do {
        invalidate_l1_cache();
        if (*counter >= value) return true;
    } while (!clock.expired(ticks));
    return false;
}

static int wait_or_abort(Signal id, unsigned value, uint64_t ticks) {
    const auto* counter = semaphore(id);
    const auto* done = semaphore(ParseDone);
    codec::WaitClock clock;
    do {
        invalidate_l1_cache();
        if (*counter >= value) return 1;
        if (*done >= 2) return -1;
    } while (!clock.expired(ticks));
    return 0;
}

static bool rendezvous(unsigned rank, unsigned phase) {
    if (WORKERS == 1) return true;
    if (rank == 1) {
        if (!wait_signal(Arrivals, phase * (WORKERS - 1), WAVE_WAIT_TICKS)) return false;
        for (unsigned worker = 2; worker <= WORKERS; ++worker) notify(worker, WaveReady);
        return drain_atomics();
    }
    notify(1, Arrivals);
    if (!drain_atomics()) return false;
    return wait_signal(WaveReady, phase, WAVE_WAIT_TICKS);
}

static unsigned aligned_arena() {
    return (get_write_ptr(5) + PAGE - 1) & ~(PAGE - 1);
}

static void clear_page(unsigned address) {
    auto* words = reinterpret_cast<volatile uint32_t*>(address);
    for (unsigned i = 0; i < PAGE / 4; ++i) words[i] = 0;
}

static void prepare_stack(unsigned base) {
    auto* words = reinterpret_cast<volatile uint32_t*>(base);
    for (unsigned i = 0; i < STACK_BYTES / 4; ++i) words[i] = 0xfec0a75b;
}

static unsigned stack_peak(unsigned base) {
    auto* words = reinterpret_cast<volatile uint32_t*>(base);
    unsigned free = 0;
    while (free < STACK_BYTES / 4 && words[free] == 0xfec0a75b) ++free;
    return STACK_BYTES - 4 * free;
}

static void write_ctu_record(ParserWork& w, unsigned rs) {
    auto& r = w.record;
    unsigned page = record_base(w) + rs * pages(sizeof(CtuRecord));
    write_pages<Scratch>(w.scratch_address, page, 1, &r);
    write_pages<Scratch>(w.scratch_address, page + offsetof(CtuRecord, blocks) / PAGE,
                         pages(r.block_count * sizeof(Block)), r.blocks);
    write_pages<Scratch>(w.scratch_address, page + offsetof(CtuRecord, samples) / PAGE,
                         pages(r.sample_count * sizeof(int16_t)), r.samples);
    write_pages<Scratch>(w.scratch_address, page + offsetof(CtuRecord, pus) / PAGE,
                         pages(r.pu_count * sizeof(HevcPu)), r.pus);
    finish_writes(w);
}

static void read_ctu_record(Work& w, unsigned rs) {
    auto& r = w.record;
    unsigned page = record_base(w) + rs * pages(sizeof(CtuRecord));
    read_pages<Scratch>(w.scratch_address, page, 1, &r);
    finish_reads(w);
    read_pages<Scratch>(w.scratch_address, page + offsetof(CtuRecord, blocks) / PAGE,
                        pages(r.block_count * sizeof(Block)), r.blocks);
    read_pages<Scratch>(w.scratch_address, page + offsetof(CtuRecord, samples) / PAGE,
                        pages(r.sample_count * sizeof(int16_t)), r.samples);
    read_pages<Scratch>(w.scratch_address, page + offsetof(CtuRecord, pus) / PAGE,
                        pages(r.pu_count * sizeof(HevcPu)), r.pus);
    finish_reads(w);
}
