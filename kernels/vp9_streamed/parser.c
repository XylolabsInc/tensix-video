// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

/* Turn current parse-values events into one NoC packet per superblock. */
#include "frame.h"
#include "vp9/internal.h"

static const StaticTables *rom;
void attach_tables(FrameWork *w) { rom=&w->rom; }
#define VP9_RECORD_KERNEL 1
#define vp9_defaults (rom->defaults)
#define vp9_inv_map (rom->inv_map)
#define vp9_intra_partition (rom->partition)
#define vp9_intra_y (rom->y)
#define vp9_intra_uv (rom->uv)
#define dc_step (rom->dc)
#define ac_step (rom->ac)

#pragma GCC push_options
#pragma GCC optimize ("O2")
#include "vp9/bool.c"
#pragma GCC pop_options
#pragma GCC push_options
#pragma GCC optimize ("Os")
#include "vp9/vp9.c"
#pragma GCC pop_options
static uint16_t cap_dc[2], cap_ac[2];

static inline void record_transform_direct(FrameWork *w, const Vp9Block *b, unsigned plane,
                                           unsigned x4, unsigned y4, unsigned eob,
                                           unsigned tx, unsigned type)
{
    Entropy *e = &w->entropy;
    e->any |= eob;
    if (b->inter && !eob) return;
    Record *r = &e->outgoing;
    const Vp9 *s = &e->parser;
    const Vp9Frame *f = &s->frame;
    Transform *t = &r->blocks[r->used++];
    unsigned sub = plane != 0, scale = 2u >> sub;
    unsigned x = x4 - b->mi_col * scale, y = y4 - b->mi_row * scale;
    unsigned mode = plane ? b->uv_mode : b->y_mode[b->width < 8 || b->height < 8 ? 2 * y + x : 3];
    unsigned right = x + (1u << tx) < ((b->width < 8 ? 8u : b->width) >> (2 + sub));
    t->dc = cap_dc[sub];
    t->ac = cap_ac[sub];
    t->plane = plane; t->tx = tx; t->x = 4 * x4; t->y = 4 * y4;
    t->kind = f->lossless ? 4 : type; t->mode = b->inter ? INTER_PRED : mode;
    t->edges = b->inter ? 0 : (x4 > s->tiles[b->tile].col_start * scale ? LEFT : 0) |
               (y4 ? ABOVE : 0) | (!tx && right && y4 ? ABOVE_RIGHT : 0);
    t->nonzero = eob > 1 ? 2 : eob;
    t->offset = r->samples;
    if (eob) r->samples += eob == 1 ? 1u : (16u << (2 * tx));
}

#pragma GCC push_options
#pragma GCC optimize ("Os")
#include "vp9/tile.c"
#pragma GCC pop_options

#pragma GCC push_options
#pragma GCC optimize("Os")
static unsigned clip_u(int n, unsigned max) { return n < 0 ? 0 : (unsigned)n > max ? max : (unsigned)n; }

static void close_block(Entropy *e)
{
    if (!e->active_block) return;
    const Vp9 *s=&e->parser;
    const Vp9Frame *f=&s->frame;
    const Vp9Parameters *p=&s->pending_params;
    const Vp9Block *b=&e->block;
    int level=f->loop_level;
    if (f->seg_enabled && p->feature_enabled[b->segment][1])
        level=clip_u((p->seg_absolute ? 0 : level)+p->feature[b->segment][1],63);
    if (f->loop_delta_enabled) {
        int delta=p->loop_ref_delta[b->ref[0]];
        if (b->inter) delta+=p->loop_mode_delta[b->y_mode[3]!=12];
        level=clip_u(level+delta*(1<<(f->loop_level>>5)),63);
    }
    unsigned uv=b->tx_size, span=vp9_min(b->width,b->height);
    while (uv && (8u<<uv)>span) --uv;
    FilterCell cell={b->width,b->height,b->tx_size,uv,level,
                     b->inter && (b->skip || (span>=8 && !e->any))};
    unsigned h=b->height<8 ? 1 : b->height/8, w=b->width<8 ? 1 : b->width/8;
    for (unsigned y=0; y<h; ++y)
        for (unsigned x=0; x<w; ++x)
            e->outgoing.filter[(b->mi_row&7)+y][(b->mi_col&7)+x]=cell;
    e->active_block=0;
}

static void capture(void *user, Vp9Event event, const void *record)
{
    FrameWork *w=user;
    Entropy *e=&w->entropy;
    Record *r=&e->outgoing;
    const Vp9 *s=&e->parser;
    if (event==VP9_EVENT_PARTITION) {
        const Vp9Partition *p=record;
        if (p->log2_mi_size!=3) return;
        close_block(e);
        if (e->sb_y!=UINT32_MAX) send_record(w);
        e->sb_y=p->mi_row>>3;
        e->sb_x=p->mi_col>>3;
        r->used=r->samples=r->motions=0;
    } else if (event==VP9_EVENT_BLOCK) {
        close_block(e);
        vp9_copy(&e->block,record,sizeof(e->block));
        e->active_block=1;
        e->any=0;
        const Vp9Parameters *p=&s->pending_params;
        const Vp9Frame *f=&s->frame;
        int q=f->base_q;
        if (f->seg_enabled && p->feature_enabled[e->block.segment][0])
            q=clip_u((p->seg_absolute ? 0 : q)+p->feature[e->block.segment][0],255);
        cap_dc[0]=dc_step[clip_u(q+f->delta_q[0],255)];
        cap_ac[0]=ac_step[clip_u(q,255)];
        cap_dc[1]=dc_step[clip_u(q+f->delta_q[1],255)];
        cap_ac[1]=ac_step[clip_u(q+f->delta_q[2],255)];
        if (e->block.inter) vp9_copy(&r->motion[r->motions++],record,sizeof(e->block));
    }
}

void record_tile(FrameWork *w, unsigned index)
{
    Entropy *e=&w->entropy;
    e->sb_y=UINT32_MAX; e->sb_x=0; e->active_block=0;
    vp9_decode_tile(&e->parser,index,capture,w);
    close_block(e);
    if (e->parser.tiles[index].status==VP9_OK && e->sb_y!=UINT32_MAX) send_record(w);
}

#pragma GCC pop_options
