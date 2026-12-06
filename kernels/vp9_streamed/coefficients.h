/* VP9 sections 9.2 and 9.3. The transform owns its bool window, scan cursor
 * and coefficient destination until EOB. The BRISC only decodes syntax. */
static unsigned tokens(TileWork *w, const Vp9Block *b, unsigned plane, unsigned x4,
                       unsigned y4, unsigned tx, unsigned type)
{
    static const uint8_t energy_class[] = {0,1,2,3,3,4,4,5,5,5,5};
    static const uint8_t base[] = {0,1,2,3,4,5,7,11,19,35,67};
    static const uint8_t lengths[] = {1,2,3,4,5,14};
    static const uint8_t suffix[6][14] = {
        {159}, {165,145}, {173,148,140}, {176,155,140,135},
        {180,157,141,134,130}, {254,254,254,252,249,243,230,196,177,153,140,133,130,129}
    };
    Record *record = &((FrameWork *)w->user)->entropy.outgoing;
    int16_t *dst = record->tokens + record->samples;
    const StaticTables *tables = rom;
    const ScanStep *scan = tables->scan + tables->scan_offset[tx][type == ADST_ADST ? DCT_DCT : type];
    const unsigned size = 16u << (2*tx);
    const uint8_t *model = &w->s->probs.coef[tx][plane != 0][b->inter][0][0][0];
    uint32_t (*counts)[2] = w->counts ? w->counts->branch +
        ((uintptr_t)model - (uintptr_t)&w->s->probs) : 0;
    unsigned ctx = dc_context(w, plane, x4, y4, 1u << tx);
    unsigned c = 0, check_eob = 1, nonzero = 0;
    uint8_t energy[1024];
    Vp9Bool bits = w->bits;
    while (c < size && bits.status == VP9_OK) {
        const ScanStep *step = scan+c;
        unsigned off = step->band_offset + 3*ctx;
        const uint8_t *p = model + off;
        if (check_eob) {
            unsigned more = vp9_bool_step(&bits, p[0]);
            if (counts) ++counts[off][more];
            if (!more) break;
        }
        unsigned token = vp9_bool_step(&bits, p[1]);
        if (counts) ++counts[off+1][token];
        if (token) {
            unsigned pivot = p[2];
            unsigned large = vp9_bool_step(&bits, pivot);
            if (counts) ++counts[off+2][large];
            if (large) {
                const uint8_t *row = tables->pareto[pivot];
                int node = 0;
                do {
                    unsigned bit = vp9_bool_step(&bits, row[node>>1]);
                    node = token_suffix_tree[node+bit];
                } while (node > 0);
                token = (unsigned)-node;
            }
            unsigned extra = 0;
            if (token >= 5) {
                const uint8_t *prob = suffix[token-5], *end = prob + lengths[token-5];
                do { extra = (extra<<1) | vp9_bool_step(&bits, *prob++); } while (prob != end);
            }
            int magnitude = (int)(base[token]+extra);
            dst[step->raster] = vp9_bool_step(&bits,128) ? -magnitude : magnitude;
            ++nonzero;
        } else {
            dst[step->raster] = 0;
        }
        energy[step->raster] = energy_class[token];
        check_eob = token != 0;
        if (++c == size) break;
        ctx = (1u + energy[step[1].neighbor0] + energy[step[1].neighbor1]) >> 1;
    }
    w->bits = bits;
    w->tile->nonzero_tokens += nonzero;
    /* A DC-only record uses one word. Clear the unused scan tail only when
     * the reconstruction record actually reserves a full transform. */
    if (c > 1)
        for (unsigned k=c; k<size; ++k) dst[scan[k].raster] = 0;
    return c;
}
