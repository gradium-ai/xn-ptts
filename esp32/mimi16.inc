// ================================================================ Mimi transformer glue in int16
// Included by phonon.c after sea16.inc. The residual stream x stays float (128 wide, its adds are
// cheap), but what the linears produce goes through int16 with a scale, in the PIE's arithmetic:
// q, k, v from in_proj (one scale each), the feed-forward's GELU input (int8 range), the attention's
// scores, probabilities and output (the out_proj's int8 input). The vector loops on the board
// (mimi16_pie.h) compute the same bits as the C here.

// pass 2 of a linear's epilogue with per-row factors R (1.15): y = (((acc >> sh1) * E >> 15) * M >> sarm) * R_r >> 15
static inline void epi_out_r_c(const int32_t *acc, int rows, int ldc, int c0, int c1, int sh1, int sarm, const int16_t *E, const int16_t *M, const int16_t *R, int16_t *y, int ys) {
    for (int r = 0; r < rows; r++) {
        const int32_t *a = acc + (size_t)r * ldc; int16_t *yr = y + (size_t)r * ys;
        for (int j = c0; j < c1; j++) {
            int32_t t = sat16i(a[j] >> sh1);
            t = vmul16(t, E[j], 15); t = vmul16(t, M[j], sarm); t = vmul16(t, R[r], 15);
            yr[j] = (int16_t)t;
        }
    }
}
// pass 2 with per-row factors and the residual added in place: y = (((acc >> sh1) * E >> 15) * M >> sarm) * R_r >> 15 + y * Ms >> sar_s; returns max |y|
static inline int32_t epi_out_ra_c(const int32_t *acc, int rows, int ldc, int c0, int c1, int sh1, int sarm, const int16_t *E, const int16_t *M, const int16_t *R, int16_t *y, int ys, int32_t Ms, int sar_s) {
    int32_t mx = 0;
    for (int r = 0; r < rows; r++) {
        const int32_t *a = acc + (size_t)r * ldc; int16_t *yr = y + (size_t)r * ys;
        for (int j = c0; j < c1; j++) {
            int32_t t = sat16i(a[j] >> sh1);
            t = vmul16(t, E[j], 15); t = vmul16(t, M[j], sarm); t = vmul16(t, R[r], 15);
            t = vadd16(t, vmul16(yr[j], Ms, sar_s));
            yr[j] = (int16_t)t; int32_t v = t == -32768 ? 0 : t < 0 ? -t : t; mx = v > mx ? v : mx;
        }
    }
    return mx;
}
// LayerNorm statistics of a row: the sum and the sum of squares, exact
static inline void ln16_stats_c(const int16_t *x, int d, int64_t *s, int64_t *ss) {
    int64_t a = 0, b = 0; for (int i = 0; i < d; i++) { a += x[i]; b += (int64_t)x[i] * x[i]; } *s = a; *ss = b;
}
// z = ((x >> 1) - mh) * R >> sar (the row centred and scaled to z = (x - m) / sigma / 32 in 1.15), y = z * W >> 15 + B; returns max |y|
static inline int32_t ln16_norm_c(const int16_t *x, int d, int32_t mh, int32_t R, int sar, const int16_t *W, const int16_t *B, int16_t *y) {
    int32_t mx = 0;
    for (int i = 0; i < d; i++) {
        int32_t z = vmul16(vsub16(vmul16(x[i], 16384, 15), mh), R, sar);
        int32_t v = vadd16(vmul16(z, W[i], 15), B[i]); y[i] = (int16_t)v;
        v = v == -32768 ? 0 : v < 0 ? -v : v; mx = v > mx ? v : mx;
    }
    return mx;
}
// GELU on int16 values at one scale (xs = x / 8 in 1.15 through Fs): x * sigmoid(u), u = 1.5958 x (1 + 0.044715 x^2),
// e^-|u| by the e^-v polynomial squared six times (v = |u| / 64), 1 / (1 + e) by a cubic
static const int16_t GELU_CI[4] = { 32720, -31028, 22148, -7490 };
static inline void gelu16_rows_c(const int16_t *x, int n, int32_t Fs, int sar_s, int16_t *y) {
    for (int i = 0; i < n; i++) {
        int32_t xs = vmul16(x[i], Fs, sar_s), x2 = vmul16(xs, xs, 15);
        int32_t t = vadd16(8192, vmul16(x2, 23446, 15)); t = vmul16(t, xs, 15); int32_t v = vmul16(t, 26146, 15);
        int32_t a = v < 0 ? -v : v;
        int32_t P = vmul16(ELU_CP[4], a, 15); P = vadd16(P, ELU_CP[3]); P = vmul16(P, a, 15); P = vadd16(P, ELU_CP[2]);
        P = vmul16(P, a, 15); P = vadd16(P, ELU_CP[1]); P = vmul16(P, a, 15); P = vadd16(P, ELU_CP[0]);
        int32_t E = P; for (int k = 0; k < 6; k++) E = vmul16(E, E, 15);
        int32_t S = vmul16(GELU_CI[3], E, 15); S = vadd16(S, GELU_CI[2]); S = vmul16(S, E, 15); S = vadd16(S, GELU_CI[1]); S = vmul16(S, E, 15); S = vadd16(S, GELU_CI[0]);
        if (v < 0) S = vsub16(32767, S);
        y[i] = (int16_t)vmul16(x[i], S, 15);
    }
}
// values -> int8: q = (v + h) * F >> sar (h: half an output step, for rounding)
static inline void quant16_c(const int16_t *x, int n, int32_t F, int sar, int32_t h, int8_t *q) {
    for (int i = 0; i < n; i++) q[i] = (int8_t)vmul16(vadd16(x[i], h), F, sar);
}
static inline void rope16_c(int16_t *x, const int16_t *c, const int16_t *s, int H) { // pairs within each head
    for (int hh = 0; hh < H; hh++)
        for (int i = 0; i < 32; i++) {
            int16_t *p = x + hh * HD + 2 * i; int32_t a = p[0], b = p[1];
            p[0] = (int16_t)vsub16(vmul16(a, c[i], 15), vmul16(b, s[i], 15));
            p[1] = (int16_t)vadd16(vmul16(a, s[i], 15), vmul16(b, c[i], 15));
        }
}
#ifdef ESP_PLATFORM
static int32_t epi_out_ra_pie(const int32_t *acc, int rows, int ldc, int c0, int c1, int sh1, int sarm, const int16_t *E, const int16_t *M, const int16_t *R, int16_t *y, int ys, int32_t Ms, int sar_s);
static void ln16_stats_pie(const int16_t *x, int d, int64_t *s, int64_t *ss);
static int32_t ln16_norm_pie(const int16_t *x, int d, int32_t mh, int32_t R, int sar, const int16_t *W, const int16_t *B, int16_t *y);
static void gelu16_rows_pie(const int16_t *x, int n, int32_t Fs, int sar_s, int16_t *y);
#define epi_out_ra epi_out_ra_pie
#define ln16_stats ln16_stats_pie
#define ln16_norm ln16_norm_pie
#define gelu16_rows gelu16_rows_pie
static void epi_out_r_pie(const int32_t *acc, int rows, int ldc, int c0, int c1, int sh1, int sarm, const int16_t *E, const int16_t *M, const int16_t *R, int16_t *y, int ys);
static void quant16_pie(const int16_t *x, int n, int32_t F, int sar, int32_t h, int8_t *q);
static int32_t max16_pie(const int16_t *x, int n);
static void rope16_pie(int16_t *x, const int16_t *c, const int16_t *s, int H);
static void softmax16_pie(const int32_t *acc, int nb, int sh, const int16_t *Mb, int sarm, const int *i0, const int *i1, const int16_t *mv, int8_t *P, int32_t *sum);
#define epi_out_r epi_out_r_pie
#define quant16 quant16_pie
#define rope16 rope16_pie
#define softmax16 softmax16_pie
#define max16v max16_pie
#else
#define epi_out_ra epi_out_ra_c
#define ln16_stats ln16_stats_c
#define ln16_norm ln16_norm_c
#define gelu16_rows gelu16_rows_c
#define epi_out_r epi_out_r_c
#define quant16 quant16_c
#define rope16 rope16_c
#define softmax16 softmax16_c
#define max16v max16
#endif
// the half step for quant16: (v + h) * F >> sar rounds v * F / 2^sar to the nearest
static int32_t quant_half(int32_t F, int sar) { return F > 0 ? (int32_t)(((int64_t)1 << sar) / (2 * F)) : 0; }
// A linear's epilogue plan from its weights alone: |acc_j| <= 127 sum_k |w_kj| bounds the accumulators,
// so sh1 (the narrowing), the per-channel E and M and sarm are fixed per layer, and only the output
// scale moves with the input rows' scale: sy = bs * xmax / 32639. The outputs then carry ~11 bits of the
// bound rather than 15 of the actual max, enough for what the transformer quantizes to int8 next.
typedef __typeof__(((phonon_t *)0)->mplan[0][0]) lplan_t;
static void lplan_init(lplan_t *p, const lin_t *L, const float *ls) { // ls: a layer scale per output folded into the channel factors
    int nb = L->np / 16; float bs = 0, smax = 0; int32_t gm = 0;
    float *scl = malloc(L->np * 4);
    for (int j = 0; j < L->n; j++) { scl[j] = fabsf(L->s[j] * (ls ? ls[j] : 1.f)); smax = scl[j] > smax ? scl[j] : smax; }
    for (int b = 0; b < nb; b++) for (int j = 0; j < 16; j++) {
        const int8_t *w = L->q + (size_t)b * L->kp * 16 + j; int32_t s = 0;
        for (int i = 0; i < L->kp; i++) { int v = w[i * 16]; s += v < 0 ? -v : v; }
        gm = s * 127 > gm ? s * 127 : gm;
        if (b * 16 + j < L->n) { float v = (float)s * 127.f * scl[b * 16 + j]; bs = v > bs ? v : bs; }
    }
    p->bs = bs > 0 ? bs : 1.f;
    eplan_t pl; epi_plan(&pl, gm, p->bs, 1.f); // sy = bs / 32639 at xmax = 1: the per-channel factors then scale with xmax exactly
    { float kmax = smax * (float)(1 << pl.sh1) / pl.sy; pl.sarm = 15; while (pl.sarm > 0 && kmax * (float)(1 << pl.sarm) > 32767.f) pl.sarm--; }
    p->sh1 = pl.sh1; p->sarm = pl.sarm;
    p->E = zb(L->np * 2); p->M = zb(L->np * 2); int16_t *B = malloc(L->np * 2);
    epi_cols(&pl, 1.f, scl, NULL, 0, L->n, p->E, p->M, B);
    for (int j = 0; j < L->n; j++) if (ls && ls[j] < 0) p->M[j] = (int16_t)-p->M[j];
    for (int j = L->n; j < L->np; j++) { p->E[j] = 0; p->M[j] = 0; }
    free(B); free(scl);
}
// the residual add: X += ls * (acc at xsc): L's static plan (ls folded) at the new scale that holds both
static void res_add16(phonon_t *ph, const int32_t *acc, int m, const lin_t *L, const lplan_t *p, st16_t *X, int part, int np) {
    float xmax = 0; for (int r = 0; r < m; r++) xmax = ph->xsc[r] > xmax ? ph->xsc[r] : xmax;
    float xr = X->seg[0].mx * X->seg[0].sc, bd = p->bs * xmax + xr, sy = bd > 0 ? bd / 32639.f : 1.f, rho = p->bs * xmax / 32639.f / sy;
    int16_t R[MAXM];
    for (int r = 0; r < m; r++) { float v = floorf(ph->xsc[r] / xmax * rho * 32768.f); R[r] = (int16_t)(v > 32767.f ? 32767 : v); }
    int32_t Ms; int sar_s; fx_mul(X->seg[0].mx > 0 ? X->seg[0].sc / sy : 0.f, &Ms, &sar_s);
    int a0, a1; split(L->np / 8, part, np, &a0, &a1); a0 *= 8; a1 *= 8;

    int32_t mx = epi_out_ra(acc, m, L->np, a0, a1, p->sh1, p->sarm, p->E, p->M, R, X->d, X->c, Ms, sar_s);
    ph->redi[part] = mx;
    ph_barrier(np);
    if (part == 0) { mx = 0; for (int q = 0; q < np; q++) mx = ph->redi[q] > mx ? ph->redi[q] : mx; seg_set(X, 0, X->rows, sy, mx); }
    ph_barrier(np);
}
// LayerNorm's static part: W_j = 32 w_j, B_j = b_j, both over yb = 32 max |w| + max |b| (|y| <= yb when |z| <= 32)
typedef __typeof__(((phonon_t *)0)->lnplan[0][0]) lnplan_t;
static void lnplan_init(lnplan_t *p, const float *w, const float *b, int d) {
    float wm = 0, bm = 0;
    for (int j = 0; j < d; j++) { float a = fabsf(w[j]); wm = a > wm ? a : wm; a = fabsf(b[j]); bm = a > bm ? a : bm; }
    p->yb = 32.f * wm + bm; if (p->yb <= 0) p->yb = 1.f;
    p->W = zb(d * 2); p->B = zb(d * 2);
    for (int j = 0; j < d; j++) {
        float a = 32.f * w[j] * 32767.f / p->yb, c = b[j] * 32767.f / p->yb;
        p->W[j] = (int16_t)(a > 32767.f ? 32767 : a < -32768.f ? -32768 : lrintf(a)); p->B[j] = (int16_t)(c > 32767.f ? 32767 : c < -32768.f ? -32768 : lrintf(c));
    }
}
// one row of X (scale sx) through the LayerNorm into the linear's int8 input q at scale *qs
static void ln16_row(phonon_t *ph, const int16_t *x, float sx, const lnplan_t *p, int8_t *q, float *qs) {
    int64_t s, ss; ln16_stats(x, MD, &s, &ss);
    float m = (float)s / MD, var = ((float)ss / MD - m * m) * sx * sx; var = var > 0 ? var : 0;
    float r = 1.f / sqrtf(var + 1e-5f);
    int32_t mh = (int32_t)lrintf(m) >> 1, R; int sar;
    fx_mul(r * sx * 2048.f, &R, &sar); // z = (x - m) r / 32 in 1.15 from (x >> 1) - mh
    int16_t y[MD] __attribute__((aligned(16))); int32_t mx = ln16_norm(x, MD, mh, R, sar, p->W, p->B, y); // on the stack: each core runs its own rows
    int32_t F; int sar2; fx_mul(mx > 0 ? 127.f / mx : 0.f, &F, &sar2);
    quant16(y, MD, F, sar2, quant_half(F, sar2), q);
    *qs = mx > 0 ? (float)mx * p->yb / (32767.f * 127.f) : 1.f;
}
// a float frame [16][128] as the int16 stream X at one scale
static void x16_from(phonon_t *ph, const float *x, st16_t *X, int part, int np) {
    int a, b; split(16, part, np, &a, &b);
    ph->red[part] = maxabs(x + a * MD, (b - a) * MD);
    ph_barrier(np);
    float mx = 0; for (int p = 0; p < np; p++) mx = ph->red[p] > mx ? ph->red[p] : mx;
    float sc = mx > 0 ? mx / 32639.f : 1.f, inv = 1.f / sc;
    for (int i = a * MD; i < b * MD; i++) X->d[i] = (int16_t)lrintf(x[i] * inv);
    if (part == 0) seg_set(X, 0, 16, sc, mx > 0 ? 32639 : 0);
    ph_barrier(np);
}
// the accumulators of L (m rows at ph->xsc) as int16 columns [c0, c1) of y by L's static plan; returns the scale
static float lin_epi16s(phonon_t *ph, const int32_t *acc, int m, const lin_t *L, const lplan_t *p, int c0, int c1, int16_t *y, int ys, int part, int np) {
    float xmax = 0; for (int r = 0; r < m; r++) xmax = ph->xsc[r] > xmax ? ph->xsc[r] : xmax;
    int16_t R[MAXM];
    for (int r = 0; r < m; r++) { float v = floorf(ph->xsc[r] / xmax * 32768.f); R[r] = (int16_t)(v > 32767.f ? 32767 : v); }
    int a0, a1; split((c1 - c0) / 8, part, np, &a0, &a1); a0 = c0 + a0 * 8; a1 = c0 + a1 * 8;
    epi_out_r(acc, m, L->np, a0, a1, p->sh1, p->sarm, p->E, p->M, R, y, ys);
    ph_barrier(np);
    return p->bs * xmax / 32639.f;
}
// the gemm of L over the int8 rows in ph->xq (stride kp) into ph->acc
// The transformer's weights on the GDMA tape (wstream.h): one tape per pass (one frame or a pair), each
// layer's in, out, ff1 and ff2 in chunks of whole output blocks, once per frame, in the order the
// layers run; the gemm takes each chunk from internal RAM while the next ones are copied.
#define MT_MAXT 640
static ws_chunk_t (*g_mtape)[MT_MAXT]; static wsm_t (*g_mmeta)[MT_MAXT]; static int g_mtape_n[2], g_mws_on, g_mws_cur = -1; // the tables in PSRAM
static int g_mti[2]; // next chunk, per core
static void mtape_build(phonon_t *ph) {
    g_mtape = ph_alloc_big(2 * sizeof *g_mtape); g_mmeta = ph_alloc_big(2 * sizeof *g_mmeta);
    for (int n = 1; n <= 2; n++) {
        int t = 0;
        for (int L = 0; L < MLN; L++) for (int f = 0; f < n; f++) {
            const lin_t *ls[4] = { &ph->mt[L].in, &ph->mt[L].out, &ph->mt[L].ff1, &ph->mt[L].ff2 };
            for (int k = 0; k < 4; k++) {
                const lin_t *Lk = ls[k]; size_t bb = lin_bbytes(Lk); int nb = Lk->np / 16, per = (int)(WS_SLOT / bb);
                for (int b0 = 0; b0 < nb; b0 += per) {
                    int b1 = b0 + per < nb ? b0 + per : nb;
                    if (t >= MT_MAXT) { printf("mimi tape: too many chunks\n"); abort(); }
                    g_mtape[n - 1][t].src = (const uint8_t *)Lk->q + (size_t)b0 * bb; g_mtape[n - 1][t].len = (uint32_t)((size_t)(b1 - b0) * bb);
                    g_mmeta[n - 1][t].L = Lk; g_mmeta[n - 1][t].b0 = b0; g_mmeta[n - 1][t].b1 = b1; t++;
                }
            }
        }
        g_mtape_n[n - 1] = t;
    }
}
static void mtape_begin(int n, int part, int np) { // at the start of a pass, before its first barrier
    if (!g_mws_on) return;
    if (part == 0) { g_mws_cur = n - 1; ws_begin(g_mtape[n - 1], g_mtape_n[n - 1]); }
    g_mti[part] = 0;
}
static void lin_gemm(phonon_t *ph, const lin_t *L, int m, int part, int np) {
    int t = g_mws_cur;
    if (g_mws_on && t >= 0 && g_mti[part] < g_mtape_n[t] && g_mmeta[t][g_mti[part]].L == L) {
        size_t bb = lin_bbytes(L);
        while (g_mti[part] < g_mtape_n[t] && g_mmeta[t][g_mti[part]].L == L) {
            int i = g_mti[part]++, b0 = g_mmeta[t][i].b0, b1 = g_mmeta[t][i].b1;
            const int8_t *w = (const int8_t *)ws_get(i); // each core waits and drops the slot's stale lines from its own L1
            qgemm2(ph->xq, NULL, L->kp, m, w, L->kp, b1 - b0, (int)bb, ph->acc + b0 * 16, NULL, L->np, part, np);
            ph_barrier(np);
            if (part == 0) ws_put(i);
        }
    } else qgemm2(ph->xq, NULL, L->kp, m, L->q, L->kp, L->np / 16, L->kp * 16, ph->acc, NULL, L->np, part, np);
    ph_barrier(np);
}
// one frame's k and v (int16 rows at ksc, vsc) into the cache: 16 positions fill one 16-slot block, so
// each head gets one scale per block for k and for v (the softmax then runs in fixed point)
static void kv_put16(phonon_t *ph, kv_t *c, int slot0, int pos0, const int16_t *kv16, int qs, int koff, int voff, float ksc, float vsc, int part, int np) {
    for (int h = part; h < c->H; h += np) {
        int32_t mk = 0, mv = 0;

        for (int r = 0; r < 16; r++) { int32_t a = max16v(kv16 + r * qs + koff + h * HD, HD), b = max16v(kv16 + r * qs + voff + h * HD, HD); mk = a > mk ? a : mk; mv = b > mv ? b : mv; }
        int32_t Fk, Fv; int sk, sv;
        fx_mul(mk > 0 ? 127.f / mk : 0.f, &Fk, &sk); fx_mul(mv > 0 ? 127.f / mv : 0.f, &Fv, &sv);
        float ks = mk > 0 ? mk * ksc / 127.f : 1.f, vs = mv > 0 ? mv * vsc / 127.f : 1.f;
        int8_t *kb = c->k + ((size_t)(h * (c->cap / 16) + slot0 / 16) * HD) * 16;
        int32_t hk = quant_half(Fk, sk), hv = quant_half(Fv, sv);
        for (int r = 0; r < 16; r++) {
            int slot = slot0 + r; int8_t q[HD] __attribute__((aligned(16)));
            c->pos[slot] = pos0 + r; c->ks[h * c->cap + slot] = ks; c->vs[h * c->cap + slot] = vs;
            quant16(kv16 + r * qs + koff + h * HD, HD, Fk, sk, hk, q);
            for (int d = 0; d < HD; d++) kb[d * 16 + r] = q[d];
            quant16(kv16 + r * qs + voff + h * HD, HD, Fv, sv, hv, q);
            for (int d = 0; d < HD; d += 16) memcpy(c->v + ((size_t)(h * 4 + d / 16) * c->cap + slot) * 16, q + d, 16);
        }
    }
    ph_barrier(np);
}
// one row's softmax over nk keys: scores (int32 q.k) -> probabilities P (int8), returning the sum of
// the weights (1.15 units) through *sum. Mb[b]: the block's score multiplier, SARm its shift (scores
// then in 1/16 logit units); i0/i1[b]: the block's valid lanes; mv[b]: the block's v scale over the largest
static inline void softmax16_c(const int32_t *acc, int nb, int sh, const int16_t *Mb, int sarm, const int *i0, const int *i1, const int16_t *mv, int8_t *P, int32_t *sum) {
    int16_t s[MCAP]; int32_t mx = -32768;
    for (int b = 0; b < nb; b++) for (int i = 0; i < 16; i++) {
        int j = b * 16 + i; int32_t v = i >= i0[b] && i < i1[b] ? vmul16(sat16i(acc[j] >> sh), Mb[b], sarm) : -32768;
        s[j] = (int16_t)v; mx = v > mx ? v : mx;
    }
    int32_t tot = 0;
    for (int b = 0; b < nb; b++) for (int i = 0; i < 16; i++) {
        int j = b * 16 + i;
        if (i0[b] >= i1[b]) { P[j] = 0; continue; } // no valid lane: nothing to weigh
        int32_t d = vsub16(mx, s[j]); d = d > 255 ? 255 : d;
        int32_t v = d * 128;
        int32_t Pp = vmul16(ELU_CP[4], v, 15); Pp = vadd16(Pp, ELU_CP[3]); Pp = vmul16(Pp, v, 15); Pp = vadd16(Pp, ELU_CP[2]);
        Pp = vmul16(Pp, v, 15); Pp = vadd16(Pp, ELU_CP[1]); Pp = vmul16(Pp, v, 15); Pp = vadd16(Pp, ELU_CP[0]);
        int32_t E = vmul16(Pp, Pp, 15); E = vmul16(E, E, 15); E = vmul16(E, E, 15); E = vmul16(E, E, 15);
        tot += E;
        int32_t e2 = vmul16(E, mv[b], 15);
        P[j] = (int8_t)vmul16(vadd16(e2, 129), 127, 15);
    }
    *sum = tot;
}
#ifdef ESP_PLATFORM
#include "mimi16_pie.h"
#endif
// attention of rows [0, m) of q16 (scale qsc, at ph->qoff) over the cache, the output quantized per
// row into ph->xq (both heads' halves at one scale per row, ph->xsc) for the out projection
static void attend16(phonon_t *ph, kv_t *c, const int16_t *q16, int qs, float qsc, int m, int nk, int window, int row0, int part, int np) {
    int nb = nk / 16;
    for (int h = part; h < c->H; h += np) { // the head's scratch is indexed by head: one core may run both
        int32_t *acc = ph->aacc[h];
        const float *ks = c->ks + h * c->cap, *vs = c->vs + h * c->cap;
        float sq[MAXM], sp[MAXM], vmax = 0;
        for (int r = 0; r < m; r++) { // q rows to int8 at their own scales
            const int16_t *qr = q16 + (size_t)r * qs + h * HD; int32_t mq = max16v(qr, HD), F; int sar;
            fx_mul(mq > 0 ? 127.f / mq : 0.f, &F, &sar); quant16(qr, HD, F, sar, quant_half(F, sar), ph->aq[h] + r * HD);
            sq[r] = mq > 0 ? mq * qsc / 127.f : 1.f;
        }
        qgemm_rng(ph->aq[h], HD, c->k + (size_t)h * (c->cap / 16) * HD * 16, HD, HD * 16, 0, m, 0, nb, acc, nk);
        int16_t Mv[MCAP / 16], Mb[MCAP / 16]; int i0[MCAP / 16], i1[MCAP / 16];
        for (int b = 0; b < nb; b++) vmax = vs[b * 16] > vmax ? vs[b * 16] : vmax;
        for (int b = 0; b < nb; b++) { float v = floorf(vs[b * 16] / vmax * 32768.f); Mv[b] = (int16_t)(v > 32638.f ? 32638 : v); } // <= 32638: the rounding add in the P never saturates
        for (int r = 0; r < m; r++) {
            const int32_t *ar = acc + r * nk;
            int qp = ph->qpos[ph->qoff + r], lo = window >= 0 && qp - window > 0 ? qp - window : 0;
            float kmax = 0;
            for (int b = 0; b < nb; b++) { // the valid slots of each block (a frame's 16 consecutive positions), and the largest k scale among them
                int p0 = c->pos[b * 16], x0 = lo - p0, x1 = qp - p0 + 1;
                i0[b] = p0 < 0 ? 16 : x0 < 0 ? 0 : x0 > 16 ? 16 : x0;
                i1[b] = p0 < 0 ? 16 : x1 < 0 ? 0 : x1 > 16 ? 16 : x1;
                if (i1[b] < i0[b]) i1[b] = i0[b];
                if (i1[b] > i0[b]) kmax = ks[b * 16] > kmax ? ks[b * 16] : kmax;
            }
            const int sh = 5; // |q . k| < 127 * 127 * 64 < 2^20: the scores fit 15 bits after this shift
            float f = 2.f * sq[r] * (float)(1 << sh), km = kmax * f; // scores in 1/16 logit units: 16 * acc * sq * ks / 8
            int sarm = 15; while (sarm > 0 && km * (float)(1 << sarm) > 32767.f) sarm--;
            { float fs = f * (float)(1 << sarm); for (int b = 0; b < nb; b++) { float v = ks[b * 16] * fs; Mb[b] = (int16_t)(v > 32767.f ? 32767 : (int)v); } }
            int32_t sum;
            softmax16(ar, nb, sh, Mb, sarm, i0, i1, Mv, ph->aP[h] + r * nk, &sum);
            sp[r] = sum > 0 ? 32768.f * vmax / (127.f * (float)sum) : 0.f;
        }
        qgemm_rng(ph->aP[h], nk, c->v + (size_t)h * 4 * c->cap * 16, nk, c->cap * 16, 0, m, 0, 4, acc, HD);
        for (int r = 0; r < m; r++) { // this head's largest output per row, for the row's int8 scale
            int32_t ma = 0; for (int d = 0; d < HD; d++) { int32_t v = acc[r * HD + d]; v = v < 0 ? -v : v; ma = v > ma ? v : ma; }
            ph->attm[h][r] = ma * sp[r]; ph->attsp[h][r] = sp[r]; ph->attma[h][r] = ma;
        }
    }
    ph_barrier(np);
    for (int h = part; h < c->H; h += np) {
        int32_t *acc = ph->aacc[h];
        for (int r = 0; r < m; r++) {
            float mr = 0; for (int hh = 0; hh < c->H; hh++) mr = ph->attm[hh][r] > mr ? ph->attm[hh][r] : mr;
            float xs = mr > 0 ? mr / 127.f : 1.f; ph->xsc[row0 + r] = xs; // rows of the frame (qoff counts positions within the pair)
            int32_t ma = ph->attma[h][r], sh = 0; while ((ma >> sh) > 32767) sh++;
            int32_t F; int sar; fx_mul(ph->attsp[h][r] / xs * (float)(1 << sh), &F, &sar);
            int16_t t[HD] __attribute__((aligned(16))); for (int d = 0; d < HD; d++) t[d] = (int16_t)sat16i(acc[r * HD + d] >> sh);
            quant16(t, HD, F, sar, quant_half(F, sar), ph->xq + (size_t)(row0 + r) * MD + h * HD);
        }
    }
    ph_barrier(np);
}
static void mimi_layer16(phonon_t *ph, int L, st16_t *X, int pos0, int ro, int part, int np) {
    const int m = 16;
    int a, b; split(m, part, np, &a, &b);
    __typeof__(ph->mt[0]) *l = &ph->mt[L];
    for (int r = a; r < b; r++) ln16_row(ph, X->d + r * MD, X->seg[0].sc, &ph->lnplan[L][0], ph->xq + r * MD, &ph->xsc[r]);
    ph_barrier(np);
    lin_gemm(ph, &l->in, m, part, np);
    int16_t *qkv = (int16_t *)ph->qkv; // [16][3 * MD] int16 in the float buffer's space
    float qsc = lin_epi16s(ph, ph->acc, m, &l->in, &ph->mplan[L][0], 0, 3 * MD, qkv, 3 * MD, part, np), ksc = qsc, vsc = qsc; // one scale for q, k and v
    for (int r = a; r < b; r++) { rope16(qkv + r * 3 * MD, ph->rope_c16[ro + r], ph->rope_s16[ro + r], MH); rope16(qkv + r * 3 * MD + MD, ph->rope_c16[ro + r], ph->rope_s16[ro + r], MH); }
    ph_barrier(np);
    kv_put16(ph, &l->kv, pos0 % MCAP, pos0, qkv, 3 * MD, MD, 2 * MD, ksc, vsc, part, np);
    if (part == 0) ph->qoff = ro;
    ph_barrier(np);
    attend16(ph, &l->kv, qkv, 3 * MD, qsc, 8, MCAP, MWIN, 0, part, np);
    if (part == 0) ph->qoff = ro + 8;
    ph_barrier(np);
    attend16(ph, &l->kv, qkv + 8 * 3 * MD, 3 * MD, qsc, 8, MCAP, MWIN, 8, part, np);
    if (part == 0) ph->qoff = ro;
    ph_barrier(np);
    lin_gemm(ph, &l->out, m, part, np);
    res_add16(ph, ph->acc, m, &l->out, &ph->mplan[L][2], X, part, np);
    for (int r = a; r < b; r++) ln16_row(ph, X->d + r * MD, X->seg[0].sc, &ph->lnplan[L][1], ph->xq + r * MD, &ph->xsc[r]);
    ph_barrier(np);
    lin_gemm(ph, &l->ff1, m, part, np);
    int16_t *ff = (int16_t *)ph->ff;
    float fsc = lin_epi16s(ph, ph->acc, m, &l->ff1, &ph->mplan[L][1], 0, MFF, ff, MFF, part, np);
    { // GELU in place, then to int8 at the output's exact max, straight into ff2's input
        int i0, i1; split(m * MFF / 16, part, np, &i0, &i1); i0 *= 16; i1 *= 16;
        int32_t Fs; int sar_s; fx_mul(fsc * 4096.f, &Fs, &sar_s); // x / 8 in 1.15
        gelu16_rows(ff + i0, i1 - i0, Fs, sar_s, ff + i0);
        ph->redi[part] = max16v(ff + i0, i1 - i0);
        ph_barrier(np);
        int32_t mx = 0; for (int p = 0; p < np; p++) mx = ph->redi[p] > mx ? ph->redi[p] : mx;
        int32_t F; int sar; fx_mul(mx > 0 ? 127.f / mx : 0.f, &F, &sar);
        quant16(ff + i0, i1 - i0, F, sar, quant_half(F, sar), ph->xq + i0);
        if (part == 0) for (int r = 0; r < m; r++) ph->xsc[r] = mx > 0 ? (float)mx * fsc / 127.f : 1.f;
        ph_barrier(np);
    }
    lin_gemm(ph, &l->ff2, m, part, np);
    res_add16(ph, ph->acc, m, &l->ff2, &ph->mplan[L][3], X, part, np);
}
// the transformer's static plans, once, before any core runs a layer
static void mimi16_init(phonon_t *ph) {
    for (int i = 0; i < MLN; i++) {
        lplan_init(&ph->mplan[i][0], &ph->mt[i].in, NULL); lplan_init(&ph->mplan[i][1], &ph->mt[i].ff1, NULL);
        lplan_init(&ph->mplan[i][2], &ph->mt[i].out, ph->mt[i].ls1); lplan_init(&ph->mplan[i][3], &ph->mt[i].ff2, ph->mt[i].ls2);
        lnplan_init(&ph->lnplan[i][0], ph->mt[i].n1w, ph->mt[i].n1b, MD); lnplan_init(&ph->lnplan[i][1], ph->mt[i].n2w, ph->mt[i].n2b, MD);
    }
}
// n (1 or 2) frames as int16 streams, layer by layer
static void mimi_tr16(phonon_t *ph, st16_t **X, int n, int part, int np) {
    use_set(ph, 0);
    rope_tables(ph, ph->mimi_pos, 16 * n, part);
    mtape_begin(n, part, np);
    ph_barrier(np);
    for (int L = 0; L < MLN; L++) for (int f = 0; f < n; f++) mimi_layer16(ph, L, X[f], ph->mimi_pos + 16 * f, 16 * f, part, np);
    if (part == 0 && g_mws_on && g_mti[0] != g_mtape_n[n - 1]) { printf("mimi tape: used %d of %d chunks\n", g_mti[0], g_mtape_n[n - 1]); abort(); }
    if (part == 0) { ph->mimi_pos += 16 * n; ph->qoff = 0; g_mws_cur = -1; }
    ph_barrier(np);
}
