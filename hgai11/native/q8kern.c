/* Int8 weight x float32 activation kernels for the HGAI v11 numpy runtime.
 *
 * Weights stay int8 in memory ([out, in] row-major, one float32 scale per
 * output row). No full-weight fp32 copy is ever made: each row is widened
 * in registers. Built on the target at install time (cc -O3 -shared); the
 * runtime falls back to numpy when no compiler or no library is present.
 *
 *   y[t, o] = s[o] * sum_i W[o, i] * x[t, i]        (t < T)
 */
#include <stdint.h>

/* Benchmark metadata from the loaded binary, including compiler fallbacks. */
int hgai_neon(void) {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    return 1;
#else
    return 0;
#endif
}

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
static float dot_q8(const int8_t *w, const float *x, int n) {
    float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f), a2 = vdupq_n_f32(0.f), a3 = vdupq_n_f32(0.f);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        int8x16_t q = vld1q_s8(w + i);
        int16x8_t lo = vmovl_s8(vget_low_s8(q)), hi = vmovl_s8(vget_high_s8(q));
        a0 = vmlaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vld1q_f32(x + i));
        a1 = vmlaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vld1q_f32(x + i + 4));
        a2 = vmlaq_f32(a2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vld1q_f32(x + i + 8));
        a3 = vmlaq_f32(a3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vld1q_f32(x + i + 12));
    }
    float32x4_t a = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
    float r = vgetq_lane_f32(a, 0) + vgetq_lane_f32(a, 1) + vgetq_lane_f32(a, 2) + vgetq_lane_f32(a, 3);
    for (; i < n; i++) r += (float)w[i] * x[i];
    return r;
}
#else
static float dot_q8(const int8_t *w, const float *x, int n) {
    float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int i = 0;
    for (; i + 8 <= n; i += 8)
        for (int j = 0; j < 8; j++) a[j] += (float)w[i + j] * x[i + j];
    float r = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    for (; i < n; i++) r += (float)w[i] * x[i];
    return r;
}
#endif

int q8_version(void) { return 1; }

/* x: [T, in], y: [T, out]. Rows of W are reused across all T tokens. */
void q8_matmul(const int8_t *W, const float *s, const float *x, float *y, int T, int out, int in) {
    for (int o = 0; o < out; o++) {
        const int8_t *w = W + (long)o * in;
        float so = s[o];
        for (int t = 0; t < T; t++) y[(long)t * out + o] = so * dot_q8(w, x + (long)t * in, in);
    }
}

/* Embedding rows for token ids, dequantized: out[t, :] = W[ids[t], :] * s[ids[t]]. */
void q8_rows(const int8_t *W, const float *s, const int64_t *ids, float *out, int T, int in) {
    for (int t = 0; t < T; t++) {
        const int8_t *w = W + ids[t] * (long)in;
        float so = s[ids[t]];
        for (int i = 0; i < in; i++) out[(long)t * in + i] = so * (float)w[i];
    }
}

/* Prompt processing (T > 1): each block of 4 weight rows is widened to float once and
 * reused for every token, so the int8->float conversion is paid once per request instead
 * of once per token, and every activation value loaded is used by 4 rows. Rows are
 * widened into a caller-provided buffer (4 * in floats): no allocation here. */
static void widen(const int8_t *w, float *f, int n) {
    for (int i = 0; i < n; i++) f[i] = (float)w[i];
}

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
static void dot4(const float *r0, const float *r1, const float *r2, const float *r3, const float *x, int n, float *o) {
    float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f), a2 = vdupq_n_f32(0.f), a3 = vdupq_n_f32(0.f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t xv = vld1q_f32(x + i);
        a0 = vmlaq_f32(a0, vld1q_f32(r0 + i), xv);
        a1 = vmlaq_f32(a1, vld1q_f32(r1 + i), xv);
        a2 = vmlaq_f32(a2, vld1q_f32(r2 + i), xv);
        a3 = vmlaq_f32(a3, vld1q_f32(r3 + i), xv);
    }
    float s[4];
    float32x4_t v[4] = {a0, a1, a2, a3};
    for (int k = 0; k < 4; k++)
        s[k] = vgetq_lane_f32(v[k], 0) + vgetq_lane_f32(v[k], 1) + vgetq_lane_f32(v[k], 2) + vgetq_lane_f32(v[k], 3);
    for (; i < n; i++) { s[0] += r0[i] * x[i]; s[1] += r1[i] * x[i]; s[2] += r2[i] * x[i]; s[3] += r3[i] * x[i]; }
    o[0] = s[0]; o[1] = s[1]; o[2] = s[2]; o[3] = s[3];
}
#else
static void dot4(const float *r0, const float *r1, const float *r2, const float *r3, const float *x, int n, float *o) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < n; i++) { float xv = x[i]; s0 += r0[i] * xv; s1 += r1[i] * xv; s2 += r2[i] * xv; s3 += r3[i] * xv; }
    o[0] = s0; o[1] = s1; o[2] = s2; o[3] = s3;
}
#endif

/* 4 widened rows x 2 tokens: every row value loaded is used twice and every activation
 * value four times (8 accumulators), which halves the loads per multiply-add of dot4. */
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
static void dot4x2(const float *r0, const float *r1, const float *r2, const float *r3,
                   const float *x0, const float *x1, int n, float *o0, float *o1) {
    float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t u = vld1q_f32(x0 + i), v = vld1q_f32(x1 + i);
        float32x4_t w0 = vld1q_f32(r0 + i), w1 = vld1q_f32(r1 + i), w2 = vld1q_f32(r2 + i), w3 = vld1q_f32(r3 + i);
        a0 = vmlaq_f32(a0, w0, u); a1 = vmlaq_f32(a1, w1, u); a2 = vmlaq_f32(a2, w2, u); a3 = vmlaq_f32(a3, w3, u);
        b0 = vmlaq_f32(b0, w0, v); b1 = vmlaq_f32(b1, w1, v); b2 = vmlaq_f32(b2, w2, v); b3 = vmlaq_f32(b3, w3, v);
    }
    float32x4_t va[4] = {a0, a1, a2, a3}, vb[4] = {b0, b1, b2, b3};
    for (int k = 0; k < 4; k++) {
        o0[k] = vgetq_lane_f32(va[k], 0) + vgetq_lane_f32(va[k], 1) + vgetq_lane_f32(va[k], 2) + vgetq_lane_f32(va[k], 3);
        o1[k] = vgetq_lane_f32(vb[k], 0) + vgetq_lane_f32(vb[k], 1) + vgetq_lane_f32(vb[k], 2) + vgetq_lane_f32(vb[k], 3);
    }
    const float *r[4] = {r0, r1, r2, r3};
    for (; i < n; i++)
        for (int k = 0; k < 4; k++) { o0[k] += r[k][i] * x0[i]; o1[k] += r[k][i] * x1[i]; }
}
#else
static void dot4x2(const float *r0, const float *r1, const float *r2, const float *r3,
                   const float *x0, const float *x1, int n, float *o0, float *o1) {
    dot4(r0, r1, r2, r3, x0, n, o0);
    dot4(r0, r1, r2, r3, x1, n, o1);
}
#endif

/* The 4 widened rows at buf against all T tokens; sc: 4 row scales, or NULL (already applied). */
static void rows4_apply(const float *buf, const float *sc, const float *x, float *y, int T, int out, int in, int o) {
    const float *r0 = buf, *r1 = buf + in, *r2 = buf + 2 * in, *r3 = buf + 3 * in;
    int t = 0;
    for (; t + 2 <= T; t += 2) {
        float d0[4], d1[4];
        dot4x2(r0, r1, r2, r3, x + (long)t * in, x + (long)(t + 1) * in, in, d0, d1);
        float *y0 = y + (long)t * out + o, *y1 = y0 + out;
        for (int k = 0; k < 4; k++) { y0[k] = sc ? sc[k] * d0[k] : d0[k]; y1[k] = sc ? sc[k] * d1[k] : d1[k]; }
    }
    for (; t < T; t++) {
        float d[4];
        dot4(r0, r1, r2, r3, x + (long)t * in, in, d);
        float *yt = y + (long)t * out + o;
        for (int k = 0; k < 4; k++) yt[k] = sc ? sc[k] * d[k] : d[k];
    }
}

/* Output rows o0..o1 (o0 a multiple of 4): the unit of work of one prefill thread. */
static void q8_rows4_range(const int8_t *W, const float *s, const float *x, float *y, int T, int out, int in,
                           float *buf, int o0, int o1) {
    int o = o0;
    for (; o + 4 <= o1; o += 4) {
        for (int k = 0; k < 4; k++) widen(W + (long)(o + k) * in, buf + (long)k * in, in);
        rows4_apply(buf, s + o, x, y, T, out, in, o);
    }
    for (; o < o1; o++)
        for (int t = 0; t < T; t++) y[(long)t * out + o] = s[o] * dot_q8(W + (long)o * in, x + (long)t * in, in);
}

void q8_matmul_rows4(const int8_t *W, const float *s, const float *x, float *y, int T, int out, int in, float *buf) {
    q8_rows4_range(W, s, x, y, T, out, in, buf, 0, out);
}

int q8_version2(void) { return 2; }

/* ---------------------------------------------------------------- int4 (group-wise)
 * W4: [out, in/2] bytes; byte j of a row holds weights 2j (low nibble) and 2j+1
 * (high nibble), stored as value + 8 (symmetric range -7..7). g: [out, in/gs]
 * float32 scales, one per group of gs consecutive weights of a row (gs % 16 == 0).
 *   y[t, o] = sum_k g[o, k] * sum_{i in group k} W[o, i] * x[t, i]
 * Half the bytes of int8 per weight: decode on the Pi is memory bound. */
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
static float dot_q4_group(const uint8_t *w, const float *x, int gs) {
    float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f), a2 = vdupq_n_f32(0.f), a3 = vdupq_n_f32(0.f);
    const int8x8_t eight = vdup_n_s8(8);
    const uint8x8_t mask = vdup_n_u8(15);
    for (int i = 0; i < gs; i += 16) {
        uint8x8_t b = vld1_u8(w + i / 2);
        int8x8_t lo = vsub_s8(vreinterpret_s8_u8(vand_u8(b, mask)), eight);
        int8x8_t hi = vsub_s8(vreinterpret_s8_u8(vshr_n_u8(b, 4)), eight);
        int8x8x2_t z = vzip_s8(lo, hi);                 /* w[i..i+7], w[i+8..i+15] in order */
        int16x8_t p = vmovl_s8(z.val[0]), q = vmovl_s8(z.val[1]);
        a0 = vmlaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(p))), vld1q_f32(x + i));
        a1 = vmlaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(p))), vld1q_f32(x + i + 4));
        a2 = vmlaq_f32(a2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q))), vld1q_f32(x + i + 8));
        a3 = vmlaq_f32(a3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q))), vld1q_f32(x + i + 12));
    }
    float32x4_t a = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
    return vgetq_lane_f32(a, 0) + vgetq_lane_f32(a, 1) + vgetq_lane_f32(a, 2) + vgetq_lane_f32(a, 3);
}
#else
/* Unpack the group to int8 first (a tight byte loop), then the same vectorizable
 * float loop as dot_q8: the compiler turns both into SIMD on x86. */
static float dot_q4_group(const uint8_t *w, const float *x, int gs) {
    int8_t t[256];
    float r = 0.f;
    for (int base = 0; base < gs; base += 256) {
        int n = gs - base < 256 ? gs - base : 256;
        for (int j = 0; j < n / 2; j++) {
            uint8_t b = w[(base >> 1) + j];
            t[2 * j] = (int8_t)((b & 15) - 8);
            t[2 * j + 1] = (int8_t)((b >> 4) - 8);
        }
        r += dot_q8(t, x + base, n);
    }
    return r;
}
#endif

static float dot_q4(const uint8_t *w, const float *g, const float *x, int in, int gs) {
    float r = 0.f;
    for (int k = 0, i = 0; i < in; k++, i += gs) r += g[k] * dot_q4_group(w + i / 2, x + i, gs);
    return r;
}

void q4_matmul(const uint8_t *W, const float *g, const float *x, float *y, int T, int out, int in, int gs) {
    int ng = in / gs;
    for (int o = 0; o < out; o++) {
        const uint8_t *w = W + (long)o * (in / 2);
        const float *go = g + (long)o * ng;
        for (int t = 0; t < T; t++) y[(long)t * out + o] = dot_q4(w, go, x + (long)t * in, in, gs);
    }
}

/* Prompt processing: rows dequantized (scales applied) into buf once, reused for all T. */
static void widen_q4(const uint8_t *w, const float *g, float *f, int in, int gs) {
    for (int k = 0, i0 = 0; i0 < in; k++, i0 += gs) {
        float s = g[k];
        const uint8_t *wb = w + i0 / 2;
        float *fb = f + i0;
        for (int j = 0; j < gs / 2; j++) {
            uint8_t b = wb[j];
            fb[2 * j] = s * (float)((int)(b & 15) - 8);
            fb[2 * j + 1] = s * (float)((int)(b >> 4) - 8);
        }
    }
}

static void q4_rows4_range(const uint8_t *W, const float *g, const float *x, float *y, int T, int out, int in, int gs,
                           float *buf, int o0, int o1) {
    int ng = in / gs, o = o0;
    long rb = in / 2;
    for (; o + 4 <= o1; o += 4) {
        for (int k = 0; k < 4; k++) widen_q4(W + (long)(o + k) * rb, g + (long)(o + k) * ng, buf + (long)k * in, in, gs);
        rows4_apply(buf, 0, x, y, T, out, in, o);
    }
    for (; o < o1; o++)
        for (int t = 0; t < T; t++) y[(long)t * out + o] = dot_q4(W + o * rb, g + (long)o * ng, x + (long)t * in, in, gs);
}

void q4_matmul_rows4(const uint8_t *W, const float *g, const float *x, float *y, int T, int out, int in, int gs, float *buf) {
    q4_rows4_range(W, g, x, y, T, out, in, gs, buf, 0, out);
}

/* Whole matrix to float32 (scales applied) into a caller buffer: prompt processing then
 * uses BLAS on the buffer. Same layout as the numpy dequantization. */
void q4_dequant(const uint8_t *W, const float *g, float *out, int rows, int in, int gs) {
    int ng = in / gs;
    for (int o = 0; o < rows; o++) widen_q4(W + (long)o * (in / 2), g + (long)o * ng, out + (long)o * in, in, gs);
}

int q4_version(void) { return 2; }

/* ---------------------------------------------------------------- int8 activations (optional)
 * Decode with the activation vector quantized to int8 per block of 32 (one float scale per
 * block, max|x|/127), so each weight is used in an integer multiply-accumulate instead of
 * being converted to float: on a Cortex-A53 vmull_s8/vpadal do 16 products where the float
 * path does 4. Not bit-identical to the float kernels (activation rounding); measured with
 * scripts/quant_study.py against FP32 before anyone turns it on (HGAI_ACT_Q8=1).
 * Weights are in -127..127 and activations in -127..127, so two int8 products fit int16. */
#define QA 32
void act_quant(const float *x, int8_t *q, float *d, int n) {
    for (int k = 0; k * QA < n; k++) {
        const float *xb = x + k * QA;
        float m = 0.f;
        for (int i = 0; i < QA; i++) { float a = xb[i] < 0 ? -xb[i] : xb[i]; if (a > m) m = a; }
        float sc = m / 127.f, inv = m > 0.f ? 127.f / m : 0.f;
        d[k] = sc;
        for (int i = 0; i < QA; i++) {
            float v = xb[i] * inv;
            int r = (int)(v < 0 ? v - 0.5f : v + 0.5f);
            q[k * QA + i] = (int8_t)(r > 127 ? 127 : (r < -127 ? -127 : r));
        }
    }
}

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
static inline int32x4_t idot32(int8x16_t a0, int8x16_t a1, const int8_t *b) {
    int8x16_t b0 = vld1q_s8(b), b1 = vld1q_s8(b + 16);
    int16x8_t p = vmull_s8(vget_low_s8(a0), vget_low_s8(b0));
    p = vmlal_s8(p, vget_high_s8(a0), vget_high_s8(b0));
    int16x8_t q = vmull_s8(vget_low_s8(a1), vget_low_s8(b1));
    q = vmlal_s8(q, vget_high_s8(a1), vget_high_s8(b1));
    return vpadalq_s16(vpaddlq_s16(p), q);
}
static inline float hsum(float32x4_t a) {
    return vgetq_lane_f32(a, 0) + vgetq_lane_f32(a, 1) + vgetq_lane_f32(a, 2) + vgetq_lane_f32(a, 3);
}
/* One accumulator per row, blocks in order: the single-row and the 4-row kernels below give
 * bit-identical results, so how rows are split between threads never changes a number. */
static float dot_q8a(const int8_t *w, const int8_t *xq, const float *xd, int n) {
    float32x4_t acc = vdupq_n_f32(0.f);
    for (int k = 0; k < n / QA; k++)
        acc = vmlaq_n_f32(acc, vcvtq_f32_s32(idot32(vld1q_s8(xq + k * QA), vld1q_s8(xq + k * QA + 16), w + k * QA)), xd[k]);
    return hsum(acc);
}
/* Cortex-A53 (in-order, one 64-bit load per cycle): four output rows per pass. The activation
 * block is loaded once into registers for four rows, and the four accumulation chains are
 * independent, so the in-order pipeline is not stalled on one chain. */
static void dot4_q8a(const int8_t *w0, const int8_t *w1, const int8_t *w2, const int8_t *w3,
                     const int8_t *xq, const float *xd, int n, float *o) {
    float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0, a2 = a0, a3 = a0;
    for (int k = 0; k < n / QA; k++) {
        int8x16_t x0 = vld1q_s8(xq + k * QA), x1 = vld1q_s8(xq + k * QA + 16);
        float d = xd[k];
        a0 = vmlaq_n_f32(a0, vcvtq_f32_s32(idot32(x0, x1, w0 + k * QA)), d);
        a1 = vmlaq_n_f32(a1, vcvtq_f32_s32(idot32(x0, x1, w1 + k * QA)), d);
        a2 = vmlaq_n_f32(a2, vcvtq_f32_s32(idot32(x0, x1, w2 + k * QA)), d);
        a3 = vmlaq_n_f32(a3, vcvtq_f32_s32(idot32(x0, x1, w3 + k * QA)), d);
    }
    o[0] = hsum(a0); o[1] = hsum(a1); o[2] = hsum(a2); o[3] = hsum(a3);
}
static inline int8x16x2_t unpack32(const uint8_t *w) {
    uint8x16_t b = vld1q_u8(w);
    int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b, vdupq_n_u8(15))), vdupq_n_s8(8));
    int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b, 4)), vdupq_n_s8(8));
    return vzipq_s8(lo, hi);
}
static void dot4_q4a(const uint8_t *const *w, const float *const *g, const int8_t *xq, const float *xd, int n, float *o) {
    float32x4_t a[4] = {vdupq_n_f32(0.f), vdupq_n_f32(0.f), vdupq_n_f32(0.f), vdupq_n_f32(0.f)};
    for (int k = 0; k < n / QA; k++) {
        const int8_t *xb = xq + k * QA;
        for (int r = 0; r < 4; r++) {
            int8x16x2_t z = unpack32(w[r] + k * (QA / 2));
            a[r] = vmlaq_n_f32(a[r], vcvtq_f32_s32(idot32(z.val[0], z.val[1], xb)), g[r][k] * xd[k]);
        }
    }
    for (int r = 0; r < 4; r++) o[r] = hsum(a[r]);
}
static float dot_q4a(const uint8_t *w, const float *g, const int8_t *xq, const float *xd, int n) {
    float32x4_t acc = vdupq_n_f32(0.f);
    for (int k = 0; k < n / QA; k++) {
        int8x16x2_t z = unpack32(w + k * (QA / 2));
        acc = vmlaq_n_f32(acc, vcvtq_f32_s32(idot32(z.val[0], z.val[1], xq + k * QA)), g[k] * xd[k]);
    }
    return hsum(acc);
}
#else
static float dot_q8a(const int8_t *w, const int8_t *xq, const float *xd, int n) {
    float r = 0.f;
    for (int k = 0; k < n / QA; k++) {
        int32_t a = 0;
        for (int i = 0; i < QA; i++) a += (int32_t)w[k * QA + i] * xq[k * QA + i];
        r += xd[k] * (float)a;
    }
    return r;
}
static float dot_q4a(const uint8_t *w, const float *g, const int8_t *xq, const float *xd, int n) {
    float r = 0.f;
    for (int k = 0; k < n / QA; k++) {
        const uint8_t *wb = w + k * (QA / 2);
        const int8_t *xb = xq + k * QA;
        int32_t a = 0;
        for (int j = 0; j < QA / 2; j++)
            a += ((int32_t)(wb[j] & 15) - 8) * xb[2 * j] + ((int32_t)(wb[j] >> 4) - 8) * xb[2 * j + 1];
        r += g[k] * xd[k] * (float)a;
    }
    return r;
}
static void dot4_q8a(const int8_t *w0, const int8_t *w1, const int8_t *w2, const int8_t *w3,
                     const int8_t *xq, const float *xd, int n, float *o) {
    o[0] = dot_q8a(w0, xq, xd, n); o[1] = dot_q8a(w1, xq, xd, n);
    o[2] = dot_q8a(w2, xq, xd, n); o[3] = dot_q8a(w3, xq, xd, n);
}
static void dot4_q4a(const uint8_t *const *w, const float *const *g, const int8_t *xq, const float *xd, int n, float *o) {
    for (int r = 0; r < 4; r++) o[r] = dot_q4a(w[r], g[r], xq, xd, n);
}
#endif

/* Rows o0..o1 of one token (integer decode), four rows at a time. */
static void q8a_rows(const int8_t *W, const float *s, const int8_t *xq, const float *xd, float *y, int o0, int o1, int in) {
    int o = o0;
    for (; o + 4 <= o1; o += 4) {
        float d[4];
        dot4_q8a(W + (long)o * in, W + (long)(o + 1) * in, W + (long)(o + 2) * in, W + (long)(o + 3) * in, xq, xd, in, d);
        y[o] = s[o] * d[0]; y[o + 1] = s[o + 1] * d[1]; y[o + 2] = s[o + 2] * d[2]; y[o + 3] = s[o + 3] * d[3];
    }
    for (; o < o1; o++) y[o] = s[o] * dot_q8a(W + (long)o * in, xq, xd, in);
}
static void q4a_rows(const uint8_t *W, const float *g, const int8_t *xq, const float *xd, float *y, int o0, int o1, int in) {
    int o = o0, nb = in / QA;
    for (; o + 4 <= o1; o += 4) {
        const uint8_t *w[4]; const float *gg[4];
        for (int r = 0; r < 4; r++) { w[r] = W + (long)(o + r) * (in / 2); gg[r] = g + (long)(o + r) * nb; }
        dot4_q4a(w, gg, xq, xd, in, y + o);
    }
    for (; o < o1; o++) y[o] = dot_q4a(W + (long)o * (in / 2), g + (long)o * nb, xq, xd, in);
}

/* xq: [T, in] int8, xd: [T, in/32] from act_quant. in % 32 == 0; int4 needs gs == 32. */
void q8a_matmul(const int8_t *W, const float *s, const int8_t *xq, const float *xd, float *y, int T, int out, int in) {
    if (T == 1) { q8a_rows(W, s, xq, xd, y, 0, out, in); return; }
    for (int o = 0; o < out; o++)
        for (int t = 0; t < T; t++)
            y[(long)t * out + o] = s[o] * dot_q8a(W + (long)o * in, xq + (long)t * in, xd + (long)t * (in / QA), in);
}
void q4a_matmul(const uint8_t *W, const float *g, const int8_t *xq, const float *xd, float *y, int T, int out, int in) {
    if (T == 1) { q4a_rows(W, g, xq, xd, y, 0, out, in); return; }
    for (int o = 0; o < out; o++)
        for (int t = 0; t < T; t++)
            y[(long)t * out + o] = dot_q4a(W + (long)o * (in / 2), g + (long)o * (in / QA), xq + (long)t * in,
                                           xd + (long)t * (in / QA), in);
}
int act_version(void) { return 2; }

/* ---------------------------------------------------------------- multi-threaded decode
 * Output rows are split across a small persistent worker pool (created once, reused for
 * every matmul: no thread creation per token). Each thread computes whole rows, so the
 * result is bit-identical to the single-threaded kernels. Used for decode (T small), where
 * one Cortex-A53 core cannot use the memory bandwidth on its own. */
#include <pthread.h>

typedef struct {
    int kind;                 /* 8: int8 rows, 4: int4 rows */
    const void *W; const float *s; const float *x; float *y;
    int T, out, in, gs;
    const int8_t *xq; const float *xd;   /* kinds 18/14: activations quantized per block of 32 */
} mm_job;

static struct {
    pthread_mutex_t mu; pthread_cond_t go, done;
    pthread_t th[16];
    int n;                    /* workers (excluding the caller) */
    long gen;                 /* job generation */
    int pending;
    mm_job job;
    int quit;
} pool = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER};

/* Prefill (kinds 28: int8 rows4, 24: int4 rows4): each thread widens its own rows into its
 * own buffer (4 * in floats, kept per thread across calls). */
#include <stdlib.h>
static __thread float *tl_buf;
static __thread long tl_cap;
static float *thread_buf(long n) {
    if (n > tl_cap) {
        float *b = (float *)realloc(tl_buf, (size_t)n * sizeof(float));
        if (!b) return 0;
        tl_buf = b; tl_cap = n;
    }
    return tl_buf;
}

static void mm_rows(const mm_job *j, int o0, int o1) {
    if (j->kind == 28 || j->kind == 24) {
        float *buf = thread_buf(4L * j->in);
        if (!buf) {   /* no memory for the row buffer: the row-at-a-time kernels need none */
            mm_job k = *j; k.kind = j->kind == 28 ? 8 : 4;
            mm_rows(&k, o0, o1);
            return;
        }
        if (j->kind == 28) q8_rows4_range((const int8_t *)j->W, j->s, j->x, j->y, j->T, j->out, j->in, buf, o0, o1);
        else q4_rows4_range((const uint8_t *)j->W, j->s, j->x, j->y, j->T, j->out, j->in, j->gs, buf, o0, o1);
        return;
    }
    if ((j->kind == 18 || j->kind == 14) && j->T == 1) {
        if (j->kind == 18) q8a_rows((const int8_t *)j->W, j->s, j->xq, j->xd, j->y, o0, o1, j->in);
        else q4a_rows((const uint8_t *)j->W, j->s, j->xq, j->xd, j->y, o0, o1, j->in);
        return;
    }
    if (j->kind == 18 || j->kind == 14) {
        int nb = j->in / QA;
        for (int o = o0; o < o1; o++)
            for (int t = 0; t < j->T; t++) {
                const int8_t *xq = j->xq + (long)t * j->in;
                const float *xd = j->xd + (long)t * nb;
                j->y[(long)t * j->out + o] = j->kind == 18
                    ? j->s[o] * dot_q8a((const int8_t *)j->W + (long)o * j->in, xq, xd, j->in)
                    : dot_q4a((const uint8_t *)j->W + (long)o * (j->in / 2), j->s + (long)o * nb, xq, xd, j->in);
            }
        return;
    }
    if (j->kind == 8) {
        const int8_t *W = (const int8_t *)j->W;
        for (int o = o0; o < o1; o++) {
            const int8_t *w = W + (long)o * j->in;
            for (int t = 0; t < j->T; t++) j->y[(long)t * j->out + o] = j->s[o] * dot_q8(w, j->x + (long)t * j->in, j->in);
        }
    } else {
        const uint8_t *W = (const uint8_t *)j->W;
        int ng = j->in / j->gs;
        for (int o = o0; o < o1; o++)
            for (int t = 0; t < j->T; t++)
                j->y[(long)t * j->out + o] = dot_q4(W + (long)o * (j->in / 2), j->s + (long)o * ng, j->x + (long)t * j->in, j->in, j->gs);
    }
}

static void share(const mm_job *j, int part, int parts, int *o0, int *o1) {
    long per = (j->out + parts - 1) / parts;
    per = (per + 3) & ~3L;    /* whole 4-row blocks per thread */
    *o0 = (int)(part * per); *o1 = (int)((part + 1) * per);
    if (*o0 > j->out) *o0 = j->out;
    if (*o1 > j->out) *o1 = j->out;
}

/* Workers spin briefly on the generation counter before sleeping: a decode step runs
 * ~40 matmuls back to back, and a condition-variable wake-up for each would cost more
 * than the work on a small model. While idle (between requests) they sleep. */
#define SPIN 200000
static void *worker(void *arg) {
    int id = (int)(long)arg;
    long seen = 0;
    for (;;) {
        int spins = 0;
        while (__atomic_load_n(&pool.gen, __ATOMIC_ACQUIRE) == seen && !__atomic_load_n(&pool.quit, __ATOMIC_ACQUIRE)
               && spins < SPIN) spins++;
        pthread_mutex_lock(&pool.mu);
        while (pool.gen == seen && !pool.quit) pthread_cond_wait(&pool.go, &pool.mu);
        if (pool.quit) { pthread_mutex_unlock(&pool.mu); return NULL; }
        seen = pool.gen;
        mm_job j = pool.job;
        pthread_mutex_unlock(&pool.mu);
        int o0, o1;
        share(&j, id + 1, pool.n + 1, &o0, &o1);
        mm_rows(&j, o0, o1);
        if (__atomic_sub_fetch(&pool.pending, 1, __ATOMIC_ACQ_REL) == 0) {
            pthread_mutex_lock(&pool.mu);
            pthread_cond_signal(&pool.done);
            pthread_mutex_unlock(&pool.mu);
        }
    }
}

/* threads = total threads including the caller; returns the pool size in use. */
int mt_init(int threads) {
    if (threads < 1) threads = 1;
    if (threads > 17) threads = 17;
    pthread_mutex_lock(&pool.mu);
    int have = pool.n;
    pthread_mutex_unlock(&pool.mu);
    if (have > 0) return have + 1;
    int want = threads - 1;
    for (int i = 0; i < want; i++) {
        if (pthread_create(&pool.th[i], NULL, worker, (void *)(long)i) != 0) break;
        pool.n = i + 1;
    }
    return pool.n + 1;
}

static void mt_run(mm_job *j) {
    if (pool.n == 0 || j->out < 64) { mm_rows(j, 0, j->out); return; }
    pthread_mutex_lock(&pool.mu);
    pool.job = *j;
    __atomic_store_n(&pool.pending, pool.n, __ATOMIC_RELEASE);
    __atomic_add_fetch(&pool.gen, 1, __ATOMIC_ACQ_REL);
    pthread_cond_broadcast(&pool.go);
    pthread_mutex_unlock(&pool.mu);
    int o0, o1;
    share(j, 0, pool.n + 1, &o0, &o1);
    mm_rows(j, o0, o1);
    int spins = 0;
    while (__atomic_load_n(&pool.pending, __ATOMIC_ACQUIRE) > 0 && spins < SPIN) spins++;
    pthread_mutex_lock(&pool.mu);
    while (__atomic_load_n(&pool.pending, __ATOMIC_ACQUIRE) > 0) pthread_cond_wait(&pool.done, &pool.mu);
    pthread_mutex_unlock(&pool.mu);
}

void q8_matmul_mt(const int8_t *W, const float *s, const float *x, float *y, int T, int out, int in) {
    mm_job j = {8, W, s, x, y, T, out, in, 0};
    mt_run(&j);
}

void q4_matmul_mt(const uint8_t *W, const float *g, const float *x, float *y, int T, int out, int in, int gs) {
    mm_job j = {4, W, g, x, y, T, out, in, gs};
    mt_run(&j);
}

void q8a_matmul_mt(const int8_t *W, const float *s, const int8_t *xq, const float *xd, float *y, int T, int out, int in) {
    mm_job j = {18, W, s, 0, y, T, out, in, QA, xq, xd};
    mt_run(&j);
}

void q4a_matmul_mt(const uint8_t *W, const float *g, const int8_t *xq, const float *xd, float *y, int T, int out, int in) {
    mm_job j = {14, W, g, 0, y, T, out, in, QA, xq, xd};
    mt_run(&j);
}

/* Prompt processing on the pool: rows widened once per thread and reused for all T tokens. */
void q8_matmul_rows4_mt(const int8_t *W, const float *s, const float *x, float *y, int T, int out, int in) {
    mm_job j = {28, W, s, x, y, T, out, in, 0};
    mt_run(&j);
}

void q4_matmul_rows4_mt(const uint8_t *W, const float *g, const float *x, float *y, int T, int out, int in, int gs) {
    mm_job j = {24, W, g, x, y, T, out, in, gs};
    mt_run(&j);
}

int mt_version(void) { return 2; }
