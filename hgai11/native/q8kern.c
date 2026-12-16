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

void q8_matmul_rows4(const int8_t *W, const float *s, const float *x, float *y, int T, int out, int in, float *buf) {
    int o = 0;
    for (; o + 4 <= out; o += 4) {
        float *r0 = buf, *r1 = buf + in, *r2 = buf + 2 * in, *r3 = buf + 3 * in;
        widen(W + (long)o * in, r0, in); widen(W + (long)(o + 1) * in, r1, in);
        widen(W + (long)(o + 2) * in, r2, in); widen(W + (long)(o + 3) * in, r3, in);
        for (int t = 0; t < T; t++) {
            float d[4];
            dot4(r0, r1, r2, r3, x + (long)t * in, in, d);
            float *yt = y + (long)t * out + o;
            yt[0] = s[o] * d[0]; yt[1] = s[o + 1] * d[1]; yt[2] = s[o + 2] * d[2]; yt[3] = s[o + 3] * d[3];
        }
    }
    for (; o < out; o++)
        for (int t = 0; t < T; t++) y[(long)t * out + o] = s[o] * dot_q8(W + (long)o * in, x + (long)t * in, in);
}

int q8_version2(void) { return 2; }
