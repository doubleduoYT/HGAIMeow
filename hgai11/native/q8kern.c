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
